"""Unified Hugging Face dataset loaders with standardized (audio, text, duration, source) schema."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from polyglot_asr.config import resolve_datasets_config

logger = logging.getLogger(__name__)


@dataclass
class DatasetSpec:
    name: str
    hf_id: str
    config: str | None = None
    text_column: str | None = None
    text_column_candidates: list[str] | None = None
    audio_column: str = "audio"
    language_filter: list[str] | None = None
    gated: bool = False
    splits: dict[str, str] | None = None
    max_train_samples: int | None = None
    max_eval_samples: int | None = None


def get_dataset_spec(name: str, datasets_cfg: dict[str, Any] | None = None) -> DatasetSpec:
    cfg = datasets_cfg or resolve_datasets_config()
    entries = cfg.get("datasets", {})
    if name not in entries:
        raise KeyError(f"Unknown dataset '{name}'. Available: {sorted(entries.keys())}")
    raw = entries[name]
    return DatasetSpec(
        name=name,
        hf_id=raw["hf_id"],
        config=raw.get("config"),
        text_column=raw.get("text_column"),
        text_column_candidates=raw.get("text_column_candidates"),
        audio_column=raw.get("audio_column", "audio"),
        language_filter=raw.get("language_filter"),
        gated=bool(raw.get("gated", False)),
        splits=raw.get("splits"),
        max_train_samples=raw.get("max_train_samples"),
        max_eval_samples=raw.get("max_eval_samples"),
    )


def _detect_text_column(column_names: list[str], spec: DatasetSpec) -> str:
    if spec.text_column and spec.text_column in column_names:
        return spec.text_column
    candidates = spec.text_column_candidates or [
        "transcription",
        "sentence",
        "text",
        "transcript",
        "raw_transcription",
    ]
    for cand in candidates:
        if cand in column_names:
            return cand
    raise KeyError(f"Cannot locate text column for '{spec.name}'. Columns: {column_names}")


def _load_hf_dataset_safe(hf_id: str, config: str | None, split: str, token: str | None):
    """Load HF dataset cleanly, supporting both parquet-native and script-based repos."""
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": split}
    if token:
        kwargs["token"] = token

    try:
        if config:
            return load_dataset(hf_id, config, **kwargs)
        return load_dataset(hf_id, **kwargs)
    except Exception as exc:
        msg = str(exc)
        # Handle datasets>=4.0 error on legacy script datasets (e.g., google/fleurs)
        if "Dataset scripts are no longer supported" in msg or "trust_remote_code" in msg:
            logger.warning(
                "Falling back to parquet revision 'refs/convert/parquet' for %s (%s)",
                hf_id,
                config,
            )
            if config:
                return load_dataset(hf_id, config, revision="refs/convert/parquet", **kwargs)
            return load_dataset(hf_id, revision="refs/convert/parquet", **kwargs)
        raise


def load_asr_split(
    dataset_name: str,
    split: str = "train",
    max_samples: int | None = None,
    seed: int = 42,
    optional: bool = False,
    datasets_cfg: dict[str, Any] | None = None,
):
    """Load and standardize an ASR dataset split to columns: audio (16kHz), text, duration, source."""
    from datasets import Audio

    cfg = datasets_cfg or resolve_datasets_config()
    spec = get_dataset_spec(dataset_name, cfg)
    sr = int(cfg.get("sampling_rate", 16000))
    min_dur = float(cfg.get("min_duration_sec", 0.5))
    max_dur = float(cfg.get("max_duration_sec", 30.0))

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    hf_split = (spec.splits or {}).get(split, split)

    try:
        # Handle single-split AudioFolder datasets (e.g., SwitchLingua) by splitting train deterministically
        try:
            ds = _load_hf_dataset_safe(spec.hf_id, spec.config, hf_split, token)
        except ValueError:
            if split in {"validation", "test"}:
                full = _load_hf_dataset_safe(spec.hf_id, spec.config, "train", token)
                if spec.language_filter:
                    full = _filter_by_language(full, spec.language_filter)
                split_res = full.train_test_split(test_size=0.15, seed=seed)
                if split == "test":
                    ds = split_res["test"]
                else:
                    val_res = split_res["train"].train_test_split(test_size=0.1, seed=seed)
                    ds = val_res["test"]
            else:
                raise
    except Exception as exc:
        if optional:
            logger.warning(
                "Skipping optional dataset '%s' (%s): %s. "
                "If gated, accept terms on Hugging Face and set HF_TOKEN.",
                dataset_name,
                spec.hf_id,
                exc,
            )
            return None
        raise

    if spec.language_filter and "train" == split:
        ds = _filter_by_language(ds, spec.language_filter)
    elif spec.language_filter and split != "train":
        # Safe no-op if already filtered above
        ds = _filter_by_language(ds, spec.language_filter)

    limit = max_samples
    if limit is None:
        limit = spec.max_train_samples if split == "train" else spec.max_eval_samples
    if limit is not None and len(ds) > limit:
        ds = ds.shuffle(seed=seed).select(range(limit))

    text_col = _detect_text_column(ds.column_names, spec)
    audio_col = spec.audio_column
    if audio_col not in ds.column_names:
        raise KeyError(f"Audio column '{audio_col}' not found in {dataset_name}: {ds.column_names}")

    ds = ds.cast_column(audio_col, Audio(sampling_rate=sr))

    def _standardize(example: dict[str, Any]) -> dict[str, Any]:
        audio = example[audio_col]
        arr = audio["array"]
        sample_rate = audio["sampling_rate"]
        duration = float(len(arr)) / float(sample_rate) if sample_rate else 0.0
        text = str(example[text_col] or "").strip()
        return {
            "audio": audio,
            "text": text,
            "duration": duration,
            "source": dataset_name,
        }

    remove_cols = [c for c in ds.column_names if c not in {audio_col}]
    ds = ds.map(_standardize, remove_columns=remove_cols)
    ds = ds.filter(
        lambda ex: bool(ex["text"]) and (min_dur <= ex["duration"] <= max_dur),
    )
    return ds


def _filter_by_language(ds, allowed_tags: list[str]):
    """Filter a dataset by matching any metadata language/subset column case-insensitively."""
    allowed = {tag.lower() for tag in allowed_tags}
    lang_col = None
    for cand in ("language", "lang", "subset", "locale", "language_pair"):
        if cand in ds.column_names:
            lang_col = cand
            break
    if lang_col is None:
        return ds

    def _matches(example: dict[str, Any]) -> bool:
        val = str(example.get(lang_col, "")).lower().strip()
        return any(tag in val for tag in allowed)

    return ds.filter(_matches)
