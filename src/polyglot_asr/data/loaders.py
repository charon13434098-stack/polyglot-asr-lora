"""Unified Hugging Face dataset loaders with zero-decode metadata standardization (OOM-safe on Colab)."""

from __future__ import annotations

import io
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


def _header_duration_sec(audio_entry: dict[str, Any]) -> float:
    """Read audio duration from compressed header without decoding PCM samples into RAM."""
    raw_bytes = audio_entry.get("bytes")
    path = audio_entry.get("path")
    if raw_bytes or (path and os.path.exists(path)):
        import soundfile as sf

        if raw_bytes:
            try:
                with io.BytesIO(raw_bytes) as buf:
                    return float(sf.info(buf).duration)
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                logger.debug("Cannot read audio header: %s", exc)
        if path and os.path.exists(path):
            try:
                return float(sf.info(path).duration)
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                logger.debug("Cannot read audio header: %s", exc)
    # Fallback: if audio was already decoded (e.g., synthetic in-memory test dataset)
    arr = audio_entry.get("array")
    sr = audio_entry.get("sampling_rate")
    if arr is not None and sr:
        return float(len(arr)) / float(sr)
    return 0.0


def extract_duration_without_decoding(
    example: dict[str, Any],
    audio_col: str = "audio",
    default_sr: int = 16000,
) -> float:
    """Compute utterance duration using metadata columns first, falling back to audio header."""
    if "duration" in example and example["duration"] is not None:
        try:
            dur = float(example["duration"])
            if dur > 0.0:
                return dur
        except (TypeError, ValueError):
            pass

    if "num_samples" in example and example["num_samples"] is not None:
        try:
            ns = float(example["num_samples"])
            if ns > 0.0:
                return ns / float(default_sr)
        except (TypeError, ValueError):
            pass

    audio_entry = example.get(audio_col)
    if isinstance(audio_entry, dict):
        return _header_duration_sec(audio_entry)
    return 0.0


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
    """Load and standardize an ASR split to (audio [lazy 16kHz], text, duration, source) without RAM spikes."""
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
                full = _disable_audio_decoding(full, spec.audio_column)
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

    audio_col = spec.audio_column
    if audio_col not in ds.column_names:
        raise KeyError(f"Audio column '{audio_col}' not found in {dataset_name}: {ds.column_names}")

    # CRITICAL: disable audio decoding during metadata standardization & filtering so we NEVER
    # materialize thousands of uncompressed float64 waveforms into Arrow RAM/cache (prevents Colab OOM).
    ds = _disable_audio_decoding(ds, audio_col)

    if spec.language_filter:
        ds = _filter_by_language(ds, spec.language_filter)

    limit = max_samples
    if limit is None:
        limit = spec.max_train_samples if split == "train" else spec.max_eval_samples
    if limit is not None and len(ds) > limit:
        ds = ds.shuffle(seed=seed).select(range(limit))

    text_col = _detect_text_column(ds.column_names, spec)
    has_duration_col = "duration" in ds.column_names
    has_num_samples_col = "num_samples" in ds.column_names

    # Build lightweight metadata columns purely in Python without copying audio blobs
    texts = [str(t or "").strip() for t in ds[text_col]]
    if has_duration_col:
        durations = [float(d or 0.0) for d in ds["duration"]]
    elif has_num_samples_col:
        durations = [float(ns or 0.0) / float(sr) for ns in ds["num_samples"]]
    else:
        durations = [_header_duration_sec(a) if isinstance(a, dict) else 0.0 for a in ds[audio_col]]

    keep_indices = [
        idx
        for idx, (txt, dur) in enumerate(zip(texts, durations))
        if txt and (min_dur <= dur <= max_dur)
    ]

    if len(keep_indices) < len(ds):
        ds = ds.select(keep_indices)
        texts = [texts[i] for i in keep_indices]
        durations = [durations[i] for i in keep_indices]

    # Strip all non-audio columns (zero-copy Arrow drop), then attach standardized lightweight columns
    drop_cols = [c for c in ds.column_names if c != audio_col]
    if drop_cols:
        ds = ds.remove_columns(drop_cols)
    if audio_col != "audio":
        ds = ds.rename_column(audio_col, "audio")

    ds = ds.add_column("text", texts)
    ds = ds.add_column("duration", durations)
    ds = ds.add_column("source", [dataset_name] * len(texts))

    # Re-enable lazy 16kHz decoding ONLY after filtering so audio decodes on-the-fly per batch
    ds = ds.cast_column("audio", Audio(sampling_rate=sr, decode=True))
    logger.info("Prepared '%s' (%s): %d utterances (lazy 16kHz decoding)", dataset_name, split, len(ds))
    return ds


def _disable_audio_decoding(ds, audio_col: str):
    from datasets import Audio

    if audio_col in ds.column_names:
        return ds.cast_column(audio_col, Audio(decode=False))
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

    vals = ds[lang_col]
    keep = [
        idx
        for idx, v in enumerate(vals)
        if any(tag in str(v or "").lower().strip() for tag in allowed)
    ]
    return ds.select(keep)
