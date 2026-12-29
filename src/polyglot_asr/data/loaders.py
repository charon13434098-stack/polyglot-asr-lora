"""Unified Hugging Face dataset loaders with zero-decode metadata standardization (OOM-safe on Colab)."""

from __future__ import annotations

import io
import logging
import os
import random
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
    if spec.text_column:
        if spec.text_column in column_names:
            return spec.text_column
        raise KeyError(
            f"Configured text_column '{spec.text_column}' not found in '{spec.name}'. "
            f"Available columns: {column_names}. Refusing silent fallback."
        )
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


def _partition_single_split_indices(
    total_n: int,
    split: str,
    seed: int = 42,
    test_ratio: float = 0.15,
    val_ratio: float = 0.10,
) -> list[int]:
    """Deterministically partition a single-split dataset into strictly disjoint train/validation/test indices."""
    if total_n <= 0:
        return []
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unsupported partition split '{split}'. Expected train/validation/test.")

    indices = list(range(total_n))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n_test = max(1, round(total_n * test_ratio)) if total_n >= 3 else 0
    remaining = total_n - n_test
    n_val = max(1, round(remaining * val_ratio)) if remaining >= 2 else 0

    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]

    if split == "test":
        return test_idx
    if split == "validation":
        return val_idx
    return train_idx


def _extract_sample_ids(ds, dataset_name: str, split: str) -> list[str]:
    """Preserve stable upstream sample IDs when present, otherwise build deterministic split-scoped IDs."""
    for id_col in ("id", "utterance_id", "utt_id", "segment_id", "file_id"):
        if id_col in ds.column_names:
            vals = ds[id_col]
            if vals and all(v is not None and str(v).strip() != "" for v in vals):
                return [f"{dataset_name}:{split}:{v}" for v in vals]
    return [f"{dataset_name}:{split}:{idx}" for idx in range(len(ds))]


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

    already_filtered = False
    try:
        # Handle single-split AudioFolder datasets (e.g., SwitchLingua) with strictly disjoint 3-way splits
        # so train NEVER overlaps with validation or test.
        if spec.splits is None and split in {"train", "validation", "test"}:
            from datasets import get_dataset_split_names

            try:
                available_splits = set(
                    get_dataset_split_names(
                        spec.hf_id,
                        config_name=spec.config,
                        token=token,
                    )
                )
            except (OSError, ValueError, RuntimeError, ConnectionError) as exc:
                logger.debug("Could not inspect split names for '%s': %s", dataset_name, exc)
                available_splits = set()

            if available_splits == {"train"} or (available_splits and hf_split not in available_splits):
                full = _load_hf_dataset_safe(spec.hf_id, spec.config, "train", token)
                full = _disable_audio_decoding(full, spec.audio_column)
                if spec.language_filter:
                    full = _filter_by_language(full, spec.language_filter)
                    already_filtered = True
                part_indices = _partition_single_split_indices(len(full), split=split, seed=seed)
                ds = full.select(part_indices)
            else:
                ds = _load_hf_dataset_safe(spec.hf_id, spec.config, hf_split, token)
        else:
            ds = _load_hf_dataset_safe(spec.hf_id, spec.config, hf_split, token)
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

    if spec.language_filter and not already_filtered:
        ds = _filter_by_language(ds, spec.language_filter)

    raw_count = len(ds)
    sample_ids = _extract_sample_ids(ds, dataset_name, split)

    limit = max_samples
    if limit is None:
        limit = spec.max_train_samples if split == "train" else spec.max_eval_samples
    if limit is not None and len(ds) > limit:
        rng = random.Random(seed)
        selected = list(range(len(ds)))
        rng.shuffle(selected)
        selected = selected[:limit]
        ds = ds.select(selected)
        sample_ids = [sample_ids[i] for i in selected]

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
        sample_ids = [sample_ids[i] for i in keep_indices]

    # Strip all non-audio columns (zero-copy Arrow drop), then attach standardized lightweight columns
    drop_cols = [c for c in ds.column_names if c != audio_col]
    if drop_cols:
        ds = ds.remove_columns(drop_cols)
    if audio_col != "audio":
        ds = ds.rename_column(audio_col, "audio")

    ds = ds.add_column("sample_id", sample_ids)
    ds = ds.add_column("text", texts)
    ds = ds.add_column("duration", durations)
    ds = ds.add_column("source", [dataset_name] * len(texts))

    # Re-enable lazy 16kHz decoding ONLY after filtering so audio decodes on-the-fly per batch
    ds = ds.cast_column("audio", Audio(sampling_rate=sr, decode=True))
    logger.info(
        "Prepared '%s' (%s, col=%s): %d/%d utterances kept (filtered=%d, lazy 16kHz decoding)",
        dataset_name,
        split,
        text_col,
        len(ds),
        raw_count,
        raw_count - len(ds),
    )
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
