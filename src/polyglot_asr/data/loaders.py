"""Unified Hugging Face dataset loaders with zero-decode metadata standardization (OOM-safe on Colab)."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from polyglot_asr.config import reject_unknown_keys, resolve_datasets_config
from polyglot_asr.metrics.normalizer import count_unk_markers, strip_unk_markers

logger = logging.getLogger(__name__)

# Converted copy that the Hub keeps for datasets published as a loading script.
PARQUET_REVISION = "refs/convert/parquet"


class DatasetSchemaError(ValueError):
    """A dataset lacks the columns or values its configuration entry relies on.

    Unlike a gated or unreachable repository, this is never skipped for an ``optional`` source.
    """


# `description`, `role`, and `gated` document an entry; the loader acts on the others.
_DATASET_KEYS = frozenset({
    "hf_id", "config", "revision", "description", "role", "gated",
    "text_column", "text_column_candidates", "audio_column", "language_filter", "splits",
    "max_train_samples", "max_eval_samples", "partition_seed", "allow_unreadable_audio",
})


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
    partition_seed: int = 42
    revision: str | None = None
    allow_unreadable_audio: bool = False


def get_dataset_spec(name: str, datasets_cfg: dict[str, Any] | None = None) -> DatasetSpec:
    cfg = datasets_cfg or resolve_datasets_config()
    entries = cfg.get("datasets", {})
    if name not in entries:
        raise KeyError(f"Unknown dataset '{name}'. Available: {sorted(entries.keys())}")
    raw = entries[name]
    reject_unknown_keys(raw, _DATASET_KEYS, f"Dataset entry '{name}'")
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
        partition_seed=int(raw.get("partition_seed", 42)),
        revision=raw.get("revision"),
        allow_unreadable_audio=bool(raw.get("allow_unreadable_audio", False)),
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


def _extract_recording_and_text_ids(
    ds,
    audio_col: str,
    dataset_name: str,
    split: str,
) -> tuple[list[str], list[str | None]]:
    """Build strictly unique recording-level sample_ids while preserving upstream text IDs separately."""
    n = len(ds)
    text_ids: list[str | None] = [None] * n
    for id_col in ("id", "text_id", "utterance_id", "utt_id", "segment_id"):
        if id_col in ds.column_names:
            vals = ds[id_col]
            if vals and all(v is not None and str(v).strip() != "" for v in vals):
                text_ids = [str(v) for v in vals]
                break

    # 1) Prefer unique recording filename / path from audio struct or explicit path column
    candidates: list[str] = []
    if audio_col in ds.column_names:
        audio_col_vals = ds[audio_col]
        for idx, entry in enumerate(audio_col_vals):
            rec_key = None
            if isinstance(entry, dict):
                raw_path = entry.get("path")
                raw_bytes = entry.get("bytes")
                if raw_path and str(raw_path).strip():
                    rec_key = Path(str(raw_path)).name
                elif raw_bytes:
                    rec_key = hashlib.sha1(raw_bytes).hexdigest()[:16]
            if rec_key is None:
                rec_key = f"row{idx}"
            candidates.append(f"{dataset_name}:{split}:{rec_key}")
        if len(set(candidates)) == n:
            return candidates, text_ids

    # 2) Fallback: combine text_id + row index to guarantee strict per-recording uniqueness
    unique_ids = [
        f"{dataset_name}:{split}:{tid or 'row'}:{idx}" for idx, tid in enumerate(text_ids)
    ]
    return unique_ids, text_ids


def _header_duration_sec(audio_entry: Any) -> float | None:
    """Read audio duration from the compressed header without decoding PCM; None if unreadable."""
    if not isinstance(audio_entry, dict):
        return None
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
    return None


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

    return _header_duration_sec(example.get(audio_col)) or 0.0


def _load_hf_dataset_safe(
    hf_id: str,
    config: str | None,
    split: str,
    token: str | None,
    revision: str | None = None,
):
    """Load HF dataset cleanly, supporting both parquet-native and script-based repos."""
    from datasets import load_dataset

    args = (hf_id, config) if config else (hf_id,)
    kwargs: dict[str, Any] = {"split": split}
    if token:
        kwargs["token"] = token
    if revision:
        kwargs["revision"] = revision

    try:
        return load_dataset(*args, **kwargs)
    except Exception as exc:
        msg = str(exc)
        # datasets>=4.0 refuses legacy script datasets (e.g., google/fleurs)
        if "Dataset scripts are no longer supported" not in msg and "trust_remote_code" not in msg:
            raise
        if revision:
            raise RuntimeError(
                f"'{hf_id}' at pinned revision '{revision}' needs a loading script this version of "
                f"`datasets` cannot run. Pin '{PARQUET_REVISION}' or one of its commits instead."
            ) from exc
        logger.warning("Falling back to revision '%s' for %s (%s)", PARQUET_REVISION, hf_id, config)
        return load_dataset(*args, revision=PARQUET_REVISION, **kwargs)


def load_asr_split(
    dataset_name: str,
    split: str = "train",
    max_samples: int | None = None,
    seed: int = 42,
    optional: bool = False,
    datasets_cfg: dict[str, Any] | None = None,
    strip_unk_labels: bool = False,
):
    """Load and standardize an ASR split to (audio [lazy 16kHz], text, duration, source) without RAM spikes.

    ``optional`` tolerates a source that cannot be downloaded (for example a gated repository, which
    returns None) or that has no usable utterance. Without it both are errors.
    ``strip_unk_labels`` removes literal ``[UNK]`` markers from the transcripts, for training labels.
    """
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
        # Handle incomplete-split repos (e.g., SwitchLingua with only `train`, or repos missing `test`)
        # using a FIXED dataset-level partition_seed (decoupled from training seed) so train/val/test
        # are strictly disjoint across independent training and evaluation runs.
        if spec.splits is None and split in {"train", "validation", "test"}:
            from datasets import get_dataset_split_names

            try:
                available_splits = set(
                    get_dataset_split_names(
                        spec.hf_id,
                        config_name=spec.config,
                        token=token,
                        revision=spec.revision,
                    )
                )
            except (OSError, ValueError, RuntimeError, ConnectionError) as exc:
                raise RuntimeError(
                    f"Cannot verify upstream split names for '{dataset_name}' ({spec.hf_id}); "
                    f"refusing unverified single-split fallback to prevent train/test leakage: {exc}"
                ) from exc

            required_three = {"train", "validation", "test"}
            if not required_three.issubset(available_splits):
                if "train" not in available_splits:
                    raise RuntimeError(
                        f"Dataset '{dataset_name}' lacks 'train' split for deterministic 3-way partition: "
                        f"available={sorted(available_splits)}"
                    )
                full = _load_hf_dataset_safe(spec.hf_id, spec.config, "train", token, spec.revision)
                full = _disable_audio_decoding(full, spec.audio_column)
                if spec.language_filter:
                    full = _filter_by_language(full, spec.language_filter)
                    already_filtered = True
                part_indices = _partition_single_split_indices(
                    len(full), split=split, seed=spec.partition_seed
                )
                ds = full.select(part_indices)
            else:
                ds = _load_hf_dataset_safe(spec.hf_id, spec.config, hf_split, token, spec.revision)
        else:
            ds = _load_hf_dataset_safe(spec.hf_id, spec.config, hf_split, token, spec.revision)
    except DatasetSchemaError:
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

    if spec.language_filter and not already_filtered:
        ds = _filter_by_language(ds, spec.language_filter)

    raw_count = len(ds)
    limit = max_samples
    if limit is None:
        limit = spec.max_train_samples if split == "train" else spec.max_eval_samples
    if limit is not None and len(ds) > limit:
        # Preserve Hugging Face Dataset's deterministic Arrow shuffle order for exact parity with historical runs
        ds = ds.shuffle(seed=seed).select(range(limit))

    sample_ids, text_ids = _extract_recording_and_text_ids(ds, audio_col, dataset_name, split)

    text_col = _detect_text_column(ds.column_names, spec)
    has_duration_col = "duration" in ds.column_names
    has_num_samples_col = "num_samples" in ds.column_names

    # Build lightweight metadata columns purely in Python without copying audio blobs
    texts = [str(t or "").strip() for t in ds[text_col]]
    if strip_unk_labels:
        marked = sum(1 for text in texts if count_unk_markers(text))
        texts = [strip_unk_markers(text) for text in texts]
        logger.info("Removed [UNK] markers from %d '%s' transcripts", marked, dataset_name)
    if has_duration_col:
        durations = [float(d or 0.0) for d in ds["duration"]]
    elif has_num_samples_col:
        durations = [float(ns or 0.0) / float(sr) for ns in ds["num_samples"]]
    else:
        header_durations = [_header_duration_sec(a) for a in ds[audio_col]]
        unreadable = [sid for sid, dur in zip(sample_ids, header_durations) if dur is None]
        if unreadable:
            problem = (
                f"{len(unreadable)}/{len(ds)} audio headers of '{dataset_name}' ({split}) cannot be read, "
                f"e.g. {unreadable[:3]}"
            )
            if not spec.allow_unreadable_audio:
                raise DatasetSchemaError(
                    f"{problem}. Set `allow_unreadable_audio: true` on the dataset entry to drop them."
                )
            logger.warning("%s. Dropping them.", problem)
        durations = [dur or 0.0 for dur in header_durations]

    keep_indices: list[int] = []
    dropped: Counter[str] = Counter()
    for idx, (txt, dur) in enumerate(zip(texts, durations)):
        if not txt:
            dropped["empty text"] += 1
        elif not (min_dur <= dur <= max_dur):
            dropped["too long" if dur > max_dur else "too short"] += 1
        else:
            keep_indices.append(idx)

    if not keep_indices and not optional:
        raise ValueError(
            f"'{dataset_name}' ({split}) has no usable utterance: read {len(ds)}, dropped {dict(dropped)}"
        )
    if len(keep_indices) < len(ds):
        ds = ds.select(keep_indices)
        texts = [texts[i] for i in keep_indices]
        durations = [durations[i] for i in keep_indices]
        sample_ids = [sample_ids[i] for i in keep_indices]
        text_ids = [text_ids[i] for i in keep_indices]

    # Strip all non-audio columns (zero-copy Arrow drop), then attach standardized lightweight columns
    drop_cols = [c for c in ds.column_names if c != audio_col]
    if drop_cols:
        ds = ds.remove_columns(drop_cols)
    if audio_col != "audio":
        ds = ds.rename_column(audio_col, "audio")

    ds = ds.add_column("sample_id", sample_ids)
    ds = ds.add_column("text_id", text_ids)
    ds = ds.add_column("text", texts)
    ds = ds.add_column("duration", durations)
    ds = ds.add_column("source", [dataset_name] * len(texts))

    # Re-enable lazy 16kHz decoding ONLY after filtering so audio decodes on-the-fly per batch
    ds = ds.cast_column("audio", Audio(sampling_rate=sr, decode=True))
    logger.info(
        "Prepared '%s' (%s, col=%s): kept %d of %d utterances (sampled=%d, dropped=%s, lazy 16kHz decoding)",
        dataset_name,
        split,
        text_col,
        len(ds),
        raw_count,
        len(ds) + sum(dropped.values()),
        dict(dropped) or 0,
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
        raise DatasetSchemaError(
            f"language_filter={allowed_tags} is set, but no language column exists in {ds.column_names}"
        )

    vals = ds[lang_col]
    keep = [
        idx
        for idx, v in enumerate(vals)
        if any(tag in str(v or "").lower().strip() for tag in allowed)
    ]
    if not keep:
        raise DatasetSchemaError(
            f"language_filter={allowed_tags} matches none of {len(vals)} rows in column '{lang_col}'"
        )
    return ds.select(keep)
