"""Dataset replay mixing and JSONL audio manifest export (for Qwen3-ASR & reproducibility)."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from polyglot_asr.config import resolve_datasets_config
from polyglot_asr.data.loaders import load_asr_split

logger = logging.getLogger(__name__)


def compute_replay_sample_counts(
    primary_count: int,
    replay_ratio: float,
    num_replay_sources: int,
) -> list[int]:
    """Compute per-source replay sample counts to achieve the target overall replay fraction."""
    if primary_count <= 0 or replay_ratio <= 0.0 or num_replay_sources <= 0:
        return [0] * max(num_replay_sources, 0)
    if not (0.0 <= replay_ratio < 1.0):
        raise ValueError(f"replay_ratio must be in [0, 1), got {replay_ratio}")

    # total_replay / (primary_count + total_replay) = replay_ratio
    total_replay = round(primary_count * replay_ratio / (1.0 - replay_ratio))
    base = total_replay // num_replay_sources
    rem = total_replay % num_replay_sources
    return [base + (1 if idx < rem else 0) for idx in range(num_replay_sources)]


def build_mixed_train_dataset(
    data_cfg: dict[str, Any],
    seed: int = 42,
    smoke_test_samples: int | None = None,
    datasets_cfg: dict[str, Any] | None = None,
):
    """Build combined code-switching + monolingual replay training dataset.

    A source that cannot be loaded or has no usable utterance is an error unless its entry says
    ``optional: true``, so a run never trains without its replay data by accident.
    """
    from datasets import concatenate_datasets

    strip_unk_labels = bool(data_cfg.get("strip_unk_labels", True))
    primary_parts = []
    for src in data_cfg.get("train_sources", []):
        ds = load_asr_split(
            dataset_name=src["dataset"],
            split=src.get("split", "train"),
            max_samples=smoke_test_samples or src.get("max_samples"),
            seed=seed,
            optional=bool(src.get("optional", False)),
            datasets_cfg=datasets_cfg,
            strip_unk_labels=strip_unk_labels,
        )
        if ds is not None and len(ds) > 0:
            logger.info("Loaded primary train source '%s': %d samples", src["dataset"], len(ds))
            primary_parts.append(ds)

    if not primary_parts:
        raise RuntimeError("No primary training datasets could be loaded.")

    combined_primary = (
        concatenate_datasets(primary_parts) if len(primary_parts) > 1 else primary_parts[0]
    )

    replay_ratio = float(data_cfg.get("replay_ratio", 0.0))
    replay_specs = data_cfg.get("replay_sources", [])
    if replay_ratio <= 0.0 or not replay_specs:
        return combined_primary.shuffle(seed=seed)

    counts = compute_replay_sample_counts(len(combined_primary), replay_ratio, len(replay_specs))
    replay_parts = []
    for spec, target_n in zip(replay_specs, counts):
        if target_n <= 0:
            continue
        ds = load_asr_split(
            dataset_name=spec["dataset"],
            split=spec.get("split", "train"),
            max_samples=target_n,
            seed=seed,
            optional=bool(spec.get("optional", False)),
            datasets_cfg=datasets_cfg,
            strip_unk_labels=strip_unk_labels,
        )
        if ds is not None and len(ds) > 0:
            logger.info(
                "Loaded replay source '%s': %d samples (target %d)",
                spec["dataset"],
                len(ds),
                target_n,
            )
            replay_parts.append(ds)

    replay_count = sum(len(part) for part in replay_parts)
    achieved = replay_count / (len(combined_primary) + replay_count)
    if abs(achieved - replay_ratio) > 0.01:
        logger.warning("Replay share is %.2f%%, not the configured %.2f%%", achieved * 100, replay_ratio * 100)

    all_parts = [combined_primary, *replay_parts]
    mixed = concatenate_datasets(all_parts) if len(all_parts) > 1 else combined_primary
    return mixed.shuffle(seed=seed)


def summarize_sources(
    dataset,
    datasets_cfg: dict[str, Any] | None = None,
    replay_sources: Iterable[str] = (),
) -> dict[str, Any]:
    """Count utterances and audio seconds per source, with the label column each one was read from.

    Call this before ``with_transform``, which replaces the metadata columns read here.
    """
    entries = (datasets_cfg or resolve_datasets_config()).get("datasets") or {}
    counts: Counter[str] = Counter()
    seconds: Counter[str] = Counter()
    for source, duration in zip(dataset["source"], dataset["duration"]):
        counts[source] += 1
        seconds[source] += float(duration or 0.0)
    total_count, total_seconds = sum(counts.values()), sum(seconds.values())

    def _share(part: float, whole: float) -> float | None:
        return round(100.0 * part / whole, 2) if whole else None

    summary: dict[str, Any] = {
        "num_samples": total_count,
        "duration_sec": round(total_seconds, 1),
        "sources": {},
    }
    for source, count in sorted(counts.items()):
        entry = entries.get(source) or {}
        summary["sources"][source] = {
            "num_samples": count,
            "samples_share_pct": _share(count, total_count),
            "duration_sec": round(seconds[source], 1),
            "duration_share_pct": _share(seconds[source], total_seconds),
            "hf_id": entry.get("hf_id"),
            "hf_config": entry.get("config"),
            "hf_revision": entry.get("revision"),
            "text_column": entry.get("text_column"),
        }
    replay = set(replay_sources)
    if replay:
        summary["replay_samples_share_pct"] = _share(sum(counts[s] for s in replay), total_count)
        summary["replay_duration_share_pct"] = _share(sum(seconds[s] for s in replay), total_seconds)
    return summary


def export_jsonl_manifest(
    dataset,
    output_dir: str | Path,
    split_name: str = "train",
    sampling_rate: int = 16000,
) -> Path:
    """Materialize HF audio dataset into WAV files + JSONL manifest for Qwen3-ASR SFT/LoRA."""
    import soundfile as sf

    out_root = Path(output_dir)
    audio_dir = out_root / "wav" / split_name
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / f"{split_name}.jsonl"

    with manifest_path.open("w", encoding="utf-8") as f:
        for idx, ex in enumerate(dataset):
            wav_path = audio_dir / f"{split_name}_{idx:06d}.wav"
            arr = ex["audio"]["array"]
            sr = ex["audio"].get("sampling_rate", sampling_rate)
            sf.write(wav_path, arr, sr)
            record = {
                "audio": str(wav_path.resolve()),
                "text": ex["text"],
                "duration": round(float(ex.get("duration", 0.0)), 3),
                "source": ex.get("source", "unknown"),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("Exported %d samples to manifest %s", len(dataset), manifest_path)
    return manifest_path
