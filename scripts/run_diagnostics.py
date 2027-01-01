#!/usr/bin/env python
"""Recompute the diagnostics quoted in docs/results.md that are not part of the archived audit.

``scripts/verify_archived_results.py`` covers the scores and intervals of the 8 archived models,
including the intervals clustered by unique sentence and the share of Chinese output with spaces.
This script prints those two from the audit file and adds the measurements that need other inputs:

* spacing, punctuation and casing of the two FLEURS text columns
* token inflation caused by spaces between Chinese characters
* replay share by clip count and by estimated audio duration
* effect of Traditional-to-Simplified conversion on ASCEND scores
* ASCEND references that consist of filler sounds only
* the 30-utterance Apple M1 benchmark, with per-utterance error counts

The output, ``docs/diagnostics.json``, holds counts and scores only, never transcript text. The
inputs are local files that Git ignores, so this script cannot run from a fresh clone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

from verify_archived_results import (
    ASCEND,
    DEFAULT_SEED,
    FLEURS_SUITES,
    LABELS,
    MODEL_NAMES,
    load_archive,
    verify_public_counts,
)

from polyglot_asr.eval.error_analysis import load_predictions
from polyglot_asr.metrics.mer import (
    DEFAULT_NUM_BOOTSTRAP,
    compute_mer,
    edit_counts,
    paired_bootstrap_from_counts,
    tokenize_mixed,
)
from polyglot_asr.metrics.normalizer import TextNormalizer

ROOT = Path(__file__).resolve().parents[1]
AUDIT_JSON = "docs/audit_summary.json"
COUNTS_JSON = "docs/public_utterance_counts.json.gz"
OUTPUT_JSON = "docs/diagnostics.json"
M1_DIR = "outputs/exp2_whisper_lora_all/edge_m1_ascend30"
MERGED_HF_DIR = "exports/exp2_whisper_lora_all-merged-hf"
WHISPER_TOKENIZER = "exports/exp2_whisper_lora_all-ct2-int8/tokenizer.json"
QWEN_TOKENIZER = "outputs/exp5c_qwen3_asr_lora_raw/best_adapter/tokenizer.json"

# exp5c was scored against raw_transcription and every other model against transcription, so these
# two archives hold both reference columns for the same utterances.
TRANSCRIPTION_MODEL, RAW_TRANSCRIPTION_MODEL = "exp2_all", "exp5c_raw"
CJK = r"[\u3040-\u30ff\u3400-\u9fff]"
SPACE_BETWEEN_CJK = re.compile(rf"(?<={CJK})\s+(?={CJK})")
PUNCTUATION = re.compile(r"[，。、！？；：“”「」『』（）《》…,.!?;:\"()]")
FILLERS = frozenset("嗯呃啊哦诶欸哼唉噢喔额呀哎哈")
REPLAY_SHARES_PCT = (15, 20, 25)
M1_BACKENDS = {
    "ct2_int8": "01-faster-whisper-int8.jsonl",
    "mlx_fp16": "02-mlx-whisper-float16.jsonl",
    "mlx_4bit": "03-mlx-whisper-4-bit.jsonl",
}
M1_PAIRS = (("ct2_int8", "mlx_fp16"), ("ct2_int8", "mlx_4bit"), ("mlx_fp16", "mlx_4bit"))

Archive = dict[str, dict[str, list[dict[str, Any]]]]


def _references(archive: Archive, model: str, suite: str) -> list[str]:
    return [row["reference"] for row in archive[model][suite]]


def _pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 2)


def _mer_pct(rows: list[dict[str, Any]], normalizer: TextNormalizer | None = None) -> float:
    return 100.0 * compute_mer([row["reference"] for row in rows], [row["hypothesis"] for row in rows], normalizer)


def reference_spacing(archive: Archive) -> dict[str, Any]:
    """Describe how the two FLEURS text columns are written."""
    result: dict[str, Any] = {}
    for suite in FLEURS_SUITES:
        result[suite] = {}
        columns = (("transcription", TRANSCRIPTION_MODEL), ("raw_transcription", RAW_TRANSCRIPTION_MODEL))
        for column, model in columns:
            texts = _references(archive, model, suite)
            spaces = sum(len(re.findall(r"\s", text.strip())) for text in texts)
            characters = sum(len(re.sub(r"\s", "", text)) for text in texts)
            result[suite][column] = {
                "references": len(texts),
                "with_space_between_cjk": sum(bool(SPACE_BETWEEN_CJK.search(text)) for text in texts),
                "with_punctuation": sum(bool(PUNCTUATION.search(text)) for text in texts),
                "with_uppercase": sum(any(char.isupper() for char in text) for text in texts),
                "spaces_per_character": round(spaces / characters, 3),
            }
    return result


def token_inflation(archive: Archive, tokenizers: dict[str, Callable[[str], int]]) -> dict[str, Any]:
    """Compare the token count of spaced Chinese text with the same text without those spaces."""
    suite = "fleurs_zh_test"
    spaced = _references(archive, TRANSCRIPTION_MODEL, suite)
    raw = _references(archive, RAW_TRANSCRIPTION_MODEL, suite)
    result: dict[str, Any] = {"suite": suite, "references": len(spaced)}
    for name, count in tokenizers.items():
        with_spaces = sum(count(text) for text in spaced)
        without_spaces = sum(count(SPACE_BETWEEN_CJK.sub("", text)) for text in spaced)
        result[name] = {
            "tokens_transcription": with_spaces,
            "tokens_transcription_without_cjk_spaces": without_spaces,
            "tokens_raw_transcription": sum(count(text) for text in raw),
            "inflation_from_spaces": round(with_spaces / without_spaces, 2),
        }
    return result


def duration_share_pct(count_share_pct: float, replay_clip_s: float, target_clip_s: float) -> float:
    """Convert a replay share counted in clips into a share of audio duration."""
    share = count_share_pct / 100.0
    replay = share * replay_clip_s
    return round(100.0 * replay / (replay + (1.0 - share) * target_clip_s), 1)


def replay_duration_share(archive: Archive) -> dict[str, Any]:
    """Estimate how much of the training audio is replay when FLEURS clips are longer than ASCEND's."""
    mean_s = {
        suite: statistics.fmean(row["duration"] for row in archive[TRANSCRIPTION_MODEL][suite])
        for suite in (ASCEND, *FLEURS_SUITES)
    }
    replay_clip_s = statistics.fmean(mean_s[suite] for suite in FLEURS_SUITES)
    return {
        "basis": "Mean clip durations of the test splits, standing in for the unarchived training clips; "
        "the three FLEURS languages have equal weight.",
        "mean_clip_s": {suite: round(value, 2) for suite, value in mean_s.items()},
        "estimated_duration_share_pct_by_count_share_pct": {
            str(share): duration_share_pct(share, replay_clip_s, mean_s[ASCEND]) for share in REPLAY_SHARES_PCT
        },
    }


def opencc_effect(archive: Archive) -> dict[str, Any]:
    """Score ASCEND with and without Traditional-to-Simplified conversion."""
    unconverted = TextNormalizer(convert_t2s=False)
    result = {}
    for model in MODEL_NAMES:
        rows = archive[model][ASCEND]
        on, off = _mer_pct(rows), _mer_pct(rows, unconverted)
        result[model] = {
            "mer_pct": round(on, 2),
            "mer_without_conversion_pct": round(off, 2),
            "increase_pp": round(off - on, 2),
        }
    return result


def filler_references(archive: Archive) -> dict[str, Any]:
    """Score Chinese-only ASCEND speech with and without references that are only filler sounds.

    A model that writes "Mm-hmm." for such a sound gets an error, although the difference is one of
    convention.
    """
    normalize = TextNormalizer()
    references = [normalize(row["reference"]).replace(" ", "") for row in archive[TRANSCRIPTION_MODEL][ASCEND]]
    cjk_only = [i for i, text in enumerate(references) if re.fullmatch(f"{CJK}+", text)]
    fillers = {i for i in cjk_only if FILLERS.issuperset(references[i])}

    models = {}
    for model in MODEL_NAMES:
        rows = archive[model][ASCEND]
        models[model] = {
            "fillers_without_cjk_output": sum(not re.search(CJK, rows[i]["hypothesis"]) for i in fillers),
            "cjk_only_mer_pct": round(_mer_pct([rows[i] for i in cjk_only]), 2),
            "cjk_only_mer_without_fillers_pct": round(_mer_pct([rows[i] for i in cjk_only if i not in fillers]), 2),
        }
    return {"cjk_only_references": len(cjk_only), "filler_references": len(fillers), "models": models}


def m1_statistics(
    counts: dict[str, Any], num_bootstrap: int = DEFAULT_NUM_BOOTSTRAP, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    """Derive MER and the paired comparisons from the published per-utterance counts."""
    ref_tokens, errors = counts["ref_tokens"], counts["errors"]

    def compare(members: list[int]) -> dict[str, Any]:
        comparisons = {}
        for a, b in M1_PAIRS:
            test = paired_bootstrap_from_counts(
                [(errors[a][i], ref_tokens[i]) for i in members],
                [(errors[b][i], ref_tokens[i]) for i in members],
                num_bootstrap=num_bootstrap,
                seed=seed,
            ).to_dict()
            keys = ("diff_b_minus_a_pct", "ci95_diff_pct", "p_value", "zero_crossing_draws", "num_samples")
            comparisons[f"{a}__vs__{b}"] = {key: test[key] for key in keys}
        return comparisons

    everything = list(range(len(ref_tokens)))
    gaps = [fp16 - ct2 for ct2, fp16 in zip(errors["ct2_int8"], errors["mlx_fp16"], strict=True)]
    outlier = gaps.index(max(gaps))
    return {
        "mer_pct": {name: _pct(sum(values), sum(ref_tokens)) for name, values in errors.items()},
        "paired_bootstrap": compare(everything),
        "largest_gap": {
            "index": outlier,
            "errors": {name: values[outlier] for name, values in errors.items()},
            "ref_tokens": ref_tokens[outlier],
            "paired_bootstrap_without_it": compare([i for i in everything if i != outlier]),
        },
    }


def m1_edge(root: Path) -> dict[str, Any]:
    """Summarize the local benchmark without its transcripts."""
    record = json.loads((root / M1_DIR / "benchmark_edge.json").read_text(encoding="utf-8"))
    normalizer = TextNormalizer()
    backends: dict[str, Any] = {}
    counts: dict[str, Any] = {"ref_tokens": None, "errors": {}}
    durations: list[float] = []
    for (name, filename), measured in zip(M1_BACKENDS.items(), record["results"], strict=True):
        rows = load_predictions(root / M1_DIR / filename)
        edits = [
            edit_counts(tokenize_mixed(row["reference"], normalizer), tokenize_mixed(row["hypothesis"], normalizer))
            for row in rows
        ]
        ref_tokens = [n for *_, n in edits]
        if counts["ref_tokens"] not in (None, ref_tokens):
            raise ValueError(f"{filename} was scored on different references")
        counts["ref_tokens"] = ref_tokens
        counts["errors"][name] = [s + d + i for s, d, i, _ in edits]
        mer = sum(counts["errors"][name]) / sum(ref_tokens)
        if abs(mer - measured["mer"]) > 1e-9:
            raise ValueError(f"{filename} does not reproduce the recorded MER")
        durations = [row["duration"] for row in rows]
        backends[name] = {
            "backend": measured["backend"],
            "precision": measured["precision"],
            "decoding": measured["decoding_parameters"],
            "disk_mb": round(measured["disk_mb"], 1),
            "peak_rss_mb": round(measured["peak_rss_mb"], 1),
            "cold_load_s": round(measured["cold_load_s"], 2),
            "inference_s": round(measured["warm_inference_s"], 1),
            "rtf": round(measured["rtf"], 3),
            "edits": dict(zip(("substitutions", "deletions", "insertions"), map(sum, zip(*edits)), strict=False)),
        }
    statistics_block = m1_statistics(counts)
    statistics_block["largest_gap"]["duration_s"] = durations[statistics_block["largest_gap"]["index"]]
    merged = sum(path.stat().st_size for path in (root / MERGED_HF_DIR).rglob("*") if path.is_file())
    return {
        "hardware": record["hardware"],
        "timed_passes": record["repeats"],
        "utterances": len(durations),
        "audio_s": round(sum(durations), 1),
        "ref_tokens": sum(counts["ref_tokens"]),
        "merged_hf_mb": round(merged / 1e6, 1),
        "backends": backends,
        "counts": counts,
        **statistics_block,
    }


def _token_counter(path: Path) -> Callable[[str], int]:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def _dump(value: Any) -> str:
    """Indent objects but keep each list of numbers on one line."""
    text = json.dumps(value, ensure_ascii=False, indent=1)
    return re.sub(r"\[[\s\d.,-]+\]", lambda match: " ".join(match.group().split()), text) + "\n"


def _print_report(audit: dict[str, Any], diagnostics: dict[str, Any]) -> None:
    print("Chinese output with spaces between characters (docs/audit_summary.json)")
    for model in MODEL_NAMES:
        print(f"  {LABELS[model]:<18} {audit['fleurs_cross_rescore'][model]['zh_cjk_spaced_pct']:6.1f}%")
    print("Intervals by utterance and clustered by unique sentence (docs/audit_summary.json)")
    for suite, pairs in audit["bootstrap_fleurs"].items():
        for pair, scopes in pairs.items():
            by_utterance, clustered = scopes["fixed_raw_ref"], scopes["fixed_raw_ref_text_clusters"]
            print(
                f"  {suite[7:9]} {pair:<29} {by_utterance['diff_b_minus_a_pct']:+6.2f} pp"
                f"  {by_utterance['ci95_diff_pct']}  clustered {clustered['ci95_diff_pct']}"
            )
    for section, content in diagnostics.items():
        print(f"{section}\n{_dump(content)}", end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--whisper-tokenizer", type=Path, help=f"tokenizer.json (default: {WHISPER_TOKENIZER})")
    parser.add_argument("--qwen-tokenizer", type=Path, help=f"tokenizer.json (default: {QWEN_TOKENIZER})")
    parser.add_argument("-o", "--output", type=Path, help=f"default: {OUTPUT_JSON}")
    args = parser.parse_args()

    root = args.root.resolve()
    tokenizer_paths = {
        "whisper": args.whisper_tokenizer or root / WHISPER_TOKENIZER,
        "qwen": args.qwen_tokenizer or root / QWEN_TOKENIZER,
    }
    for name, path in tokenizer_paths.items():
        if not path.is_file():
            parser.error(f"{path} not found; pass --{name}-tokenizer")

    verify_public_counts(root / AUDIT_JSON, root / COUNTS_JSON)
    archive, _ = load_archive(root)
    diagnostics = {
        "about": "Written by scripts/run_diagnostics.py. Counts and scores only; no transcript text.",
        "input_sha256": {
            **{f"{name}_tokenizer": _sha256(path) for name, path in tokenizer_paths.items()},
            **{path.name: _sha256(path) for path in sorted((root / M1_DIR).glob("*.json*"))},
        },
        "reference_spacing": reference_spacing(archive),
        "token_inflation": token_inflation(
            archive, {name: _token_counter(path) for name, path in tokenizer_paths.items()}
        ),
        "replay_duration_share": replay_duration_share(archive),
        "opencc_effect": opencc_effect(archive),
        "filler_references": filler_references(archive),
        "m1_edge": m1_edge(root),
    }
    _print_report(json.loads((root / AUDIT_JSON).read_text(encoding="utf-8")), diagnostics)
    output = args.output or root / OUTPUT_JSON
    output.write_text(_dump(diagnostics), encoding="utf-8")
    print(f"Saved {output}")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
