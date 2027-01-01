#!/usr/bin/env python3
"""Fail-closed audit of the archived predictions behind the published tables.

Full audit. Needs the private ``outputs/`` JSONL files. Writes per-utterance edit counts, the audit
summary derived from them, and the generated tables in ``docs/results.md``::

    python scripts/verify_archived_results.py

Public check. Needs only a clone: recomputes every metric and bootstrap interval in
``docs/audit_summary.json`` from the published counts and compares the two in both directions::

    python scripts/verify_archived_results.py --verify-public

Both modes cover the accuracy metrics of eight archived models. They do not cover the CTranslate2
full-set score, RTF, or the M1 latency table, whose per-utterance records are not archived.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from polyglot_asr.eval.error_analysis import (
    BUCKETS,
    analyze_predictions,
    load_predictions,
)
from polyglot_asr.metrics.mer import (
    DEFAULT_NUM_BOOTSTRAP,
    compute_cer,
    compute_mer,
    compute_script_strata,
    compute_wer,
    edit_counts,
    metric_units,
    paired_bootstrap_from_counts,
    split_tokens_by_script,
    tokenize_mixed,
)
from polyglot_asr.metrics.normalizer import (
    FORMAT_NEUTRAL_SPEC_VERSION,
    UNK_MARKER_RE,
    FormatNeutralNormalizer,
    TextNormalizer,
    count_unk_markers,
)
from polyglot_asr.metrics.numerals import LATIN_GLOSS_RE

SCHEMA_VERSION = 3
DEFAULT_SEED = 42

DEFAULT_MODELS: list[tuple[str, str]] = [
    ("exp0_whisper", "outputs/exp0_baseline/predictions/whisper-large-v3-turbo-zero-shot"),
    ("exp0_qwen", "outputs/exp0_baseline/predictions/qwen3-asr-0.6b-zero-shot"),
    ("exp1_attn", "outputs/exp1_whisper_lora_attn/eval/predictions/exp1_whisper_lora_attn"),
    ("exp2_all", "outputs/exp2_whisper_lora_all/eval/predictions/exp2_whisper_lora_all"),
    ("exp3_dora", "outputs/exp3_whisper_dora_replay/eval/predictions/exp3_whisper_dora_replay"),
    ("exp5_qwen", "outputs/exp5_qwen3_asr_lora/eval/predictions/exp5_qwen3_asr_lora"),
    ("exp5b_reg", "outputs/exp5b_qwen3_asr_lora_reg/eval/predictions/exp5b_qwen3_asr_lora_reg"),
    ("exp5c_raw", "outputs/exp5c_qwen3_asr_lora_raw/eval/predictions/exp5c_qwen3_asr_lora_raw"),
]
MODEL_NAMES = tuple(name for name, _ in DEFAULT_MODELS)
LABELS = {
    "exp0_whisper": "Whisper zero-shot",
    "exp0_qwen": "Qwen zero-shot",
    "exp1_attn": "exp1",
    "exp2_all": "exp2",
    "exp3_dora": "exp3",
    "exp5_qwen": "exp5",
    "exp5b_reg": "exp5b",
    "exp5c_raw": "exp5c",
}

ASCEND = "ascend_test"
SUITE_PRIMARY_METRIC = {
    ASCEND: "mer",
    "fleurs_zh_test": "cer",
    "fleurs_ja_test": "cer",
    "fleurs_en_test": "wer",
}
SUITES = tuple(SUITE_PRIMARY_METRIC)
FLEURS_SUITES = SUITES[1:]
EXPECTED_SAMPLES = {ASCEND: 1197, **dict.fromkeys(FLEURS_SUITES, 350)}

ASCEND_PAIRS = [
    ("exp0_whisper", "exp1_attn"),
    ("exp0_whisper", "exp2_all"),
    ("exp0_whisper", "exp3_dora"),
    ("exp1_attn", "exp2_all"),
    ("exp2_all", "exp3_dora"),
    ("exp0_qwen", "exp2_all"),
    ("exp0_qwen", "exp5_qwen"),
    ("exp0_qwen", "exp5b_reg"),
    ("exp0_qwen", "exp5c_raw"),
    ("exp5_qwen", "exp5b_reg"),
    ("exp5b_reg", "exp5c_raw"),
    ("exp2_all", "exp5c_raw"),
]
# Every fine-tuned model is compared with its own zero-shot baseline, plus the two recipe steps.
FLEURS_PAIRS = [
    ("exp0_whisper", "exp1_attn"),
    ("exp0_whisper", "exp2_all"),
    ("exp0_whisper", "exp3_dora"),
    ("exp1_attn", "exp2_all"),
    ("exp0_qwen", "exp5_qwen"),
    ("exp0_qwen", "exp5b_reg"),
    ("exp0_qwen", "exp5c_raw"),
    ("exp5b_reg", "exp5c_raw"),
]

# Bootstrap scope -> (count table, reference stratum or None for the whole suite).
ASCEND_SCOPES: dict[str, tuple[str, str | None]] = {
    "all": ("mer", None),
    "all_format_neutral": ("mer_format_neutral", None),
    "true_code_switched": ("mer", "code_switched"),
    "true_code_switched_format_neutral": ("mer_format_neutral", "code_switched"),
    "embedded_cjk": ("cjk_cer", "code_switched"),
    "embedded_english": ("latin_wer", "code_switched"),
    "cjk_only": ("mer", "cjk_only"),
    "latin_only": ("latin_wer", "latin_only"),
}
# Published layout. Anything missing or extra in the counts file is an error.
CJK_SPACE_RE = re.compile(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]")
REFERENCE_COLUMNS = ("columns_cer", "columns_wer")
TABLES = {
    ASCEND: ("mer", "cjk_cer", "latin_wer", "mer_format_neutral", "mer_unk_scored"),
    "fleurs_zh_test": (
        "fixed_old", "fixed_raw", "format_neutral", "fixed_raw_without_gloss", "mer_raw", *REFERENCE_COLUMNS,
    ),
    "fleurs_ja_test": ("fixed_old", "fixed_raw", "format_neutral", *REFERENCE_COLUMNS),
    "fleurs_en_test": ("fixed_old", "fixed_raw", "format_neutral", *REFERENCE_COLUMNS),
}
REFERENCE_FIELDS = {
    ASCEND: ("script", "switches", "unk_markers"),
    **dict.fromkeys(FLEURS_SUITES, ("text_cluster", "has_digit", "gloss_spans", "columns_differ")),
}
OUTPUT_FIELDS = {
    ASCEND: ("script", "unk_markers", "boundary_errors"),
    **dict.fromkeys(FLEURS_SUITES, ("cjk_spaced", "utf8_replacement")),
}
# Sections that the counts file cannot reproduce because they describe the private files.
PRIVATE_SECTIONS = {
    "alignment": "row order, recording ids, durations and reference text agree across the 32 prediction files",
    "input_sha256": "the published digests belong to the prediction files (both public files must agree on them)",
}

RESULTS_MD = "docs/results.md"
TABLES_START = "<!-- AUTO-GENERATED-AUDIT-TABLES:START -->\n"
TABLES_END = "<!-- AUTO-GENERATED-AUDIT-TABLES:END -->"


class AuditFailureError(RuntimeError):
    """Raised when archived predictions or published files fail an integrity check."""


# --------------------------------------------------------------------------------------------------
# Private predictions -> per-utterance counts (no transcript text leaves this section)
# --------------------------------------------------------------------------------------------------


def load_archive(root: Path) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, str]]:
    data: dict[str, dict[str, list[dict[str, Any]]]] = {}
    digests: dict[str, str] = {}
    for name, prefix in DEFAULT_MODELS:
        data[name] = {}
        for suite in SUITES:
            path = root / f"{prefix}__{suite}.jsonl"
            if not path.is_file():
                raise AuditFailureError(f"Missing archived prediction file: {path}")
            data[name][suite] = load_predictions(path)
            digests[f"{name}__{suite}"] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return data, digests


def _validate_suite_alignment(
    data: dict[str, dict[str, list[dict[str, Any]]]],
    models: list[tuple[str, str]],
    expected_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Require the same recordings in the same order for every model before anything is paired."""
    alignment: dict[str, Any] = {}
    base_name = models[0][0]
    for suite in SUITES:
        base = data[base_name][suite]
        if expected_counts and len(base) != expected_counts[suite]:
            raise AuditFailureError(f"{suite}: expected {expected_counts[suite]} rows, got {len(base)}")

        def column(rows: list[dict[str, Any]], key: str) -> list[Any]:
            return [round(float(row[key]), 4) if key == "duration" else row.get(key) for row in rows]

        ids = column(base, "sample_id")
        has_ids = all(isinstance(value, str) and value for value in ids)
        for key in ("index", "sample_id") if has_ids else ("index",):
            if len(set(column(base, key))) != len(base):
                raise AuditFailureError(f"{suite}: duplicate {key} in {base_name}")
        same_text = {}
        for name, _ in models:
            rows = data[name][suite]
            if len(rows) != len(base):
                raise AuditFailureError(f"{suite}: row count mismatch in {name} ({len(rows)} vs {len(base)})")
            for key in ("index", "sample_id", "duration"):
                if column(rows, key) != column(base, key):
                    raise AuditFailureError(f"{suite}: {key} mismatch in {name}")
            same_text[name] = column(rows, "reference") == column(base, "reference")
            # exp5c was scored against the other FLEURS reference column, see _extract_fleurs.
            if not same_text[name] and (suite == ASCEND or name != "exp5c_raw"):
                raise AuditFailureError(f"{suite}: reference mismatch in {name}")
        alignment[suite] = {
            "num_samples": len(base),
            "recording_ids_present": has_ids,
            "same_reference_text_as_exp0": same_text,
        }
    return alignment


def _script(units: list[str]) -> str:
    cjk, latin = split_tokens_by_script(units)
    if cjk and latin:
        return "code_switched"
    return "cjk_only" if cjk else "latin_only" if latin else "empty"


def _mer_units_keeping_unk(text: str, normalizer: TextNormalizer) -> list[str]:
    """MER units with each literal [UNK] kept as one unit that no reference can match."""
    units: list[str] = []
    for position, segment in enumerate(UNK_MARKER_RE.split(text)):
        if position:
            units.append("\ufffc")
        units.extend(tokenize_mixed(segment, normalizer))
    return units


def _table(metric: str, refs: list[list[str]], outputs: dict[str, list[list[str]]]) -> dict[str, Any]:
    """Tabulate [substitutions, deletions, insertions] per utterance against one reference."""
    return {
        "metric": metric,
        "ref_units": [len(ref) for ref in refs],
        "edits": {
            name: [list(edit_counts(ref, hyp)[:3]) for ref, hyp in zip(refs, hyps, strict=True)]
            for name, hyps in outputs.items()
        },
    }


def _extract_ascend(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    strict, neutral = TextNormalizer(), FormatNeutralNormalizer()
    refs = [row["reference"] for row in rows[MODEL_NAMES[0]]]
    hyps = {name: [row["hypothesis"] for row in rows[name]] for name in MODEL_NAMES}
    ref_units = [tokenize_mixed(ref, strict) for ref in refs]
    hyp_units = {name: [tokenize_mixed(hyp, strict) for hyp in texts] for name, texts in hyps.items()}
    diagnosed = {name: analyze_predictions(rows[name], top_k=0, normalizer=strict)["utterances"] for name in MODEL_NAMES}

    def script_table(metric: str, side: int) -> dict[str, Any]:
        def pick(units: list[list[str]]) -> list[list[str]]:
            return [split_tokens_by_script(unit)[side] for unit in units]

        return _table(metric, pick(ref_units), {name: pick(units) for name, units in hyp_units.items()})

    return {
        "num_samples": len(refs),
        "reference": {
            "script": [_script(units) for units in ref_units],
            "switches": [row["switches"] for row in diagnosed[MODEL_NAMES[0]]],
            "unk_markers": [count_unk_markers(ref) for ref in refs],
        },
        "outputs": {
            name: {
                "script": [_script(units) for units in hyp_units[name]],
                "unk_markers": [count_unk_markers(hyp) for hyp in hyps[name]],
                "boundary_errors": [row["A"]["counts"].get("boundary", 0) for row in diagnosed[name]],
            }
            for name in MODEL_NAMES
        },
        "tables": {
            "mer": _table("mer", ref_units, hyp_units),
            "cjk_cer": script_table("cer", 0),
            "latin_wer": script_table("wer", 1),
            "mer_format_neutral": _table(
                "mer",
                [tokenize_mixed(ref, neutral) for ref in refs],
                {name: [tokenize_mixed(hyp, neutral) for hyp in texts] for name, texts in hyps.items()},
            ),
            "mer_unk_scored": _table(
                "mer",
                ref_units,
                {name: [_mer_units_keeping_unk(hyp, strict) for hyp in texts] for name, texts in hyps.items()},
            ),
        },
    }


def _extract_fleurs(suite: str, rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    strict, neutral = TextNormalizer(), FormatNeutralNormalizer()
    metric = SUITE_PRIMARY_METRIC[suite]
    # exp5c was scored against `raw_transcription`, every other model against `transcription`.
    old = [row["reference"] for row in rows["exp0_qwen"]]
    raw = [row["reference"] for row in rows["exp5c_raw"]]
    hyps = {name: [row["hypothesis"] for row in rows[name]] for name in MODEL_NAMES}

    def units(texts: Iterable[str], normalizer: TextNormalizer = strict, unit: str = metric) -> list[list[str]]:
        return [metric_units(text, unit, normalizer) for text in texts]

    strict_units = {name: units(texts) for name, texts in hyps.items()}
    tables = {
        "fixed_old": _table(metric, units(old), strict_units),
        "fixed_raw": _table(metric, units(raw), strict_units),
        "format_neutral": _table(
            metric, units(raw, neutral), {name: units(texts, neutral) for name, texts in hyps.items()}
        ),
        "columns_cer": _table("cer", units(old, unit="cer"), {"raw_transcription": units(raw, unit="cer")}),
        "columns_wer": _table("wer", units(old, unit="wer"), {"raw_transcription": units(raw, unit="wer")}),
    }
    if suite == "fleurs_zh_test":
        without_gloss = [LATIN_GLOSS_RE.sub("", ref) for ref in raw]
        tables["fixed_raw_without_gloss"] = _table(metric, units(without_gloss), strict_units)
        tables["mer_raw"] = _table(
            "mer", units(raw, unit="mer"), {name: units(texts, unit="mer") for name, texts in hyps.items()}
        )
    clusters: dict[str, int] = {}
    return {
        "num_samples": len(raw),
        "reference": {
            "text_cluster": [clusters.setdefault(ref, len(clusters)) for ref in raw],
            "has_digit": [int(any(ch.isdigit() for ch in ref)) for ref in raw],
            "gloss_spans": [len(LATIN_GLOSS_RE.findall(ref)) for ref in raw],
            "columns_differ": [int(strict(a) != strict(b)) for a, b in zip(old, raw, strict=True)],
        },
        "outputs": {
            name: {
                "cjk_spaced": [int(CJK_SPACE_RE.search(hyp) is not None) for hyp in texts],
                "utf8_replacement": [int("\ufffd" in hyp) for hyp in texts],
            }
            for name, texts in hyps.items()
        },
        "tables": tables,
    }


def _cross_check_with_corpus_metrics(data: dict[str, Any], audit: dict[str, Any]) -> None:
    """Recompute headline scores from text with the corpus-level metrics used by the evaluator."""
    strict, neutral = TextNormalizer(), FormatNeutralNormalizer()
    raw = {suite: [row["reference"] for row in data["exp5c_raw"][suite]] for suite in SUITES}
    for name in MODEL_NAMES:
        hyps = {suite: [row["hypothesis"] for row in data[name][suite]] for suite in SUITES}
        recomputed: dict[str, Any] = {
            f"ascend_strata.{name}.all_mer_pct": compute_mer(raw[ASCEND], hyps[ASCEND], strict),
            f"ascend_strata.{name}.all_mer_format_neutral_pct": compute_mer(raw[ASCEND], hyps[ASCEND], neutral),
        }
        for suite in FLEURS_SUITES:
            score = compute_cer if SUITE_PRIMARY_METRIC[suite] == "cer" else compute_wer
            prefix = _fleurs_prefix(suite)
            path = f"fleurs_cross_rescore.{name}.{prefix}"
            recomputed[f"{path}_fixed_raw_pct"] = score(raw[suite], hyps[suite], strict)
            recomputed[f"{path}_format_neutral_pct"] = score(raw[suite], hyps[suite], neutral)
        for path, value in recomputed.items():
            section, _, field = path.split(".")
            if audit[section][name][field] != round(value * 100.0, 2):
                raise AuditFailureError(f"{path}: {audit[section][name][field]} != {value * 100.0:.2f} from text")
        if audit["ascend_strata"][name]["strata"] != compute_script_strata(raw[ASCEND], hyps[ASCEND], strict):
            raise AuditFailureError(f"ascend_strata.{name}.strata disagrees with compute_script_strata")


# --------------------------------------------------------------------------------------------------
# Per-utterance counts -> audit (shared by the full audit and the public check)
# --------------------------------------------------------------------------------------------------

Pairs = list[tuple[int, int]]


def _pair_key(a: str, b: str) -> str:
    return f"{a}__vs__{b}"


def _fleurs_prefix(suite: str) -> str:
    return f"{suite.split('_')[1]}_{SUITE_PRIMARY_METRIC[suite]}"


def _pairs(block: dict[str, Any], table: str, name: str, members: Iterable[int] | None = None) -> Pairs:
    """Return (errors, reference units) per utterance, optionally for a subset."""
    units, edits = block["tables"][table]["ref_units"], block["tables"][table]["edits"][name]
    return [(sum(edits[i]), units[i]) for i in (range(len(units)) if members is None else members)]


def _pct(pairs: Pairs) -> float | None:
    units = sum(n for _, n in pairs)
    return round(sum(e for e, _ in pairs) / units * 100.0, 2) if units else None


def _share(part: int, whole: int) -> float:
    return round(part / whole * 100.0, 1)


def _edit_totals(block: dict[str, Any], table: str, name: str, members: Iterable[int] | None = None) -> dict[str, int]:
    edits = block["tables"][table]["edits"][name]
    rows = edits if members is None else [edits[i] for i in members]
    return {
        key: sum(row[k] for row in rows) for k, key in enumerate(("substitutions", "deletions", "insertions"))
    }


def _by_cluster(pairs: Pairs, clusters: list[int]) -> Pairs:
    """Pool utterances that share a reference text so that resampling draws whole texts."""
    totals = [[0, 0] for _ in range(max(clusters) + 1)]
    for (errors, units), cluster in zip(pairs, clusters, strict=True):
        totals[cluster][0] += errors
        totals[cluster][1] += units
    return [(errors, units) for errors, units in totals]


def _bootstrap(a: Pairs, b: Pairs, pub: dict[str, Any]) -> dict[str, Any]:
    result = paired_bootstrap_from_counts(a, b, num_bootstrap=pub["num_bootstrap"], seed=pub["seed"]).to_dict()
    keep = (
        "metric_a_pct", "metric_b_pct", "diff_b_minus_a_pct", "relative_reduction_pct", "ci95_diff_pct",
        "p_value", "zero_crossing_draws", "valid_bootstrap_draws", "num_samples",
    )  # fmt: skip
    return {key: result[key] for key in keep}


def _derive_ascend_strata(block: dict[str, Any]) -> dict[str, Any]:
    scripts, switches = block["reference"]["script"], block["reference"]["switches"]
    everyone = range(block["num_samples"])
    strata = {s: [i for i in everyone if scripts[i] == s] for s in ("cjk_only", "code_switched", "latin_only")}
    buckets: dict[str, list[int]] = {bucket: [] for bucket in BUCKETS}
    for i in everyone:
        buckets[BUCKETS[0 if not switches[i] else 1 if switches[i] <= 2 else 2]].append(i)

    report = {}
    for name, output in block["outputs"].items():
        no_cjk = [i for i in everyone if output["script"][i] in ("latin_only", "empty")]
        report[name] = {
            "num_samples": block["num_samples"],
            "all_mer_pct": _pct(_pairs(block, "mer", name)),
            "all_mer_format_neutral_pct": _pct(_pairs(block, "mer_format_neutral", name)),
            "edits": _edit_totals(block, "mer", name),
            "strata": {
                stratum: {
                    "num_samples": len(members),
                    "mer_pct": _pct(_pairs(block, "mer", name, members)),
                    "cjk_cer_pct": _pct(_pairs(block, "cjk_cer", name, members)),
                    "latin_wer_pct": _pct(_pairs(block, "latin_wer", name, members)),
                    "latin_ref_tokens": sum(n for _, n in _pairs(block, "latin_wer", name, members)),
                }
                for stratum, members in strata.items()
            },
            "switch_buckets": {
                bucket: {
                    "samples": len(members),
                    "errors": sum(e for e, _ in _pairs(block, "mer", name, members)),
                    "tokens": sum(n for _, n in _pairs(block, "mer", name, members)),
                    "mer_pct": _pct(_pairs(block, "mer", name, members)),
                }
                for bucket, members in buckets.items()
            },
            "boundary_errors": sum(output["boundary_errors"]),
            "dropped_output": output["script"].count("empty"),
            "no_cjk_output": {s: sum(scripts[i] == s for i in no_cjk) for s in ("cjk_only", "code_switched")},
            "unk_markers": {
                "utterances": sum(count > 0 for count in output["unk_markers"]),
                "markers": sum(output["unk_markers"]),
                "all_mer_unk_scored_pct": _pct(_pairs(block, "mer_unk_scored", name)),
            },
        }
    return report


def _derive_point_estimates(pub: dict[str, Any]) -> dict[str, Any]:
    """Derive everything that needs no resampling."""
    ascend, suites = pub["suites"][ASCEND], pub["suites"]
    zh = suites["fleurs_zh_test"]
    rescore: dict[str, Any] = {}
    for name in MODEL_NAMES:
        row: dict[str, Any] = {}
        for suite in FLEURS_SUITES:
            prefix, block = _fleurs_prefix(suite), suites[suite]
            row[f"{prefix}_fixed_old_pct"] = _pct(_pairs(block, "fixed_old", name))
            row[f"{prefix}_fixed_raw_pct"] = _pct(_pairs(block, "fixed_raw", name))
            row[f"{prefix}_format_neutral_pct"] = _pct(_pairs(block, "format_neutral", name))
            for label, flag in (("without", 0), ("with", 1)):
                members = [i for i, digit in enumerate(block["reference"]["has_digit"]) if digit == flag]
                row[f"{prefix}_fixed_raw_{label}_digits_pct"] = _pct(_pairs(block, "fixed_raw", name, members))
        flags = zh["outputs"][name]
        row |= {
            "zh_mer_fixed_raw_pct": _pct(_pairs(zh, "mer_raw", name)),
            "zh_cer_fixed_raw_without_gloss_pct": _pct(_pairs(zh, "fixed_raw_without_gloss", name)),
            "zh_edits_fixed_raw": _edit_totals(zh, "fixed_raw", name),
            "zh_cjk_spaced_pct": _share(sum(flags["cjk_spaced"]), zh["num_samples"]),
            "zh_utf8_replacement_count": sum(flags["utf8_replacement"]),
        }
        rescore[name] = row

    return {
        "fleurs_references": {
            suite: {
                "num_samples": block["num_samples"],
                "unique_texts": len(set(block["reference"]["text_cluster"])),
                "with_digits": sum(block["reference"]["has_digit"]),
                "with_latin_gloss": sum(count > 0 for count in block["reference"]["gloss_spans"]),
                "latin_gloss_spans": sum(block["reference"]["gloss_spans"]),
                "columns_differ_after_normalization": sum(block["reference"]["columns_differ"]),
                "cer_between_columns_pct": _pct(_pairs(block, "columns_cer", "raw_transcription")),
                "wer_between_columns_pct": _pct(_pairs(block, "columns_wer", "raw_transcription")),
            }
            for suite, block in suites.items()
            if suite != ASCEND
        },
        "fleurs_cross_rescore": rescore,
        "ascend_references": {
            "num_samples": ascend["num_samples"],
            "unk_utterances": sum(count > 0 for count in ascend["reference"]["unk_markers"]),
            "unk_markers": sum(ascend["reference"]["unk_markers"]),
        },
        "ascend_strata": _derive_ascend_strata(ascend),
    }


def _whole_utterance_sensitivity(pub: dict[str, Any], baseline: str, candidate: str) -> dict[str, Any]:
    """Split the gain over a baseline that sometimes answers Chinese speech without any CJK output."""
    block = pub["suites"][ASCEND]
    scripts, output = block["reference"]["script"], block["outputs"][baseline]["script"]
    missed = {
        i
        for i in range(block["num_samples"])
        if scripts[i] in ("cjk_only", "code_switched") and output[i] in ("latin_only", "empty")
    }
    kept = [i for i in range(block["num_samples"]) if i not in missed]
    mixed = [i for i, script in enumerate(scripts) if script == "code_switched"]
    mixed_missed = [i for i in mixed if i in missed]
    mixed_kept = [i for i in mixed if i not in missed]

    def removed(table: str, members: Iterable[int] | None = None) -> int:
        a, b = (_pairs(block, table, name, members) for name in (baseline, candidate))
        return sum(e for e, _ in a) - sum(e for e, _ in b)

    before, after = (_edit_totals(block, "latin_wer", name, mixed) for name in (baseline, candidate))
    return {
        "missed_utterances": {"cjk_only": len(missed) - len(mixed_missed), "code_switched": len(mixed_missed)},
        "missed_share_of_baseline_errors_pct": _share(
            sum(e for e, _ in _pairs(block, "mer", baseline, sorted(missed))),
            sum(e for e, _ in _pairs(block, "mer", baseline)),
        ),
        "embedded_english_errors_removed": removed("latin_wer", mixed),
        "embedded_english_errors_removed_by_type": {key: before[key] - after[key] for key in before},
        "embedded_english_errors_removed_in_missed": removed("latin_wer", mixed_missed),
        "all_excluding_missed": _bootstrap(
            _pairs(block, "mer", baseline, kept), _pairs(block, "mer", candidate, kept), pub
        ),
        "embedded_english_excluding_missed": _bootstrap(
            _pairs(block, "latin_wer", baseline, mixed_kept), _pairs(block, "latin_wer", candidate, mixed_kept), pub
        ),
    }


def _outlier_sensitivity(pub: dict[str, Any], suite: str, table: str, a: str, b: str, index: int) -> dict[str, Any]:
    block = pub["suites"][suite]
    others = [i for i in range(block["num_samples"]) if i != index]
    return {
        "outlier_index": index,
        "ref_units": block["tables"][table]["ref_units"][index],
        "edits_sdi": {name: block["tables"][table]["edits"][name][index] for name in (a, b)},
        "bootstrap_excl_outlier": _bootstrap(_pairs(block, table, a, others), _pairs(block, table, b, others), pub),
    }


def _derive_bootstraps(pub: dict[str, Any]) -> dict[str, Any]:
    ascend = pub["suites"][ASCEND]
    scripts = ascend["reference"]["script"]
    strata: dict[str | None, list[int]] = {None: list(range(ascend["num_samples"]))}
    for stratum in ("cjk_only", "code_switched", "latin_only"):
        strata[stratum] = [i for i, script in enumerate(scripts) if script == stratum]
    bootstrap_ascend: dict[str, Any] = {_pair_key(a, b): {} for a, b in ASCEND_PAIRS}
    for scope, (table, stratum) in ASCEND_SCOPES.items():
        for a, b in ASCEND_PAIRS:
            bootstrap_ascend[_pair_key(a, b)][scope] = _bootstrap(
                _pairs(ascend, table, a, strata[stratum]), _pairs(ascend, table, b, strata[stratum]), pub
            )

    bootstrap_fleurs: dict[str, Any] = {}
    for suite in FLEURS_SUITES:
        block = pub["suites"][suite]
        clusters = block["reference"]["text_cluster"]
        no_digits = [i for i, digit in enumerate(block["reference"]["has_digit"]) if not digit]
        scopes: dict[str, Callable[[str], Pairs]] = {
            "fixed_old_ref": lambda name, block=block: _pairs(block, "fixed_old", name),
            "fixed_raw_ref": lambda name, block=block: _pairs(block, "fixed_raw", name),
            "fixed_raw_ref_text_clusters": lambda name, block=block, clusters=clusters: _by_cluster(
                _pairs(block, "fixed_raw", name), clusters
            ),
            "fixed_raw_ref_without_digits": lambda name, block=block, members=no_digits: _pairs(
                block, "fixed_raw", name, members
            ),
            "format_neutral": lambda name, block=block: _pairs(block, "format_neutral", name),
        }
        bootstrap_fleurs[suite] = {
            _pair_key(a, b): {scope: _bootstrap(counts(a), counts(b), pub) for scope, counts in scopes.items()}
            for a, b in FLEURS_PAIRS
        }

    return {
        "bootstrap_ascend": bootstrap_ascend,
        "bootstrap_fleurs": bootstrap_fleurs,
        "whole_utterance_sensitivity": {
            _pair_key("exp0_whisper", "exp2_all"): _whole_utterance_sensitivity(pub, "exp0_whisper", "exp2_all")
        },
        "outlier_sensitivity": {
            "exp1_vs_exp2_ascend_excl_idx949": _outlier_sensitivity(pub, ASCEND, "mer", "exp1_attn", "exp2_all", 949),
            "exp5b_vs_exp5c_fleurs_ja_excl_idx115": _outlier_sensitivity(
                pub, "fleurs_ja_test", "fixed_raw", "exp5b_reg", "exp5c_raw", 115
            ),
        },
    }


# --------------------------------------------------------------------------------------------------
# Public verification
# --------------------------------------------------------------------------------------------------

METADATA_KEYS = (
    "schema_version", "num_bootstrap", "seed", "opencc_active", "format_neutral_spec_version", "input_sha256",
)  # fmt: skip


def _require_keys(path: str, actual: Any, expected: Iterable[str]) -> None:
    if not isinstance(actual, dict):
        raise AuditFailureError(f"{path}: expected an object, got {type(actual).__name__}")
    wanted = set(expected)
    missing, unexpected = sorted(wanted - set(actual)), sorted(set(actual) - wanted)
    if missing or unexpected:
        raise AuditFailureError(f"{path}: missing keys {missing}, unexpected keys {unexpected}")


def _check_public_layout(pub: dict[str, Any]) -> None:
    """Reject a counts file whose models, tables, lengths, or cell values are not plausible."""
    _require_keys("counts", pub, (*METADATA_KEYS, "suites"))
    if pub["schema_version"] != SCHEMA_VERSION:
        raise AuditFailureError(f"counts.schema_version: expected {SCHEMA_VERSION}, got {pub['schema_version']!r}")
    if pub["format_neutral_spec_version"] != FORMAT_NEUTRAL_SPEC_VERSION:
        raise AuditFailureError("counts.format_neutral_spec_version does not match this checkout")
    _require_keys("counts.input_sha256", pub["input_sha256"], (f"{m}__{s}" for m in MODEL_NAMES for s in SUITES))
    _require_keys("counts.suites", pub["suites"], SUITES)
    for suite, block in pub["suites"].items():
        path, expected = f"counts.{suite}", EXPECTED_SAMPLES[suite]
        _require_keys(path, block, ("num_samples", "reference", "outputs", "tables"))
        if block["num_samples"] != expected:
            raise AuditFailureError(f"{path}.num_samples: expected {expected}, got {block['num_samples']!r}")
        columns: dict[str, list[Any]] = {}
        _require_keys(f"{path}.reference", block["reference"], REFERENCE_FIELDS[suite])
        columns |= {f"reference.{field}": values for field, values in block["reference"].items()}
        _require_keys(f"{path}.outputs", block["outputs"], MODEL_NAMES)
        for name, fields in block["outputs"].items():
            _require_keys(f"{path}.outputs.{name}", fields, OUTPUT_FIELDS[suite])
            columns |= {f"outputs.{name}.{field}": values for field, values in fields.items()}
        _require_keys(f"{path}.tables", block["tables"], TABLES[suite])
        for table, content in block["tables"].items():
            _require_keys(f"{path}.tables.{table}", content, ("metric", "ref_units", "edits"))
            outputs = ("raw_transcription",) if table in REFERENCE_COLUMNS else MODEL_NAMES
            _require_keys(f"{path}.tables.{table}.edits", content["edits"], outputs)
            columns[f"tables.{table}.ref_units"] = content["ref_units"]
            columns |= {f"tables.{table}.edits.{name}": rows for name, rows in content["edits"].items()}
        for column, values in columns.items():
            if not isinstance(values, list) or len(values) != expected:
                raise AuditFailureError(f"{path}.{column}: expected {expected} entries")
        for table, content in block["tables"].items():
            for name, rows in content["edits"].items():
                for i, (row, units) in enumerate(zip(rows, content["ref_units"])):
                    valid = len(row) == 3 and all(type(v) is int and v >= 0 for v in row) and row[0] + row[1] <= units
                    if not valid:
                        raise AuditFailureError(f"{path}.tables.{table}.edits.{name}[{i}]: impossible edit counts {row}")


def _compare(expected: Any, actual: Any, path: str, checked: Counter[str]) -> None:
    """Require two JSON trees to be identical and count compared values per top-level section."""
    if isinstance(expected, dict):
        _require_keys(path, actual, expected)
        for key, value in expected.items():
            _compare(value, actual[key], f"{path}.{key}", checked)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AuditFailureError(f"{path}: expected {len(expected)} entries")
        for i, value in enumerate(expected):
            _compare(value, actual[i], f"{path}[{i}]", checked)
    elif type(expected) is not type(actual) or expected != actual:
        raise AuditFailureError(f"{path}: published {actual!r}, recomputed {expected!r}")
    else:
        checked[path.split(".")[1]] += 1


def _check_alignment_block(alignment: Any) -> None:
    _require_keys("audit.alignment", alignment, SUITES)
    for suite, block in alignment.items():
        path = f"audit.alignment.{suite}"
        _require_keys(path, block, ("num_samples", "recording_ids_present", "same_reference_text_as_exp0"))
        if block["num_samples"] != EXPECTED_SAMPLES[suite]:
            raise AuditFailureError(f"{path}.num_samples: expected {EXPECTED_SAMPLES[suite]}")
        _require_keys(f"{path}.same_reference_text_as_exp0", block["same_reference_text_as_exp0"], MODEL_NAMES)


def verify_audit(audit: dict[str, Any], pub: dict[str, Any]) -> Counter[str]:
    """Recompute the audit from per-utterance counts and require an exact match in both directions."""
    checked: Counter[str] = Counter()
    _check_public_layout(pub)
    _require_keys("audit", audit, (*METADATA_KEYS, *AUDIT_SECTIONS))
    for key in METADATA_KEYS:
        _compare(pub[key], audit[key], f"audit.{key}", checked)
    _check_alignment_block(audit["alignment"])
    pair_keys = {"bootstrap_ascend": ASCEND_PAIRS, **{f"bootstrap_fleurs.{s}": FLEURS_PAIRS for s in FLEURS_SUITES}}
    for section, pairs in pair_keys.items():
        block: Any = audit
        for part in section.split("."):
            block = block.get(part) if isinstance(block, dict) else None
        _require_keys(f"audit.{section}", block, (_pair_key(a, b) for a, b in pairs))
    # Point estimates take milliseconds, so a tampered score is reported before any resampling.
    for derive in (_derive_point_estimates, _derive_bootstraps):
        for section, expected in json.loads(json.dumps(derive(pub))).items():
            _compare(expected, audit[section], f"audit.{section}", checked)
    return checked


AUDIT_SECTIONS = (
    "alignment",
    "fleurs_references",
    "fleurs_cross_rescore",
    "ascend_references",
    "ascend_strata",
    "bootstrap_ascend",
    "bootstrap_fleurs",
    "whole_utterance_sensitivity",
    "outlier_sensitivity",
)


def verify_public_counts(audit_path: Path, counts_path: Path) -> Counter[str]:
    """Verify the published audit file using only the published counts file."""
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    with gzip.open(counts_path, "rt", encoding="utf-8") as handle:
        pub = json.load(handle)
    return verify_audit(audit, pub)


# --------------------------------------------------------------------------------------------------
# Markdown tables
# --------------------------------------------------------------------------------------------------


def _delta(result: dict[str, Any]) -> str:
    low, high = result["ci95_diff_pct"]
    cell = f"{result['diff_b_minus_a_pct']:+.2f} [{low:+.2f}, {high:+.2f}]"
    if not result["zero_crossing_draws"]:
        return cell
    return f"{cell}, p={result['p_value']:.3f}{' (n.s.)' if result['p_value'] >= 0.05 else ''}"


def _markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    align = [":---", *[":---:"] * (len(header) - 1)]
    return ["| " + " | ".join(row) + " |" for row in (header, align, *rows)]


def render_audit_markdown_tables(audit: dict[str, Any]) -> str:
    """Render every generated table in docs/results.md from the audit file."""
    rescore, strata, refs = audit["fleurs_cross_rescore"], audit["ascend_strata"], audit["fleurs_references"]
    zh_refs = refs["fleurs_zh_test"]
    resamples = f"{audit['num_bootstrap']:,}"

    def pct(value: float) -> str:
        return f"{value:.2f}%"

    lines = ["### Table A — FLEURS scores in both scoring views", ""]
    lines += [
        "All models are scored against the same references. Strict cells show `raw_transcription` / `transcription`.",
        "",
    ]
    columns = [("ZH CER", "zh_cer"), ("JA CER", "ja_cer"), ("EN WER", "en_wer")]
    lines += _markdown_table(
        ["Model", *(f"{label} {view} ↓" for label, _ in columns for view in ("strict", "format-neutral"))],
        [
            [
                LABELS[name],
                *(
                    cell
                    for _, key in columns
                    for cell in (
                        f"{pct(rescore[name][f'{key}_fixed_raw_pct'])} / {pct(rescore[name][f'{key}_fixed_old_pct'])}",
                        pct(rescore[name][f"{key}_format_neutral_pct"]),
                    )
                ),
            ]
            for name in MODEL_NAMES
        ],
    )

    digits = zh_refs["with_digits"]
    lines += ["", "### Table B — What the strict FLEURS-ZH errors consist of", ""]
    lines += _markdown_table(
        [
            "Model",
            "Sub / Del / Ins ↓",
            "Spaced output",
            "`U+FFFD`",
            "MER ↓",
            "CER without Latin glosses ↓",
            f"CER, refs without digits ({zh_refs['num_samples'] - digits}) ↓",
            f"CER, refs with digits ({digits}) ↓",
        ],
        [
            [
                LABELS[name],
                " / ".join(f"{count:,}" for count in rescore[name]["zh_edits_fixed_raw"].values()),
                f"{rescore[name]['zh_cjk_spaced_pct']:.1f}%",
                str(rescore[name]["zh_utf8_replacement_count"]),
                pct(rescore[name]["zh_mer_fixed_raw_pct"]),
                pct(rescore[name]["zh_cer_fixed_raw_without_gloss_pct"]),
                pct(rescore[name]["zh_cer_fixed_raw_without_digits_pct"]),
                pct(rescore[name]["zh_cer_fixed_raw_with_digits_pct"]),
            ]
            for name in MODEL_NAMES
        ],
    )

    sizes = {stratum: block["num_samples"] for stratum, block in strata[MODEL_NAMES[0]]["strata"].items()}
    many = strata[MODEL_NAMES[0]]["switch_buckets"]["3+"]["samples"]
    lines += ["", "### Table C — ASCEND by script content of the reference", ""]
    lines += _markdown_table(
        [
            "Model",
            f"All ({strata[MODEL_NAMES[0]]['num_samples']:,}) MER ↓",
            "All, format-neutral MER ↓",
            f"CJK-only ({sizes['cjk_only']}) MER ↓",
            f"Code-switched ({sizes['code_switched']}) MER ↓",
            "CS embedded CJK CER ↓",
            "CS embedded EN WER ↓",
            f"EN-only ({sizes['latin_only']}) WER ↓",
            f"3+ switches ({many}) MER ↓",
            "Boundary errors ↓",
        ],
        [
            [
                LABELS[name],
                pct(row["all_mer_pct"]),
                pct(row["all_mer_format_neutral_pct"]),
                pct(row["strata"]["cjk_only"]["mer_pct"]),
                pct(row["strata"]["code_switched"]["mer_pct"]),
                pct(row["strata"]["code_switched"]["cjk_cer_pct"]),
                pct(row["strata"]["code_switched"]["latin_wer_pct"]),
                pct(row["strata"]["latin_only"]["latin_wer_pct"]),
                pct(row["switch_buckets"]["3+"]["mer_pct"]),
                str(row["boundary_errors"]),
            ]
            for name, row in strata.items()
        ],
    )

    lines += ["", "### Table D — ASCEND output failures that the headline MER does not show", ""]
    lines += _markdown_table(
        [
            "Model",
            "Utterances with `[UNK]` (markers)",
            "MER if each `[UNK]` is an error ↓",
            f"No CJK in output, CJK-only refs ({sizes['cjk_only']})",
            f"No CJK in output, code-switched refs ({sizes['code_switched']})",
            "No scorable output",
        ],
        [
            [
                LABELS[name],
                f"{row['unk_markers']['utterances']} ({row['unk_markers']['markers']})",
                pct(row["unk_markers"]["all_mer_unk_scored_pct"]),
                str(row["no_cjk_output"]["cjk_only"]),
                str(row["no_cjk_output"]["code_switched"]),
                str(row["dropped_output"]),
            ]
            for name, row in strata.items()
        ],
    )

    lines += [
        "",
        f"### Paired bootstrap tables (B = {resamples}, seed {audit['seed']})",
        "",
        ("Cells are candidate minus baseline in percentage points with a 95% interval; negative is better. "
        f"A cell without a p-value had no resample across zero, which is p = {2 / (audit['num_bootstrap'] + 1):.4f} "
        "under the two-sided rule `2 * (k + 1) / (B + 1)`. `n.s.` marks p ≥ 0.05. "
        "There is no correction for multiple comparisons."),
        "",
        "### Table E — ASCEND comparisons",
        "",
    ]
    scopes = [
        ("All MER", "all"),
        ("All MER, format-neutral", "all_format_neutral"),
        ("Code-switched MER", "true_code_switched"),
        ("CS embedded EN WER", "embedded_english"),
        ("CJK-only MER", "cjk_only"),
        ("EN-only WER", "latin_only"),
    ]
    lines += _markdown_table(
        ["Baseline → candidate", *(label for label, _ in scopes)],
        [
            [
                f"{LABELS[a]} → {LABELS[b]}",
                *(_delta(audit["bootstrap_ascend"][_pair_key(a, b)][scope]) for _, scope in scopes),
            ]
            for a, b in ASCEND_PAIRS
        ],
    )

    lines += ["", "### Table F — FLEURS comparisons (`raw_transcription` references)", ""]
    fleurs_scopes = ("fixed_raw_ref", "fixed_raw_ref_text_clusters", "fixed_raw_ref_without_digits", "format_neutral")
    lines += _markdown_table(
        [
            "Suite, baseline → candidate",
            "Strict",
            "Strict, resampling unique texts",
            "Strict, refs without digits",
            "Format-neutral",
        ],
        [
            [
                f"{label}: {LABELS[a]} → {LABELS[b]}",
                *(_delta(audit["bootstrap_fleurs"][suite][_pair_key(a, b)][scope]) for scope in fleurs_scopes),
            ]
            for (label, _), suite in zip(columns, FLEURS_SUITES, strict=True)
            for a, b in FLEURS_PAIRS
        ],
    )

    gain = audit["whole_utterance_sensitivity"][_pair_key("exp0_whisper", "exp2_all")]
    missed = gain["missed_utterances"]
    pair = audit["bootstrap_ascend"][_pair_key("exp0_whisper", "exp2_all")]
    lines += [
        "",
        "### Table G — Whisper zero-shot → exp2, with and without wrong-language outputs",
        "",
        (f"Zero-shot Whisper returned no CJK for {missed['cjk_only']} CJK-only and {missed['code_switched']} "
        f"code-switched utterances. They hold {gain['missed_share_of_baseline_errors_pct']:.1f}% of its ASCEND errors. "
        f"Of the {gain['embedded_english_errors_removed']} embedded-English errors that exp2 removes, "
        f"{gain['embedded_english_errors_removed_in_missed']} are in those code-switched utterances."),
        "",
    ]
    lines += _markdown_table(
        ["Metric", "Utterances", "Zero-shot", "exp2", "Difference (pp)"],
        [
            [label, f"{res['num_samples']:,}", pct(res["metric_a_pct"]), pct(res["metric_b_pct"]), _delta(res)]
            for label, res in (
                ("ASCEND MER", pair["all"]),
                ("ASCEND MER, excluding them", gain["all_excluding_missed"]),
                ("CS embedded EN WER", pair["embedded_english"]),
                ("CS embedded EN WER, excluding them", gain["embedded_english_excluding_missed"]),
            )
        ],
    )
    return "\n".join(lines) + "\n"


def sync_results_tables(results_md: Path, audit: dict[str, Any], *, write: bool) -> None:
    """Write the generated tables into docs/results.md, or require that they are current."""
    text = results_md.read_text(encoding="utf-8")
    head, start, rest = text.partition(TABLES_START)
    _, end, tail = rest.partition(TABLES_END)
    if not start or not end:
        raise AuditFailureError(f"{results_md}: generated-table markers not found")
    expected = head + start + render_audit_markdown_tables(audit) + end + tail
    if write:
        results_md.write_text(expected, encoding="utf-8")
    elif expected != text:
        raise AuditFailureError(f"{results_md}: generated tables differ from the audit file")


# --------------------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------------------


def run_full_audit(
    root: Path, num_bootstrap: int = DEFAULT_NUM_BOOTSTRAP, seed: int = DEFAULT_SEED
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (audit, per-utterance counts) computed from the private prediction files."""
    data, digests = load_archive(root)
    alignment = _validate_suite_alignment(data, DEFAULT_MODELS, EXPECTED_SAMPLES)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "num_bootstrap": num_bootstrap,
        "seed": seed,
        "opencc_active": TextNormalizer().opencc_active,
        "format_neutral_spec_version": FORMAT_NEUTRAL_SPEC_VERSION,
        "input_sha256": digests,
    }
    by_suite = {suite: {name: data[name][suite] for name in MODEL_NAMES} for suite in SUITES}
    suites = {ASCEND: _extract_ascend(by_suite[ASCEND])}
    suites |= {suite: _extract_fleurs(suite, by_suite[suite]) for suite in FLEURS_SUITES}
    pub = {**metadata, "suites": suites}
    audit = {**metadata, "alignment": alignment, **_derive_point_estimates(pub), **_derive_bootstraps(pub)}
    _cross_check_with_corpus_metrics(data, audit)
    return audit, pub


def _dump_audit(value: Any, depth: int = 0) -> str:
    """Serialize with one line per innermost object, so that a diff shows one line per result."""
    if isinstance(value, dict) and any(isinstance(child, dict) for child in value.values()):
        pad = " " * depth
        body = ",\n".join(f"{pad} {json.dumps(key)}: {_dump_audit(child, depth + 1)}" for key, child in value.items())
        return f"{{\n{body}\n{pad}}}"
    return json.dumps(value, ensure_ascii=False)


def _print_coverage(audit: dict[str, Any], checked: Counter[str], tables_checked: bool) -> None:
    total = sum(checked.values())
    print(f"OK: {total:,} values match (B={audit['num_bootstrap']:,}, seed={audit['seed']}, {len(MODEL_NAMES)} models).")
    for section, count in checked.items():
        if section not in PRIVATE_SECTIONS:
            print(f"  [VERIFIED] {section}: {count:,} values")
    if tables_checked:
        print(f"  [VERIFIED] {RESULTS_MD}: generated tables match the audit file")
    for section, meaning in PRIVATE_SECTIONS.items():
        print(f"  [PRIVATE-ONLY] {section}: {meaning}")
    print("  [NOT COVERED] CTranslate2 full-set MER, RTF, and the M1 latency table: no archived records")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".", help="Repository root.")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_NUM_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("-o", "--output", default="docs/audit_summary.json")
    parser.add_argument("--public-counts", default="docs/public_utterance_counts.json.gz")
    parser.add_argument("--verify-public", action="store_true", help="Check the published files without predictions.")
    parser.add_argument("--print-tables", action="store_true", help="Print the generated Markdown tables.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    audit_path, counts_path, results_md = root / args.output, root / args.public_counts, root / RESULTS_MD
    replaced = (audit_path == root / parser.get_default("output"), counts_path == root / parser.get_default("public_counts"))
    official = all(replaced)
    try:
        if any(replaced) and not official:
            raise AuditFailureError("Pass -o and --public-counts together: the two files describe the same run.")
        if not args.verify_public:
            if official and (args.bootstrap, args.seed) != (DEFAULT_NUM_BOOTSTRAP, DEFAULT_SEED):
                raise AuditFailureError("Use -o and --public-counts to write results with a non-default B or seed.")
            audit, pub = run_full_audit(root, num_bootstrap=args.bootstrap, seed=args.seed)
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_path.write_text(_dump_audit(audit) + "\n", encoding="utf-8")
            counts_path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(pub, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            counts_path.write_bytes(gzip.compress(payload, mtime=0))
            if official:
                sync_results_tables(results_md, audit, write=True)
            print(f"Wrote {audit_path} and {counts_path}.")
        # The files just written go through the same check as a fresh clone.
        checked = verify_public_counts(audit_path, counts_path)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if official:
            sync_results_tables(results_md, audit, write=False)
        _print_coverage(audit, checked, tables_checked=official)
        if args.print_tables:
            print(render_audit_markdown_tables(audit))
    except AuditFailureError as exc:
        print(f"AUDIT FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
