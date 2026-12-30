#!/usr/bin/env python3
"""Fail-closed offline audit, metric-matched bootstrap, public count export & table renderer.

Usage:
  # Full audit from local outputs/ (writes docs/audit_summary.json + docs/public_utterance_counts.json.gz)
  python scripts/verify_archived_results.py --bootstrap 5000

  # Public verification on any clean GitHub clone (NO outputs/ or models needed!)
  python scripts/verify_archived_results.py --verify-public
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from polyglot_asr.eval.error_analysis import (
    analyze_predictions,
    load_predictions,
    pair_predictions,
)
from polyglot_asr.metrics.mer import (
    compute_cer,
    compute_mer,
    compute_script_strata,
    compute_wer,
    paired_bootstrap_from_counts,
    paired_bootstrap_metric_test,
    split_tokens_by_script,
    tokenize_mixed,
    utterance_metric_counts,
)
from polyglot_asr.metrics.normalizer import TextNormalizer

CJK_SPACE_RE = re.compile(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]")
PAREN_ASCII_RE = re.compile(r"[（(][^()（）]*[A-Za-z][^()（）]*[)）]")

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

SUITES = ("ascend_test", "fleurs_zh_test", "fleurs_ja_test", "fleurs_en_test")
SUITE_PRIMARY_METRIC = {
    "ascend_test": "mer",
    "fleurs_zh_test": "cer",
    "fleurs_ja_test": "cer",
    "fleurs_en_test": "wer",
}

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

FLEURS_PAIRS = [
    ("exp1_attn", "exp2_all"),
    ("exp5b_reg", "exp5c_raw"),
    ("exp0_qwen", "exp5c_raw"),
]


class AuditFailureError(RuntimeError):
    """Raised when archived predictions fail integrity, alignment, or parity checks."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _validate_suite_alignment(
    data: dict[str, dict[str, list[dict[str, Any]]]],
    models: list[tuple[str, str]],
    strict_expected_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Fail closed on any count, index, duration, or reference alignment discrepancy."""
    alignment: dict[str, Any] = {}
    base_name = models[0][0]
    for suite in SUITES:
        base_rows = data[base_name][suite]
        n = len(base_rows)
        if strict_expected_counts and suite in strict_expected_counts and n != strict_expected_counts[suite]:
            raise AuditFailureError(
                f"{suite}: expected {strict_expected_counts[suite]} rows, got {n}"
            )
        base_durs = [round(float(r["duration"]), 4) for r in base_rows]
        base_refs = [r["reference"] for r in base_rows]
        base_indices = [r.get("index") for r in base_rows]
        if len(set(base_indices)) != n:
            raise AuditFailureError(f"{suite}: duplicate indices detected in {base_name}")

        same_ref_map: dict[str, bool] = {}
        for m, _ in models:
            rows = data[m][suite]
            if len(rows) != n:
                raise AuditFailureError(f"{suite}: row count mismatch ({m}={len(rows)} vs {base_name}={n})")
            if [r.get("index") for r in rows] != base_indices:
                raise AuditFailureError(f"{suite}: index ordering mismatch in {m}")
            if [round(float(r["duration"]), 4) for r in rows] != base_durs:
                raise AuditFailureError(f"{suite}: audio duration mismatch in {m}")
            same_ref = [r["reference"] for r in rows] == base_refs
            same_ref_map[m] = same_ref
            # On ASCEND, every model must share the exact same reference texts; verify via strict pairing
            if suite == "ascend_test":
                pair_predictions(base_rows, rows)
            elif m != "exp5c_raw" and not same_ref:
                raise AuditFailureError(f"{suite}: unexpected reference mismatch in {m}")

        alignment[suite] = {
            "num_samples": n,
            "all_counts_equal": True,
            "all_durations_identical": True,
            "same_raw_reference_as_exp0": same_ref_map,
        }
    return alignment


def run_full_audit(
    root: Path,
    num_bootstrap: int = 5000,
    seed: int = 42,
    expected_counts: dict[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    norm = TextNormalizer(convert_t2s=True, lowercase=True, strip_punctuation=True)
    if not norm.opencc_active:
        raise AuditFailureError("OpenCC is inactive; refusing to run audit without deterministic t2s normalization.")

    data: dict[str, dict[str, list[dict[str, Any]]]] = {}
    input_hashes: dict[str, str] = {}
    for name, rel_prefix in DEFAULT_MODELS:
        data[name] = {}
        for suite in SUITES:
            p = root / f"{rel_prefix}__{suite}.jsonl"
            if not p.is_file():
                raise AuditFailureError(f"Missing archived prediction file: {p}")
            data[name][suite] = load_predictions(p)
            input_hashes[f"{name}__{suite}"] = _sha256_file(p)

    alignment = _validate_suite_alignment(data, DEFAULT_MODELS, strict_expected_counts=expected_counts)

    # 2. Fixed-reference diff between FLEURS `transcription` (exp0..exp5b) and `raw_transcription` (exp5c)
    ref_old = {s: [r["reference"] for r in data["exp0_qwen"][s]] for s in SUITES[1:]}
    ref_raw = {s: [r["reference"] for r in data["exp5c_raw"][s]] for s in SUITES[1:]}
    reference_equivalence: dict[str, Any] = {}
    for suite in SUITES[1:]:
        n_norm_diff = sum(1 for a, b in zip(ref_old[suite], ref_raw[suite]) if norm(a) != norm(b))
        reference_equivalence[suite] = {
            "norm_diff_utterances": n_norm_diff,
            "total_utterances": len(ref_old[suite]),
            "cer_between_refs_pct": round(compute_cer(ref_old[suite], ref_raw[suite], norm) * 100.0, 2),
            "wer_between_refs_pct": round(compute_wer(ref_old[suite], ref_raw[suite], norm) * 100.0, 2),
        }

    # 3. Cross-rescoring matrix + CJK spacing & U+FFFD forensics
    fleurs_cross_rescore: dict[str, Any] = {}
    for name, _ in DEFAULT_MODELS:
        h_zh = [r["hypothesis"] for r in data[name]["fleurs_zh_test"]]
        h_ja = [r["hypothesis"] for r in data[name]["fleurs_ja_test"]]
        h_en = [r["hypothesis"] for r in data[name]["fleurs_en_test"]]
        fleurs_cross_rescore[name] = {
            "zh_cer_fixed_old_pct": round(compute_cer(ref_old["fleurs_zh_test"], h_zh, norm) * 100.0, 2),
            "zh_cer_fixed_raw_pct": round(compute_cer(ref_raw["fleurs_zh_test"], h_zh, norm) * 100.0, 2),
            "zh_mer_fixed_raw_pct": round(compute_mer(ref_raw["fleurs_zh_test"], h_zh, norm) * 100.0, 2),
            "ja_cer_fixed_old_pct": round(compute_cer(ref_old["fleurs_ja_test"], h_ja, norm) * 100.0, 2),
            "ja_cer_fixed_raw_pct": round(compute_cer(ref_raw["fleurs_ja_test"], h_ja, norm) * 100.0, 2),
            "en_wer_fixed_old_pct": round(compute_wer(ref_old["fleurs_en_test"], h_en, norm) * 100.0, 2),
            "en_wer_fixed_raw_pct": round(compute_wer(ref_raw["fleurs_en_test"], h_en, norm) * 100.0, 2),
            "zh_cjk_spaced_pct": round(
                sum(1 for h in h_zh if CJK_SPACE_RE.search(h)) / len(h_zh) * 100.0, 1
            ),
            "zh_utf8_replacement_count": sum(1 for h in h_zh if "\ufffd" in h),
        }

    # FLEURS-ZH parenthetical ASCII glosses (exact count + CER sensitivity on exp5c)
    zh_raw_refs = ref_raw["fleurs_zh_test"]
    zh_gloss_utts = sum(1 for r in zh_raw_refs if PAREN_ASCII_RE.search(r))
    zh_gloss_spans = sum(len(PAREN_ASCII_RE.findall(r)) for r in zh_raw_refs)
    zh_refs_no_gloss = [PAREN_ASCII_RE.sub("", r) for r in zh_raw_refs]
    exp5c_zh_hyps = [r["hypothesis"] for r in data["exp5c_raw"]["fleurs_zh_test"]]
    fleurs_zh_gloss_sensitivity = {
        "utterances_with_ascii_paren_gloss": zh_gloss_utts,
        "total_ascii_paren_spans": zh_gloss_spans,
        "exp5c_zh_cer_with_gloss_pct": round(compute_cer(zh_raw_refs, exp5c_zh_hyps, norm) * 100.0, 2),
        "exp5c_zh_cer_without_gloss_pct": round(compute_cer(zh_refs_no_gloss, exp5c_zh_hyps, norm) * 100.0, 2),
    }

    # 4. ASCEND stratified breakdown + switch-count buckets
    asc_refs = [r["reference"] for r in data["exp0_whisper"]["ascend_test"]]
    asc_strata_labels: list[str] = []
    cs_idx: list[int] = []
    for i, r in enumerate(asc_refs):
        cjk, lat = split_tokens_by_script(tokenize_mixed(r, norm))
        if cjk and lat:
            asc_strata_labels.append("code_switched")
            cs_idx.append(i)
        elif cjk:
            asc_strata_labels.append("cjk_only")
        elif lat:
            asc_strata_labels.append("latin_only")
        else:
            asc_strata_labels.append("empty")

    ascend_strata: dict[str, Any] = {}
    for name, _ in DEFAULT_MODELS:
        rows = data[name]["ascend_test"]
        hyps = [r["hypothesis"] for r in rows]
        ea = analyze_predictions(rows, top_k=5, normalizer=norm)["models"]["A"]
        ascend_strata[name] = {
            "num_samples": len(rows),
            "all_mer_pct": round(compute_mer(asc_refs, hyps, norm) * 100.0, 2),
            "strata": compute_script_strata(asc_refs, hyps, norm),
            "switch_buckets": {
                k: {"samples": v["samples"], "errors": v["errors"], "tokens": v["tokens"], "mer_pct": round(v["mer"] * 100.0, 2)}
                for k, v in ea["buckets"].items()
            },
            "boundary_errors": ea["categories"]["boundary"]["count"],
            "dropped_output": ea["categories"]["dropped_output"]["count"],
        }

    # 5. High-precision METRIC-MATCHED Paired Bootstrap (B=5,000)
    bootstrap_ascend: dict[str, Any] = {}
    for a, b in ASCEND_PAIRS:
        ha = [r["hypothesis"] for r in data[a]["ascend_test"]]
        hb = [r["hypothesis"] for r in data[b]["ascend_test"]]
        r_all = paired_bootstrap_metric_test(
            asc_refs, ha, hb, metric="mer", num_bootstrap=num_bootstrap, seed=seed, normalizer=norm
        )
        r_cs = paired_bootstrap_metric_test(
            [asc_refs[i] for i in cs_idx],
            [ha[i] for i in cs_idx],
            [hb[i] for i in cs_idx],
            metric="mer",
            num_bootstrap=num_bootstrap,
            seed=seed,
            normalizer=norm,
        )
        bootstrap_ascend[f"{a}__vs__{b}"] = {
            "all": r_all.to_dict(),
            "true_code_switched": r_cs.to_dict(),
        }

    bootstrap_fleurs: dict[str, Any] = {}
    for suite in SUITES[1:]:
        primary_metric = SUITE_PRIMARY_METRIC[suite]
        bootstrap_fleurs[suite] = {}
        for a, b in FLEURS_PAIRS:
            ha = [r["hypothesis"] for r in data[a][suite]]
            hb = [r["hypothesis"] for r in data[b][suite]]
            r_old = paired_bootstrap_metric_test(
                ref_old[suite], ha, hb, metric=primary_metric, num_bootstrap=num_bootstrap, seed=seed, normalizer=norm
            )
            r_raw = paired_bootstrap_metric_test(
                ref_raw[suite], ha, hb, metric=primary_metric, num_bootstrap=num_bootstrap, seed=seed, normalizer=norm
            )
            bootstrap_fleurs[suite][f"{a}__vs__{b}"] = {
                "metric": primary_metric,
                "fixed_old_ref": r_old.to_dict(),
                "fixed_raw_ref": r_raw.to_dict(),
            }

    # 6. Outlier sensitivity analyses (exp1 idx=949; exp5b JA idx=115)
    outlier_sensitivity: dict[str, Any] = {}
    if len(asc_refs) > 949:
        r1 = [r["hypothesis"] for r in data["exp1_attn"]["ascend_test"]]
        r2 = [r["hypothesis"] for r in data["exp2_all"]["ascend_test"]]
        no949 = [i for i in range(len(asc_refs)) if i != 949]
        res_no949 = paired_bootstrap_metric_test(
            [asc_refs[i] for i in no949],
            [r1[i] for i in no949],
            [r2[i] for i in no949],
            metric="mer",
            num_bootstrap=num_bootstrap,
            seed=seed,
            normalizer=norm,
        )
        outlier_sensitivity["exp1_vs_exp2_ascend_excl_idx949"] = {
            "outlier_index": 949,
            "exp1_char_count": len(r1[949]),
            "exp1_gong_count": r1[949].count("公"),
            "bootstrap_excl_outlier": res_no949.to_dict(),
        }
    ja_refs = ref_raw["fleurs_ja_test"]
    if len(ja_refs) > 115:
        h5b_ja = [r["hypothesis"] for r in data["exp5b_reg"]["fleurs_ja_test"]]
        h5c_ja = [r["hypothesis"] for r in data["exp5c_raw"]["fleurs_ja_test"]]
        no115 = [i for i in range(len(ja_refs)) if i != 115]
        res_ja_no115 = paired_bootstrap_metric_test(
            [ja_refs[i] for i in no115],
            [h5b_ja[i] for i in no115],
            [h5c_ja[i] for i in no115],
            metric="cer",
            num_bootstrap=num_bootstrap,
            seed=seed,
            normalizer=norm,
        )
        outlier_sensitivity["exp5b_vs_exp5c_fleurs_ja_excl_idx115"] = {
            "outlier_index": 115,
            "exp5b_cer_errors_idx115": utterance_metric_counts(ja_refs[115], h5b_ja[115], "cer", norm)[0],
            "exp5c_cer_errors_idx115": utterance_metric_counts(ja_refs[115], h5c_ja[115], "cer", norm)[0],
            "bootstrap_excl_outlier": res_ja_no115.to_dict(),
        }

    # 7. Publicly committable anonymous per-utterance error counts (zero copyrighted text/audio)
    public_counts: dict[str, Any] = {
        "schema_version": 1,
        "num_bootstrap": num_bootstrap,
        "seed": seed,
        "opencc_active": norm.opencc_active,
        "input_sha256": input_hashes,
        "ascend_strata_labels": asc_strata_labels,
        "suites": {},
    }
    for suite in SUITES:
        pm = SUITE_PRIMARY_METRIC[suite]
        suite_counts: dict[str, Any] = {"primary_metric": pm, "models": {}}
        for name, _ in DEFAULT_MODELS:
            hyps = [r["hypothesis"] for r in data[name][suite]]
            if suite == "ascend_test":
                suite_counts["models"][name] = {
                    "mer": [list(utterance_metric_counts(r, h, "mer", norm)) for r, h in zip(asc_refs, hyps)],
                }
            else:
                suite_counts["models"][name] = {
                    "fixed_old": [list(utterance_metric_counts(r, h, pm, norm)) for r, h in zip(ref_old[suite], hyps)],
                    "fixed_raw": [list(utterance_metric_counts(r, h, pm, norm)) for r, h in zip(ref_raw[suite], hyps)],
                }
        public_counts["suites"][suite] = suite_counts

    audit = {
        "schema_version": 2,
        "num_bootstrap": num_bootstrap,
        "seed": seed,
        "opencc_active": norm.opencc_active,
        "input_sha256": input_hashes,
        "alignment": alignment,
        "reference_equivalence": reference_equivalence,
        "fleurs_cross_rescore": fleurs_cross_rescore,
        "fleurs_zh_gloss_sensitivity": fleurs_zh_gloss_sensitivity,
        "ascend_strata": ascend_strata,
        "bootstrap_ascend": bootstrap_ascend,
        "bootstrap_fleurs": bootstrap_fleurs,
        "outlier_sensitivity": outlier_sensitivity,
    }
    return audit, public_counts


def verify_public_counts(audit_path: Path, counts_path: Path) -> None:
    """Independently re-compute headline metrics & metric-matched bootstraps from public anonymous counts."""
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    with gzip.open(counts_path, "rt", encoding="utf-8") as fh:
        pub = json.load(fh)

    num_b = int(pub["num_bootstrap"])
    seed = int(pub["seed"])
    strata = pub["ascend_strata_labels"]
    cs_idx = [i for i, s in enumerate(strata) if s == "code_switched"]

    # 1. Verify ASCEND headline MER & all paired bootstraps
    asc_models = pub["suites"]["ascend_test"]["models"]
    for name, m_counts in asc_models.items():
        pairs = [(e, n) for e, n in m_counts["mer"]]
        mer_pct = round(sum(e for e, _ in pairs) / sum(n for _, n in pairs) * 100.0, 2)
        expected = audit["ascend_strata"][name]["all_mer_pct"]
        if mer_pct != expected:
            raise AuditFailureError(f"Public count mismatch for {name} ASCEND MER: {mer_pct} != {expected}")
        cs_pairs = [pairs[i] for i in cs_idx]
        cs_mer_pct = round(sum(e for e, _ in cs_pairs) / sum(n for _, n in cs_pairs) * 100.0, 2)
        exp_cs = audit["ascend_strata"][name]["strata"]["code_switched"]["mer_pct"]
        if cs_mer_pct != exp_cs:
            raise AuditFailureError(f"Public count mismatch for {name} CS-373 MER: {cs_mer_pct} != {exp_cs}")

    for a, b in ASCEND_PAIRS:
        key = f"{a}__vs__{b}"
        ca = [(e, n) for e, n in asc_models[a]["mer"]]
        cb = [(e, n) for e, n in asc_models[b]["mer"]]
        r_all = paired_bootstrap_from_counts(ca, cb, num_bootstrap=num_b, seed=seed, metric="mer").to_dict()
        r_cs = paired_bootstrap_from_counts(
            [ca[i] for i in cs_idx], [cb[i] for i in cs_idx], num_bootstrap=num_b, seed=seed, metric="mer"
        ).to_dict()
        if r_all != audit["bootstrap_ascend"][key]["all"] or r_cs != audit["bootstrap_ascend"][key]["true_code_switched"]:
            raise AuditFailureError(f"Public bootstrap mismatch on ASCEND {key}")

    # 2. Verify FLEURS fixed-reference metrics & metric-matched bootstraps (CER for ZH/JA, WER for EN)
    for suite in SUITES[1:]:
        pm = SUITE_PRIMARY_METRIC[suite]
        s_models = pub["suites"][suite]["models"]
        for a, b in FLEURS_PAIRS:
            key = f"{a}__vs__{b}"
            for ref_kind, audit_key in (("fixed_old", "fixed_old_ref"), ("fixed_raw", "fixed_raw_ref")):
                ca = [(e, n) for e, n in s_models[a][ref_kind]]
                cb = [(e, n) for e, n in s_models[b][ref_kind]]
                res = paired_bootstrap_from_counts(ca, cb, num_bootstrap=num_b, seed=seed, metric=pm).to_dict()
                if res != audit["bootstrap_fleurs"][suite][key][audit_key]:
                    raise AuditFailureError(f"Public bootstrap mismatch on {suite} {key} ({audit_key})")


def render_audit_markdown_tables(audit: dict[str, Any]) -> str:
    """Render exact Markdown tables directly from audit_summary.json so zero manual copy errors occur."""
    fc = audit["fleurs_cross_rescore"]
    st = audit["ascend_strata"]
    ba = audit["bootstrap_ascend"]

    def _fmt_p(res: dict[str, Any]) -> str:
        c = res["zero_crossing_draws"]
        b = res["valid_bootstrap_draws"]
        if c == 0:
            return f"0/{b:,} (MC95<{res['mc_upper95_p']:.4f})"
        return f"p={res['p_value']:.4f}"

    lines = [
        "### Auto-Generated Table A — Fixed-Reference FLEURS Forensics",
        "",
        "| Model | `FLEURS-ZH` Spaced | `U+FFFD` | `ZH` CER (`raw` / `old`) ↓ | `ZH` MER (`raw`) ↓ | `JA` CER (`raw` / `old`) ↓ | `EN` WER (`raw` / `old`) ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, _ in DEFAULT_MODELS:
        r = fc[name]
        lines.append(
            f"| `{name}` | {r['zh_cjk_spaced_pct']:.1f}% | {r['zh_utf8_replacement_count']} | "
            f"{r['zh_cer_fixed_raw_pct']:.2f}% / {r['zh_cer_fixed_old_pct']:.2f}% | "
            f"{r['zh_mer_fixed_raw_pct']:.2f}% | "
            f"{r['ja_cer_fixed_raw_pct']:.2f}% / {r['ja_cer_fixed_old_pct']:.2f}% | "
            f"{r['en_wer_fixed_raw_pct']:.2f}% / {r['en_wer_fixed_old_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "### Auto-Generated Table B — Script-Stratified ASCEND Breakdown",
        "",
        "| Model | All (`1,197`) MER ↓ | CJK-Only (`591`) ↓ | True CS (`373`) MER ↓ | CS CJK ↓ | CS Emb. EN ↓ | EN-Only (`233`) WER ↓ | Switch `3+` (`97`) ↓ | Boundary Err ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for name, _ in DEFAULT_MODELS:
        r = st[name]
        s = r["strata"]
        sw3 = r["switch_buckets"]["3+"]["mer_pct"]
        lines.append(
            f"| `{name}` | {r['all_mer_pct']:.2f}% | {s['cjk_only']['mer_pct']:.2f}% | "
            f"{s['code_switched']['mer_pct']:.2f}% | {s['code_switched']['cjk_cer_pct']:.2f}% | "
            f"{s['code_switched']['latin_wer_pct']:.2f}% | {s['latin_only']['latin_wer_pct']:.2f}% | "
            f"{sw3:.2f}% | {r['boundary_errors']} |"
        )

    lines.extend([
        "",
        "### Auto-Generated Table C — Key Paired Bootstraps (`B = 5,000`, `seed = 42`)",
        "",
        "| Comparison | Suite / Metric | A → B | Diff (pp) | 95% CI (pp) | Crossings / p |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for pair_key, label in (
        ("exp0_whisper__vs__exp1_attn", "Whisper base → exp1"),
        ("exp0_whisper__vs__exp2_all", "Whisper base → exp2"),
        ("exp1_attn__vs__exp2_all", "exp1 → exp2"),
        ("exp2_all__vs__exp3_dora", "exp2 → exp3 (DoRA)"),
        ("exp0_qwen__vs__exp2_all", "Qwen base → exp2"),
        ("exp0_qwen__vs__exp5c_raw", "Qwen base → exp5c"),
        ("exp5b_reg__vs__exp5c_raw", "exp5b → exp5c"),
        ("exp2_all__vs__exp5c_raw", "exp2 → exp5c"),
    ):
        for scope, slabel in (("all", "ASCEND All MER"), ("true_code_switched", "ASCEND CS-373 MER")):
            d = ba[pair_key][scope]
            lines.append(
                f"| {label} | {slabel} | {d['metric_a_pct']:.2f}% → {d['metric_b_pct']:.2f}% | "
                f"{d['diff_b_minus_a_pct']:+.2f} | [{d['ci95_diff_pct'][0]:+.2f}, {d['ci95_diff_pct'][1]:+.2f}] | {_fmt_p(d)} |"
            )

    bf = audit["bootstrap_fleurs"]
    for suite, slabel in (
        ("fleurs_zh_test", "FLEURS-ZH CER"),
        ("fleurs_ja_test", "FLEURS-JA CER"),
        ("fleurs_en_test", "FLEURS-EN WER"),
    ):
        for pair_key, plabel in (
            ("exp1_attn__vs__exp2_all", "exp1 → exp2"),
            ("exp5b_reg__vs__exp5c_raw", "exp5b → exp5c"),
            ("exp0_qwen__vs__exp5c_raw", "Qwen base → exp5c"),
        ):
            for rk, rtag in (("fixed_old_ref", "old ref"), ("fixed_raw_ref", "raw ref")):
                d = bf[suite][pair_key][rk]
                lines.append(
                    f"| {plabel} | {slabel} ({rtag}) | {d['metric_a_pct']:.2f}% → {d['metric_b_pct']:.2f}% | "
                    f"{d['diff_b_minus_a_pct']:+.2f} | [{d['ci95_diff_pct'][0]:+.2f}, {d['ci95_diff_pct'][1]:+.2f}] | {_fmt_p(d)} |"
                )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fail-closed verification and public audit for archived ASR predictions.")
    parser.add_argument("--root", default=".", help="Repository root.")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", default="docs/audit_summary.json")
    parser.add_argument("--public-counts", default="docs/public_utterance_counts.json.gz")
    parser.add_argument("--verify-public", action="store_true", help="Verify docs/audit_summary.json offline from public counts only.")
    parser.add_argument("--print-tables", action="store_true", help="Print auto-generated Markdown tables.")
    parser.add_argument("--allow-nondefault-overwrite", action="store_true", help="Allow overwriting docs/audit_summary.json with non-default B/seed.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    audit_out = root / args.output
    counts_out = root / args.public_counts

    try:
        if args.verify_public:
            verify_public_counts(audit_out, counts_out)
            print(f"OK: verified {audit_out.name} offline against {counts_out.name} (all metrics & metric-matched bootstraps match).")
            if args.print_tables:
                print(render_audit_markdown_tables(json.loads(audit_out.read_text(encoding="utf-8"))))
            return

        if (
            args.output == "docs/audit_summary.json"
            and (args.bootstrap != 5000 or args.seed != 42)
            and not args.allow_nondefault_overwrite
        ):
            raise AuditFailureError(
                "Refusing to overwrite official docs/audit_summary.json with non-default --bootstrap/--seed "
                "unless --allow-nondefault-overwrite is specified."
            )

        audit, pub_counts = run_full_audit(
            root,
            num_bootstrap=args.bootstrap,
            seed=args.seed,
            expected_counts={
                "ascend_test": 1197,
                "fleurs_zh_test": 350,
                "fleurs_ja_test": 350,
                "fleurs_en_test": 350,
            },
        )
        audit_out.parent.mkdir(parents=True, exist_ok=True)
        audit_out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        counts_out.parent.mkdir(parents=True, exist_ok=True)
        raw_json = json.dumps(pub_counts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        counts_out.write_bytes(gzip.compress(raw_json, mtime=0))
        verify_public_counts(audit_out, counts_out)
        print(f"Wrote & verified {audit_out} + {counts_out} (B={args.bootstrap}, metric-matched).")
        if args.print_tables:
            print(render_audit_markdown_tables(audit))
    except AuditFailureError as exc:
        print(f"AUDIT FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
