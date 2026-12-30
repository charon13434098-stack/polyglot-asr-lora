#!/usr/bin/env python3
"""Independently re-score all archived prediction JSONLs, cross-rescore fixed FLEURS refs, and run B=5000 bootstraps."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from polyglot_asr.eval.error_analysis import analyze_predictions, load_predictions
from polyglot_asr.metrics.mer import (
    compute_cer,
    compute_mer,
    compute_script_strata,
    compute_wer,
    paired_bootstrap_mer_test,
    split_tokens_by_script,
    tokenize_mixed,
)
from polyglot_asr.metrics.normalizer import TextNormalizer

CJK_SPACE_RE = re.compile(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]")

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


def run_full_audit(root: Path, num_bootstrap: int = 5000, seed: int = 42) -> dict[str, Any]:
    norm = TextNormalizer(convert_t2s=True, lowercase=True, strip_punctuation=True)
    data: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for name, rel_prefix in DEFAULT_MODELS:
        data[name] = {
            suite: load_predictions(root / f"{rel_prefix}__{suite}.jsonl")
            for suite in SUITES
        }

    # 1. Sample count & duration alignment verification
    alignment: dict[str, Any] = {}
    for suite in SUITES:
        counts = {m: len(data[m][suite]) for m, _ in DEFAULT_MODELS}
        dur0 = [round(r["duration"], 4) for r in data["exp0_whisper"][suite]]
        ref0 = [r["reference"] for r in data["exp0_whisper"][suite]]
        alignment[suite] = {
            "num_samples": next(iter(counts.values())),
            "all_counts_equal": len(set(counts.values())) == 1,
            "all_durations_identical": all(
                [round(r["duration"], 4) for r in data[m][suite]] == dur0 for m, _ in DEFAULT_MODELS
            ),
            "same_raw_reference_as_exp0": {
                m: ([r["reference"] for r in data[m][suite]] == ref0) for m, _ in DEFAULT_MODELS
            },
        }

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

    # 3. Cross-rescoring matrix (all 8 models scored against BOTH fixed refs) + CJK spacing & U+FFFD forensics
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

    # 4. ASCEND stratified breakdown (n=1,197) + switch-count buckets
    asc_refs = [r["reference"] for r in data["exp0_whisper"]["ascend_test"]]
    cs_idx = [
        i for i, r in enumerate(asc_refs) if all(split_tokens_by_script(tokenize_mixed(r, norm)))
    ]
    ascend_strata: dict[str, Any] = {}
    for name, _ in DEFAULT_MODELS:
        rows = data[name]["ascend_test"]
        hyps = [r["hypothesis"] for r in rows]
        ea = analyze_predictions(rows, top_k=5, normalizer=norm)["models"]["A"]
        ascend_strata[name] = {
            "all_mer_pct": round(compute_mer(asc_refs, hyps, norm) * 100.0, 2),
            "strata": compute_script_strata(asc_refs, hyps, norm),
            "switch_buckets": {
                k: {"samples": v["samples"], "mer_pct": round(v["mer"] * 100.0, 2)}
                for k, v in ea["buckets"].items()
            },
            "boundary_errors": ea["categories"]["boundary"]["count"],
            "dropped_output": ea["categories"]["dropped_output"]["count"],
        }

    # 5. High-precision Paired Bootstrap (B=5,000)
    asc_pairs = [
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
    bootstrap_ascend: dict[str, Any] = {}
    for a, b in asc_pairs:
        ha = [r["hypothesis"] for r in data[a]["ascend_test"]]
        hb = [r["hypothesis"] for r in data[b]["ascend_test"]]
        r_all = paired_bootstrap_mer_test(asc_refs, ha, hb, num_bootstrap=num_bootstrap, seed=seed, normalizer=norm)
        r_cs = paired_bootstrap_mer_test(
            [asc_refs[i] for i in cs_idx],
            [ha[i] for i in cs_idx],
            [hb[i] for i in cs_idx],
            num_bootstrap=num_bootstrap,
            seed=seed,
            normalizer=norm,
        )
        bootstrap_ascend[f"{a}__vs__{b}"] = {
            "all_1197": r_all.to_dict(),
            "true_cs_373": r_cs.to_dict(),
        }

    bootstrap_fleurs: dict[str, Any] = {}
    for suite in SUITES[1:]:
        bootstrap_fleurs[suite] = {}
        for a, b in (("exp1_attn", "exp2_all"), ("exp5b_reg", "exp5c_raw"), ("exp0_qwen", "exp5c_raw")):
            ha = [r["hypothesis"] for r in data[a][suite]]
            hb = [r["hypothesis"] for r in data[b][suite]]
            r_old = paired_bootstrap_mer_test(ref_old[suite], ha, hb, num_bootstrap=num_bootstrap, seed=seed, normalizer=norm)
            r_raw = paired_bootstrap_mer_test(ref_raw[suite], ha, hb, num_bootstrap=num_bootstrap, seed=seed, normalizer=norm)
            bootstrap_fleurs[suite][f"{a}__vs__{b}"] = {
                "fixed_old_ref": r_old.to_dict(),
                "fixed_raw_ref": r_raw.to_dict(),
            }

    return {
        "num_bootstrap": num_bootstrap,
        "seed": seed,
        "opencc_active": norm.opencc_active,
        "alignment": alignment,
        "reference_equivalence": reference_equivalence,
        "fleurs_cross_rescore": fleurs_cross_rescore,
        "ascend_strata": ascend_strata,
        "bootstrap_ascend": bootstrap_ascend,
        "bootstrap_fleurs": bootstrap_fleurs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and cross-rescore all archived ASR predictions.")
    parser.add_argument("--root", default=".", help="Repository root containing outputs/.")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", default="docs/audit_summary.json")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    audit = run_full_audit(root, num_bootstrap=args.bootstrap, seed=args.seed)
    out = root / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote full audit summary (B={args.bootstrap}) to {out}")


if __name__ == "__main__":
    main()
