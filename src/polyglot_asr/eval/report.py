"""Generate publication-ready Markdown benchmark tables from evaluation JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_eval_summary(summary: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    """Save JSON summary and companion Markdown table into output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_summary.json"
    md_path = out_dir / "eval_summary.md"

    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(build_comparison_markdown([summary]), encoding="utf-8")
    return json_path, md_path


def _fmt_pct(suite_data: dict[str, Any] | None, key: str) -> str:
    if not suite_data:
        return "—"
    val = suite_data.get(key)
    if val is None:
        return "—"
    return f"{val:.2f}%"


def _fmt_rtf(suites: dict[str, Any]) -> str:
    rtfs = [s["rtf"] for s in suites.values() if isinstance(s, dict) and s.get("rtf") is not None]
    if not rtfs:
        return "—"
    return f"{sum(rtfs) / len(rtfs):.4f}"


def _fmt_halluc(suites: dict[str, Any]) -> str:
    vals = [
        s["hallucination_pct"]
        for s in suites.values()
        if isinstance(s, dict) and s.get("hallucination_pct") is not None
    ]
    if not vals:
        return "—"
    return f"{sum(vals) / len(vals):.2f}%"


def _fmt_script_pair(suite_data: dict[str, Any] | None) -> str:
    if not suite_data:
        return "—"
    cjk = suite_data.get("cjk_cer_pct")
    lat = suite_data.get("latin_wer_pct")
    if cjk is None and lat is None:
        return "—"
    cjk_s = f"{cjk:.2f}%" if cjk is not None else "—"
    lat_s = f"{lat:.2f}%" if lat is not None else "—"
    return f"{cjk_s} / {lat_s}"


def build_comparison_markdown(summaries: list[dict[str, Any]]) -> str:
    """Render a unified comparison table across one or more evaluation summary dicts."""
    lines = [
        "# Polyglot ASR Evaluation Results",
        "",
        "| Model / Experiment | ASCEND MER ↓ | ASCEND CJK/EN ↓ | SwitchLingua-JP MER ↓ | FLEURS-ZH CER ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER ↓ | Avg Halluc. ↓ | Avg RTF ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for summary in summaries:
        for model_name, suites in summary.get("results", {}).items():
            row = [
                f"`{model_name}`",
                _fmt_pct(suites.get("ascend_test"), "mer_pct"),
                _fmt_script_pair(suites.get("ascend_test")),
                _fmt_pct(suites.get("switchlingua_jpn_test"), "mer_pct"),
                _fmt_pct(suites.get("fleurs_zh_test"), "cer_pct"),
                _fmt_pct(suites.get("fleurs_ja_test"), "cer_pct"),
                _fmt_pct(suites.get("fleurs_en_test"), "wer_pct"),
                _fmt_halluc(suites),
                _fmt_rtf(suites),
            ]
            lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    return "\n".join(lines)


def merge_eval_summaries(json_paths: list[str | Path], output_md: str | Path) -> Path:
    """Aggregate multiple eval_summary.json files into a standalone Markdown summary table."""
    summaries = [json.loads(Path(p).read_text(encoding="utf-8")) for p in json_paths]
    md = build_comparison_markdown(summaries)
    out = Path(output_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    return out
