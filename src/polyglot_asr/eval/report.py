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
    """Strict score, followed by the format-neutral score in parentheses when it was recorded."""
    if not suite_data or suite_data.get(key) is None:
        return "—"
    text = f"{suite_data[key]:.2f}%"
    format_neutral = (suite_data.get("format_neutral") or {}).get(key)
    return text if format_neutral is None else f"{text} ({format_neutral:.2f}%)"


def _fmt_pooled(suites: dict[str, Any], key: str, weight_key: str, spec: str, unit: str = "") -> str:
    """Average a rate over suites, weighted by its denominator; a plain mean is marked with †."""
    rows = [s for s in suites.values() if isinstance(s, dict) and s.get(key) is not None]
    if not rows:
        return "—"
    weights = [row.get(weight_key) for row in rows]
    marker = ""
    if not all(weights):
        weights, marker = [1] * len(rows), "†"
    value = sum(row[key] * weight for row, weight in zip(rows, weights)) / sum(weights)
    return f"{value:{spec}}{unit}{marker}"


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
    models = [item for summary in summaries for item in summary.get("results", {}).items()]
    columns = [
        ("ASCEND MER ↓", lambda s: _fmt_pct(s.get("ascend_test"), "mer_pct")),
        ("ASCEND CJK/EN ↓", lambda s: _fmt_script_pair(s.get("ascend_test"))),
        ("FLEURS-ZH CER ↓", lambda s: _fmt_pct(s.get("fleurs_zh_test"), "cer_pct")),
        ("FLEURS-JA CER ↓", lambda s: _fmt_pct(s.get("fleurs_ja_test"), "cer_pct")),
        ("FLEURS-EN WER ↓", lambda s: _fmt_pct(s.get("fleurs_en_test"), "wer_pct")),
        ("Halluc. ↓", lambda s: _fmt_pooled(s, "hallucination_pct", "num_samples", ".2f", "%")),
        ("RTF ↓", lambda s: _fmt_pooled(s, "rtf", "audio_duration_sec", ".4f")),
    ]
    if any("switchlingua_jpn_test" in suites for _, suites in models):
        columns.insert(2, ("SwitchLingua-JP MER ↓", lambda s: _fmt_pct(s.get("switchlingua_jpn_test"), "mer_pct")))

    lines = [
        "# Polyglot ASR Evaluation Results",
        "",
        "| Model / Experiment | " + " | ".join(title for title, _ in columns) + " |",
        "| :--- |" + " :---: |" * len(columns),
    ]
    for model_name, suites in models:
        lines.append(f"| `{model_name}` | " + " | ".join(render(suites) for _, render in columns) + " |")

    lines += [
        "",
        "Scores in parentheses use the format-neutral normalizer. Hallucination rate and RTF are pooled over suites.",
    ]
    if any("†" in line for line in lines):
        lines.append("† Plain mean over suites: this summary did not record the totals needed for pooling.")
    lines += [
        f"Skipped suite `{name}`: {reason}."
        for summary in summaries
        for name, reason in summary.get("skipped_suites", {}).items()
    ]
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
