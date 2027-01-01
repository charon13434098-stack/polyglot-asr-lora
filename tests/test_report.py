import json
from pathlib import Path

import pytest

from polyglot_asr.cli import build_parser
from polyglot_asr.cli import main as cli_main
from polyglot_asr.eval.report import (
    build_comparison_markdown,
    merge_eval_summaries,
    save_eval_summary,
)
from polyglot_asr.metrics.mer import DEFAULT_NUM_BOOTSTRAP


def test_report_generation_and_merge(tmp_path: Path):
    summary = {
        "experiment_name": "exp0",
        "results": {
            "whisper-large-v3-turbo-zero-shot": {
                "ascend_test": {
                    "mer_pct": 18.42,
                    "cjk_cer_pct": 14.10,
                    "latin_wer_pct": 29.50,
                    "hallucination_pct": 1.2,
                    "rtf": 0.082,
                },
                "fleurs_zh_test": {"cer_pct": 4.15, "hallucination_pct": 0.4, "rtf": 0.075},
                "fleurs_ja_test": {"cer_pct": 5.30, "hallucination_pct": 0.5, "rtf": 0.079},
                "fleurs_en_test": {"wer_pct": 4.80, "hallucination_pct": 0.2, "rtf": 0.071},
            }
        },
    }
    json_path, md_path = save_eval_summary(summary, tmp_path / "exp0")
    assert json_path.exists() and md_path.exists()

    md_text = build_comparison_markdown([summary])
    assert "18.42%" in md_text
    assert "14.10% / 29.50%" in md_text
    assert "4.15%" in md_text
    assert "whisper-large-v3-turbo-zero-shot" in md_text

    merged_md = merge_eval_summaries([json_path], tmp_path / "merged.md")
    assert "18.42%" in merged_md.read_text(encoding="utf-8")


def test_report_pools_rates_by_their_own_denominator():
    short = {"mer_pct": 10.0, "hallucination_pct": 1.0, "rtf": 0.1, "num_samples": 100, "audio_duration_sec": 100.0}
    long = {"cer_pct": 5.0, "hallucination_pct": 4.0, "rtf": 0.02, "num_samples": 50, "audio_duration_sec": 300.0}
    summary = {
        "results": {"model": {"ascend_test": short, "fleurs_zh_test": long}},
        "skipped_suites": {"switchlingua_jpn_test": "optional dataset not available"},
    }
    text = build_comparison_markdown([summary])
    assert text.splitlines()[4] == "| `model` | 10.00% | — | 5.00% | — | — | 2.00% | 0.0400 |"
    assert "Skipped suite `switchlingua_jpn_test`: optional dataset not available." in text
    assert "†" not in text
    assert "SwitchLingua-JP" not in text

    del long["audio_duration_sec"]
    summary["results"]["model"]["switchlingua_jpn_test"] = {"mer_pct": 30.0}
    text = build_comparison_markdown([summary])
    assert "| 2.00% | 0.0600† |" in text
    assert "† Plain mean over suites" in text
    assert "SwitchLingua-JP MER ↓" in text


def test_report_shows_the_format_neutral_score_next_to_the_strict_one():
    suite = {"cer_pct": 7.42, "format_neutral": {"cer_pct": 3.03}}
    text = build_comparison_markdown([{"results": {"model": {"fleurs_zh_test": suite}}}])
    assert "| 7.42% (3.03%) |" in text


def test_cli_score_command(tmp_path: Path, capsys):
    ref_file = tmp_path / "ref.txt"
    hyp_file = tmp_path / "hyp.txt"
    ref_file.write_text("我喜欢 Python\n今天 remote work 很好\n", encoding="utf-8")
    hyp_file.write_text("我喜欢 Python\n今天 remote work 很好\n", encoding="utf-8")

    cli_main(["score", "--ref", str(ref_file), "--hyp", str(hyp_file), "--no-t2s"])
    captured = json.loads(capsys.readouterr().out)
    assert captured["mer"] == 0.0
    assert captured["num_samples"] == 2


def test_cli_compare_jsonl_command(tmp_path: Path, capsys):
    pred_a = tmp_path / "a.jsonl"
    pred_b = tmp_path / "b.jsonl"
    rows_a = [
        json.dumps({"index": i, "reference": "我喜欢 Python", "hypothesis": "我喜欢 派森"})
        for i in range(20)
    ]
    rows_b = [
        json.dumps({"index": i, "reference": "我喜欢 Python", "hypothesis": "我喜欢 Python"})
        for i in range(20)
    ]
    pred_a.write_text("\n".join(rows_a) + "\n", encoding="utf-8")
    pred_b.write_text("\n".join(rows_b) + "\n", encoding="utf-8")

    cli_main(["compare", "--pred-a", str(pred_a), "--pred-b", str(pred_b), "--bootstrap", "300", "--no-t2s"])
    out = json.loads(capsys.readouterr().out)
    assert out["significant_p05"] is True
    assert out["mer_b_pct"] == 0.0


def test_cli_compare_metric_and_format_neutral_view(tmp_path: Path, capsys):
    pred_a, pred_b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    row = {"reference": "他生于2011年", "duration": 1.0}
    for path, hypothesis in ((pred_a, "他生于二零一一年"), (pred_b, "她生于2011年")):
        lines = [json.dumps({**row, "index": i, "hypothesis": hypothesis}) for i in range(4)]
        path.write_text("\n".join(lines), encoding="utf-8")

    def compare(*argv: str) -> dict:
        cli_main(["compare", "--pred-a", str(pred_a), "--pred-b", str(pred_b), "--bootstrap", "50", *argv])
        return json.loads(capsys.readouterr().out)

    strict = compare("--metric", "cer")
    assert (strict["metric"], strict["metric_a_pct"], strict["metric_b_pct"]) == ("cer", 50.0, 12.5)
    neutral = compare("--metric", "cer", "--format-neutral")
    assert (neutral["metric_a_pct"], neutral["metric_b_pct"]) == (0.0, 12.5)
    assert compare()["metric"] == "mer"
    assert build_parser().parse_args(["compare"]).bootstrap == DEFAULT_NUM_BOOTSTRAP
    with pytest.raises(SystemExit):
        compare("--format-neutral", "--keep-case")
