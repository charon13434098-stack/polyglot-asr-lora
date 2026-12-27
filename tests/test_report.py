import json
from pathlib import Path

from polyglot_asr.cli import main as cli_main
from polyglot_asr.eval.report import (
    build_comparison_markdown,
    merge_eval_summaries,
    save_eval_summary,
)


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
