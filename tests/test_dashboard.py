import json
import re

from polyglot_asr.cli import main
from polyglot_asr.eval.dashboard import render_dashboard
from polyglot_asr.eval.error_analysis import analyze_predictions


def test_interactive_dashboard_cli(tmp_path):
    text = "</script><script>alert(0)</script>"
    row = {"id": text, "reference": "好 test", "hypothesis": text}
    pred = tmp_path / "pred.jsonl"
    pred.write_text(json.dumps(row))
    main(
        ["dashboard", "--pred-a", str(pred), "--pred-b", str(pred), "-o", str(tmp_path)]
    )
    html = (tmp_path / "dashboard.html").read_text()
    assert html.count("<svg") == 3 and "<rect" in html and "<circle" in html
    assert all(f'id="{key}"' in html for key in ["tag", "bucket", "query", "direction"])
    assert text not in html and "innerHTML" not in html and "https://" not in html
    rows = json.loads(re.search(r'id="rows">(.*?)</script>', html).group(1))
    assert rows[0]["id"] == text and rows[0]["B"]["hypothesis"] == text
    assert (tmp_path / "error_analysis.json").exists() and (
        tmp_path / "error_analysis.md"
    ).exists()


def test_single_dashboard_perfect():
    html = render_dashboard(
        analyze_predictions([{"reference": "go", "hypothesis": "go"}])
    )
    assert html.count("<svg") == 2
    assert "Reference distribution" in html
    assert "0.00% MER" in html and "<circle" not in html


def test_dashboard_preserves_large_integer_ids():
    uid = 9007199254740993
    report = analyze_predictions([{"id": uid, "reference": "go", "hypothesis": "go"}])
    html = render_dashboard(report)
    rows = json.loads(re.search(r'id="rows">(.*?)</script>', html).group(1))
    assert rows[0]["id"] == str(uid)
    assert report["utterances"][0]["id"] == uid
