import json

import pytest

from polyglot_asr.cli import main
from polyglot_asr.eval.error_analysis import (
    analyze_predictions,
    load_predictions,
    markdown,
)
from polyglot_asr.metrics.mer import compute_mer


def prediction(reference, hypothesis, **kwargs):
    return {"reference": reference, "hypothesis": hypothesis, **kwargs}


@pytest.mark.parametrize(
    ("ref", "hyp", "tags"),
    [
        ("我用 code", "我用", {"boundary", "english_missing"}),
        ("我用 code", "我用 new code", {"boundary", "english_insertion"}),
        ("我用 code", "我有 code", {"boundary", "cjk", "cjk_substitution"}),
        ("我用 code", "我用 コード", {"boundary", "english_to_cjk", "cjk"}),
        ("They walked", "they walk", {"english_substitution"}),
        ("你好呀", "你早呀", {"cjk", "cjk_substitution"}),
        ("你好呀", "你呀", {"cjk"}),
        ("你好呀", "你们好呀", {"cjk"}),
        ("你呀", "你 hi", {"cjk_to_english"}),
        ("[noise] ＡＰＩ， don't!", "api don't", set()),
        ("", "hello", {"english_insertion"}),
        ("", "", set()),
    ],
)
def test_alignment(ref, hyp, tags):
    report = analyze_predictions([prediction(ref, hyp)])
    row = report["utterances"][0]["A"]
    assert set(row["counts"]) == tags
    assert row["mer"] == compute_mer([ref], [hyp])
    assert row["errors"] == sum(e["op"] != "equal" for e in row["alignment"])


def test_flags_and_weighted_buckets():
    rows = [
        prediction("甲", ""),
        prediction("你好です", "你好です"),
        prediction("甲 go", "go " * 12),
        prediction("甲 go 乙 no", "甲 go 乙 no"),
    ]
    report = analyze_predictions(rows)
    a = report["models"]["A"]
    assert a["buckets"]["0"]["mer"] == pytest.approx(0.2)
    assert [v["samples"] for v in a["buckets"].values()] == [2, 1, 1]
    for name in ("dropped_output", "length_blowup", "repetition_loop", "hallucination"):
        assert a["categories"][name] == {"count": 1, "rate": 0.25}
    assert report["utterances"][2]["A"]["repeated_phrase"] == "go"
    assert a["mer"] == compute_mer(
        [r["reference"] for r in rows], [r["hypothesis"] for r in rows]
    )


def test_paired_order_top_k_and_bootstrap():
    a = [
        prediction("我 go", "我", index=11),
        prediction("我", "", index=42),
        prediction("好", "好", index=23),
    ]
    b = [
        prediction("好", "坏", index=23),
        prediction("我", "我", index=42),
        prediction("我 go", "我 go", index=11),
    ]
    report = analyze_predictions(a, b, top_k=1, bootstrap=32)
    assert report["improved"] == [1]
    assert report["regressed"] == [2]
    assert report["bootstrap"]["diff_b_minus_a_pct"] == -25
    assert report["bootstrap"]["num_bootstrap"] == 32
    assert "<del>好</del><ins>坏</ins>" in markdown(report)
    assert (
        analyze_predictions([prediction("", "")], [prediction("", "hi")])["bootstrap"]
        is None
    )


@pytest.mark.parametrize(
    "candidate",
    [
        [],
        [prediction("wrong", "", id=1)],
        [prediction("a", "", id=2)],
        [prediction("a", "")],
    ],
)
def test_unpaired_rejected(candidate):
    with pytest.raises(ValueError):
        analyze_predictions([prediction("a", "", id=1)], candidate)
    with pytest.raises(ValueError, match="Duplicate"):
        analyze_predictions(
            [prediction("a", "", id=1)] * 2, [prediction("a", "", id=1)] * 2
        )


def test_analyze_cli(tmp_path):
    pred = tmp_path / "pred.jsonl"
    for invalid in ("", "{}", '{"reference":"x","hypothesis":null}'):
        pred.write_text(invalid)
        with pytest.raises(ValueError):
            load_predictions(pred)
    pred.write_text(json.dumps(prediction("你好", "你")) + "\n\n")
    main(["analyze", "--predictions", str(pred), "-o", str(tmp_path)])
    assert (
        json.loads((tmp_path / "error_analysis.json").read_text())["models"]["A"]["mer"]
        == 0.5
    )
    assert "50.00%" in (tmp_path / "error_analysis.md").read_text()


@pytest.mark.parametrize("key", ["id", "index"])
def test_compare_pairs_jsonl_and_rejects_bad_pairs(tmp_path, capsys, key):
    a, b = tmp_path / "a", tmp_path / "b"
    rows = [prediction(text, text, **{key: i}) for i, text in enumerate(["one", "two"])]
    a.write_text("\n".join(map(json.dumps, rows)))
    b.write_text("\n".join(map(json.dumps, reversed(rows))))
    args = ["compare", "--pred-a", str(a), "--pred-b", str(b)]
    main(args)
    result = json.loads(capsys.readouterr().out)
    assert result["diff_b_minus_a_pct"] == 0 and result["p_value"] == 1
    for bad, reason in [
        (rows[:1], "counts differ"),
        ([rows[0]] * 2, "Duplicate"),
        ([rows[0], dict(rows[1], reference="x")], "Reference mismatch"),
    ]:
        b.write_text("\n".join(map(json.dumps, bad)))
        with pytest.raises(SystemExit):
            main(args)
        assert reason in capsys.readouterr().err


@pytest.mark.parametrize("command", ["analyze", "dashboard", "score", "compare"])
def test_cli_normalization_flags(command, tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    ref, hyp = "Code!", "code"
    args = [command, "--keep-case", "--keep-punct", "--no-t2s"]
    if command == "score":
        a.write_text(ref)
        b.write_text(hyp)
        main([*args, "--ref", str(a), "--hyp", str(b)])
        metrics = json.loads(capsys.readouterr().out)
        assert metrics["mer"] == 1 and metrics["cer"] == pytest.approx(2 / 5)
    else:
        a.write_text(json.dumps(prediction(ref, ref)))
        b.write_text(json.dumps(prediction(ref, hyp)))
        args.extend(["--pred-a", str(a), "--pred-b", str(b)])
        if command == "compare":
            main(args)
            assert json.loads(capsys.readouterr().out)["diff_b_minus_a_pct"] == 100
        else:
            main([*args, "-o", str(tmp_path)])
            report = json.loads((tmp_path / "error_analysis.json").read_text())
            assert report["models"]["B"]["mer"] == 1


def test_zero_token_draws_excluded():
    a = [prediction("", ""), prediction("yes", "yes")]
    b = [prediction("", "noise"), prediction("yes", "no")]
    report = analyze_predictions(a, b, bootstrap=100)
    stats = report["bootstrap"]
    assert 0 < stats["valid_bootstrap_draws"] < stats["num_bootstrap"] == 100
    assert stats["ci95_diff_pct"] == [100, 200]
    assert stats["p_value"] == round(2 / (stats["valid_bootstrap_draws"] + 1), 4)
    assert f"{stats['valid_bootstrap_draws']}/100 valid" in markdown(report)
