import importlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def diagnostics():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        yield importlib.import_module("run_diagnostics")
        for name in ("run_diagnostics", "verify_archived_results"):
            sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def published():
    return json.loads((ROOT / "docs/diagnostics.json").read_text(encoding="utf-8"))


def test_m1_scores_and_intervals_recompute_from_the_published_counts(diagnostics, published):
    edge = published["m1_edge"]
    assert edge["utterances"] == len(edge["counts"]["ref_tokens"])
    assert edge["ref_tokens"] == sum(edge["counts"]["ref_tokens"])
    for name, backend in edge["backends"].items():
        assert sum(backend["edits"].values()) == sum(edge["counts"]["errors"][name])

    recomputed = diagnostics.m1_statistics(edge["counts"])
    assert recomputed["mer_pct"] == edge["mer_pct"]
    assert recomputed["paired_bootstrap"] == edge["paired_bootstrap"]
    for key, value in recomputed["largest_gap"].items():
        assert edge["largest_gap"][key] == value


def test_replay_duration_shares_follow_from_the_published_clip_lengths(diagnostics, published):
    section = published["replay_duration_share"]
    clips = section["mean_clip_s"]
    replay_clip_s = sum(clips[suite] for suite in diagnostics.FLEURS_SUITES) / 3
    for share, expected in section["estimated_duration_share_pct_by_count_share_pct"].items():
        estimate = diagnostics.duration_share_pct(float(share), replay_clip_s, clips[diagnostics.ASCEND])
        assert estimate == pytest.approx(expected, abs=0.15)


def test_duration_share_equals_count_share_for_equally_long_clips(diagnostics):
    assert diagnostics.duration_share_pct(25, 4.0, 4.0) == 25.0
    assert diagnostics.duration_share_pct(50, 9.0, 1.0) == 90.0


def test_reference_spacing_counts_only_spaces_between_cjk_characters(diagnostics):
    def rows(*texts):
        return [{"reference": text} for text in texts]

    archive = {
        diagnostics.TRANSCRIPTION_MODEL: {suite: rows("你 好 ok", "a b") for suite in diagnostics.FLEURS_SUITES},
        diagnostics.RAW_TRANSCRIPTION_MODEL: {suite: rows("你好，OK", "a b") for suite in diagnostics.FLEURS_SUITES},
    }
    section = diagnostics.reference_spacing(archive)["fleurs_zh_test"]
    assert section["transcription"]["with_space_between_cjk"] == 1
    assert section["raw_transcription"]["with_space_between_cjk"] == 0
    assert section["raw_transcription"]["with_punctuation"] == 1
    assert section["raw_transcription"]["with_uppercase"] == 1


def test_filler_references_are_separated_from_other_chinese_speech(diagnostics):
    references = ["嗯", "呃嗯", "嗯对", "嗯 ok", "你好"]
    outputs = {model: references for model in diagnostics.MODEL_NAMES}
    outputs["exp0_whisper"] = ["Mm-hmm.", "呃嗯", "嗯对", "嗯 ok", "hello"]
    archive = {
        model: {diagnostics.ASCEND: [{"reference": r, "hypothesis": h} for r, h in zip(references, hypotheses)]}
        for model, hypotheses in outputs.items()
    }
    section = diagnostics.filler_references(archive)
    assert (section["cjk_only_references"], section["filler_references"]) == (4, 2)
    assert section["models"]["exp2_all"]["cjk_only_mer_pct"] == 0.0
    # Token counts of the Chinese-only references: 1 + 2 + 2 + 2. Errors: "Mm-hmm." 2, "hello" 2.
    assert section["models"]["exp0_whisper"] == {
        "fillers_without_cjk_output": 1,
        "cjk_only_mer_pct": 57.14,
        "cjk_only_mer_without_fillers_pct": 50.0,
    }


def test_filler_section_uses_the_chinese_only_utterances_of_the_audit(published):
    audit = json.loads((ROOT / "docs/audit_summary.json").read_text(encoding="utf-8"))
    for model, values in published["filler_references"]["models"].items():
        stratum = audit["ascend_strata"][model]["strata"]["cjk_only"]
        assert values["cjk_only_mer_pct"] == stratum["mer_pct"]
        assert published["filler_references"]["cjk_only_references"] == stratum["num_samples"]


def test_published_diagnostics_contain_no_transcripts():
    text = (ROOT / "docs/diagnostics.json").read_text(encoding="utf-8")
    assert not re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text)
    assert "transcripts" not in text and "hypothesis" not in text
