"""Failure handling, second-view scores, and cache keys of the evaluation runner."""

import copy
import json
import sys

import pytest
from fakes import FakeTable

from polyglot_asr.eval import runner
from polyglot_asr.metrics.normalizer import TextNormalizer

DATASETS = {"datasets": {"fleurs_zh": {"hf_id": "google/fleurs", "text_column": "raw_transcription"}}}
MODEL = {"name": "model", "backend": "whisper_hf", "model_id": "openai/whisper-large-v3-turbo"}
SUITE = {"name": "fleurs_zh_test", "dataset": "fleurs_zh", "metric": "cer"}


class EchoBackend:
    """Writes years in Chinese characters, which only the strict score counts as errors."""

    def __init__(self, model_cfg):
        pass

    def transcribe(self, dataset, suite_name):
        return [text.replace("2011", "二零一一") for text in dataset["text"]], 2.0

    def close(self):
        pass


@pytest.fixture
def run(monkeypatch, tmp_path):
    rows = [{"text": "他生于2011年", "duration": 4.0, "sample_id": f"s{i}", "text_id": "t"} for i in range(2)]
    tables = {"fleurs_zh": FakeTable(rows), "empty": FakeTable([]), "gated": None}
    monkeypatch.setattr(runner, "load_asr_split", lambda dataset_name, **_kwargs: tables[dataset_name])
    monkeypatch.setattr(runner, "_create_backend", EchoBackend)

    def _run(*suites):
        cfg = {"models": [MODEL], "eval_suites": list(suites), "output_dir": str(tmp_path)}
        return runner.run_eval_config(cfg, datasets_cfg=DATASETS)

    return _run


def test_suite_result_holds_both_views_and_the_run_settings(run, tmp_path):
    result = run(SUITE)["results"]["model"]["fleurs_zh_test"]
    assert result["headline"] == {"metric": "cer", "strict_pct": 50.0, "format_neutral_pct": 0.0}
    assert result["format_neutral"]["spec_version"] == runner.FORMAT_NEUTRAL_SPEC_VERSION
    assert (result["inference_sec"], result["audio_duration_sec"], result["rtf"]) == (2.0, 8.0, 0.25)
    assert (result["backend"], result["text_column"]) == ("whisper_hf", "raw_transcription")
    assert result["model_config"] == {k: v for k, v in MODEL.items() if k != "name"}
    assert result["environment"]["python"]
    saved = json.loads((tmp_path / "eval_summary.json").read_text(encoding="utf-8"))
    assert saved["results"]["model"]["fleurs_zh_test"] == result


def test_format_neutral_view_is_omitted_when_the_strict_view_keeps_case():
    keep_case = TextNormalizer(lowercase=False)
    assert runner._format_neutral_scores(["Hello"], ["hello"], keep_case) is None


def test_empty_suite_is_an_error_unless_optional(run):
    with pytest.raises(RuntimeError, match="Suite 'empty_test' has no samples"):
        run({"name": "empty_test", "dataset": "empty"})

    summary = run(SUITE, {"name": "gated_test", "dataset": "gated", "optional": True})
    assert summary["skipped_suites"] == {"gated_test": "optional dataset not available"}
    assert list(summary["results"]["model"]) == ["fleurs_zh_test"]


def test_qwen_backend_does_not_fall_back_to_another_loader(monkeypatch):
    monkeypatch.setitem(sys.modules, "qwen_asr", None)
    with pytest.raises(ImportError, match="needs the qwen-asr package"):
        runner._create_backend({"name": "qwen", "backend": "qwen3_asr", "model_id": "Qwen/Qwen3-ASR-0.6B"})


def test_fingerprint_changes_with_everything_it_claims_to_cover(monkeypatch):
    def fingerprint(model=MODEL, suite=SUITE, normalizer=None, datasets=DATASETS, limit=None):
        return runner._compute_run_fingerprint(model, suite, normalizer or TextNormalizer(), datasets, limit)

    base = fingerprint()
    assert fingerprint(model={**MODEL, "name": "renamed"}) == base
    pinned = copy.deepcopy(DATASETS)
    pinned["datasets"]["fleurs_zh"]["revision"] = "abc123"
    changed = {
        "model setting": fingerprint(model={**MODEL, "max_new_tokens": 64}),
        "dataset revision": fingerprint(datasets=pinned),
        "duration filter": fingerprint(datasets={**DATASETS, "max_duration_sec": 20}),
        "metric": fingerprint(suite={**SUITE, "metric": "mer"}),
        "sample limit": fingerprint(limit=5),
        "tag stripping": fingerprint(normalizer=TextNormalizer(strip_tags=False)),
    }
    monkeypatch.setattr(runner, "library_versions", lambda _packages: {"torch": "0"})
    changed["library version"] = fingerprint()
    monkeypatch.setattr(runner, "_evaluation_code_hash", lambda: "other")
    changed["code"] = fingerprint()
    assert len({base, *changed.values()}) == 1 + len(changed), changed
