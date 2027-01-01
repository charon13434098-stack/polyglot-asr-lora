"""Dataset loading: pinned revisions, unreadable audio, language filters, and [UNK] labels."""

from __future__ import annotations

import sys
import types

import pytest
from fakes import FakeTable

from polyglot_asr.data import loaders
from polyglot_asr.data.loaders import (
    DatasetSchemaError,
    get_dataset_spec,
    load_asr_split,
)


@pytest.fixture
def load(monkeypatch):
    """Return ``load(rows, entry, **kwargs)``, which runs the real loader over in-memory rows."""
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(
            Audio=lambda **kw: kw,
            get_dataset_split_names=lambda *a, **kw: ["train", "validation", "test"],
        ),
    )

    def _load(rows, entry=None, **kwargs):
        monkeypatch.setattr(loaders, "_load_hf_dataset_safe", lambda *a, **kw: FakeTable(rows))
        cfg = {"datasets": {"ds": {"hf_id": "fake/ds", "text_column": "text", **(entry or {})}}}
        return load_asr_split("ds", split="test", datasets_cfg=cfg, **kwargs)

    return _load


def _install_hub(monkeypatch, error: Exception | None):
    """Fake ``datasets.load_dataset`` that fails with ``error`` unless the parquet copy is requested."""
    requests = []

    def load_dataset(*args, **kwargs):
        requests.append((args, kwargs))
        if error is not None and kwargs.get("revision") != loaders.PARQUET_REVISION:
            raise error
        return "table"

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    return requests


def test_revision_is_passed_to_the_hub(monkeypatch):
    requests = _install_hub(monkeypatch, None)
    assert loaders._load_hf_dataset_safe("a/b", "zh", "train", None, "abc123") == "table"
    assert requests == [(("a/b", "zh"), {"split": "train", "revision": "abc123"})]
    spec = get_dataset_spec("x", {"datasets": {"x": {"hf_id": "a/b", "revision": "abc123"}}})
    assert spec.revision == "abc123"


def test_script_dataset_uses_the_parquet_copy_only_when_no_revision_is_pinned(monkeypatch):
    error = RuntimeError("Dataset scripts are no longer supported, but found fleurs.py")
    requests = _install_hub(monkeypatch, error)
    assert loaders._load_hf_dataset_safe("google/fleurs", "ja_jp", "test", None) == "table"
    assert [kwargs.get("revision") for _, kwargs in requests] == [None, loaders.PARQUET_REVISION]

    requests.clear()
    with pytest.raises(RuntimeError, match="pinned revision 'abc123'"):
        loaders._load_hf_dataset_safe("google/fleurs", "ja_jp", "test", None, "abc123")
    assert len(requests) == 1


def test_unreadable_audio_headers_are_an_error_unless_allowed(load, caplog):
    good = {"audio": {"array": [0.0] * 32000, "sampling_rate": 16000, "path": "good.wav"}, "text": "好"}
    bad = {"audio": {"bytes": b"not audio", "path": "bad.wav"}, "text": "坏"}
    with pytest.raises(DatasetSchemaError, match="1/2 audio headers of 'ds'"):
        load([good, bad], optional=True)

    kept = load([good, bad], {"allow_unreadable_audio": True})
    assert kept["text"] == ["好"]
    assert "Dropping them" in caplog.text


def test_source_without_a_usable_utterance_is_an_error_unless_optional(load):
    rows = [
        {"audio": {"path": "a.wav"}, "text": "长", "duration": 31.0},
        {"audio": {"path": "b.wav"}, "text": " ", "duration": 1.0},
    ]
    with pytest.raises(ValueError, match=r"no usable utterance: read 2, dropped \{'too long': 1, 'empty text': 1\}"):
        load(rows)
    assert len(load(rows, optional=True)) == 0


def test_language_filter_without_a_match_is_never_skipped_as_optional(load):
    row = {"audio": {"path": "a.wav"}, "text": "テスト", "duration": 1.0}
    with pytest.raises(DatasetSchemaError, match="no language column"):
        load([row], {"language_filter": ["ja"]}, optional=True)
    with pytest.raises(DatasetSchemaError, match="matches none of 1 rows"):
        load([{**row, "language": "zh"}], {"language_filter": ["ja"]}, optional=True)
    assert len(load([{**row, "language": "ja"}], {"language_filter": ["ja"]})) == 1


def test_unk_markers_are_removed_only_from_training_labels(load):
    rows = [
        {"audio": {"path": "a.wav"}, "text": "我 [UNK] 知道", "duration": 1.0},
        {"audio": {"path": "b.wav"}, "text": "[UNK]", "duration": 1.0},
    ]
    assert load(rows)["text"] == ["我 [UNK] 知道", "[UNK]"]
    assert load(rows, strip_unk_labels=True)["text"] == ["我 知道"]


def test_dataset_entry_with_an_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="text_colum"):
        get_dataset_spec("x", {"datasets": {"x": {"hf_id": "a/b", "text_colum": "raw"}}})
