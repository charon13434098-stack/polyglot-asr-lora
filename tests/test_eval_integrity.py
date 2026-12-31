"""Evaluation integrity tests: leakage prevention, strict schema checks, cache invalidation, and label masking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglot_asr.cli import build_parser
from polyglot_asr.data.loaders import (
    DatasetSpec,
    _detect_text_column,
    _partition_single_split_indices,
)
from polyglot_asr.eval import runner
from polyglot_asr.metrics.mer import compute_script_strata, tokenize_mixed
from polyglot_asr.metrics.normalizer import TextNormalizer
from polyglot_asr.train.qwen3_asr_lora import Qwen3ASRLoRACollator


def test_explicit_text_column_missing_raises_without_silent_fallback():
    spec = DatasetSpec(
        name="fleurs_zh",
        hf_id="google/fleurs",
        config="cmn_hans_cn",
        text_column="raw_transcription",
    )
    with pytest.raises(KeyError, match="Refusing silent fallback"):
        _detect_text_column(["audio", "transcription"], spec)

    assert _detect_text_column(["audio", "transcription", "raw_transcription"], spec) == "raw_transcription"


def test_single_split_partition_indices_are_strictly_disjoint_and_exhaustive():
    train = _partition_single_split_indices(100, "train", seed=42)
    val = _partition_single_split_indices(100, "validation", seed=42)
    test = _partition_single_split_indices(100, "test", seed=42)

    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    s_train, s_val, s_test = set(train), set(val), set(test)
    assert s_train.isdisjoint(s_val)
    assert s_train.isdisjoint(s_test)
    assert s_val.isdisjoint(s_test)
    assert (s_train | s_val | s_test) == set(range(100))

    # Deterministic across repeated calls with the same seed
    assert train == _partition_single_split_indices(100, "train", seed=42)


def test_japanese_iteration_mark_preserved_in_mixed_tokenizer():
    norm = TextNormalizer(convert_t2s=False)
    assert tokenize_mixed("時々、テストする", norm) == ["時", "々", "テ", "ス", "ト", "す", "る"]


def test_script_strata_isolates_true_code_switching_from_monolingual_english():
    norm = TextNormalizer(convert_t2s=False)
    refs = ["我喜欢 Python", "今天天气很好", "hello world", "测试 API"]
    hyps = ["我喜欢 派森", "今天天气很好", "hello earth", "测试 API"]
    strata = compute_script_strata(refs, hyps, normalizer=norm)

    assert strata["cjk_only"]["num_samples"] == 1
    assert strata["cjk_only"]["mer_pct"] == 0.0
    assert strata["code_switched"]["num_samples"] == 2
    assert strata["code_switched"]["latin_ref_tokens"] == 2  # Python + API only
    assert strata["code_switched"]["latin_wer_pct"] == 50.0
    assert strata["latin_only"]["num_samples"] == 1
    assert strata["latin_only"]["latin_wer_pct"] == 50.0


def test_eval_runner_invalidates_resume_cache_on_config_drift_or_missing_predictions(
    tmp_path: Path, monkeypatch
):
    calls: list[str] = []

    class FakeDataset(list):
        def __getitem__(self, key):
            if key in {"text", "duration", "sample_id"}:
                return [row[key] for row in self]
            return super().__getitem__(key)

    class FakeBackend:
        def __init__(self, model_cfg):
            self.tag = model_cfg.get("adapter_path") or "base"

        def transcribe(self, dataset, suite_name: str):
            calls.append(f"{self.tag}:{suite_name}")
            return [row["text"] for row in dataset], 0.05

        def close(self):
            pass

    def fake_load_asr_split(dataset_name, split="test", max_samples=None, **kwargs):
        rows = [
            {
                "sample_id": f"{dataset_name}:{split}:{i}",
                "text": "我喜欢 Python",
                "duration": 2.0,
                "audio": {"array": [], "sampling_rate": 16000},
            }
            for i in range(max_samples or 3)
        ]
        return FakeDataset(rows)

    monkeypatch.setattr(runner, "_create_backend", FakeBackend)
    monkeypatch.setattr(runner, "load_asr_split", fake_load_asr_split)

    ds_cfg = {
        "datasets": {
            "fleurs_zh": {
                "hf_id": "google/fleurs",
                "config": "cmn_hans_cn",
                "text_column": "raw_transcription",
            }
        }
    }
    out_dir = tmp_path / "eval_cache"
    base_cfg = {
        "experiment_name": "cache_test",
        "output_dir": str(out_dir),
        "models": [{"name": "m1", "backend": "whisper_hf", "model_id": "dummy", "adapter_path": "v1"}],
        "eval_suites": [{"name": "fleurs_zh_test", "dataset": "fleurs_zh", "split": "test"}],
        "normalizer": {"convert_t2s": False},
    }

    # 1) Initial run populates summary with fingerprint + sample_id in predictions
    summary1 = runner.run_eval_config(base_cfg, datasets_cfg=ds_cfg, resume=True)
    assert calls == ["v1:fleurs_zh_test"]
    assert "run_fingerprint" in summary1["results"]["m1"]["fleurs_zh_test"]
    pred_file = out_dir / "predictions" / "m1__fleurs_zh_test.jsonl"
    first_row = json.loads(pred_file.read_text(encoding="utf-8").splitlines()[0])
    assert first_row["sample_id"] == "fleurs_zh:test:0"

    # 2) Identical run hits cache cleanly
    calls.clear()
    runner.run_eval_config(base_cfg, datasets_cfg=ds_cfg, resume=True)
    assert calls == []

    # 3) Changing adapter_path invalidates cache even when model name & suite name stay identical
    changed_adapter_cfg = json.loads(json.dumps(base_cfg))
    changed_adapter_cfg["models"][0]["adapter_path"] = "v2"
    runner.run_eval_config(changed_adapter_cfg, datasets_cfg=ds_cfg, resume=True)
    assert calls == ["v2:fleurs_zh_test"]

    # 4) Changing reference text_column invalidates cache
    calls.clear()
    changed_ds_cfg = json.loads(json.dumps(ds_cfg))
    changed_ds_cfg["datasets"]["fleurs_zh"]["text_column"] = "transcription"
    runner.run_eval_config(changed_adapter_cfg, datasets_cfg=changed_ds_cfg, resume=True)
    assert calls == ["v2:fleurs_zh_test"]

    # 5) Missing prediction file invalidates cache
    calls.clear()
    pred_file.unlink()
    runner.run_eval_config(changed_adapter_cfg, datasets_cfg=changed_ds_cfg, resume=True)
    assert calls == ["v2:fleurs_zh_test"]
    assert pred_file.is_file()


def test_qwen3_collator_tensor_masking_and_per_sample_zero_token_rejection():
    torch = pytest.importorskip("torch")

    class FakeTokenizer:
        pad_token_id = 0
        eos_token = "<|im_end|>"
        padding_side = "left"

        def get_vocab(self):
            return {"<|im_end|>": 99}

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(i) for i in ids)

    class FakeProcessor:
        tokenizer = FakeTokenizer()

        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False):
            return "<PROMPT>"

        def __call__(self, text, audio, sampling_rate, return_tensors, padding):
            # Tokenize each character as an integer ID >= 1, right-padded with 0
            seqs = [[ord(ch) for ch in t] for t in text]
            max_len = max(len(s) for s in seqs)
            ids = [s + [0] * (max_len - len(s)) for s in seqs]
            attn = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
            }

    collator = Qwen3ASRLoRACollator(processor=FakeProcessor())
    batch = collator(
        [
            {"audio": {"array": [0.0]}, "text": "hello", "source": "fleurs_en"},
            {"audio": {"array": [0.0]}, "text": "hi", "source": "fleurs_en"},
        ]
    )
    labels = batch["labels"]
    prompt_len = len("<PROMPT>")
    # Prompt prefix is masked to -100; target tokens remain supervised; trailing pad is -100
    assert (labels[:, :prompt_len] == -100).all()
    assert (labels[0, prompt_len:] != -100).sum().item() == len("language English<asr_text>hello<|im_end|>")
    assert (labels[1, prompt_len:] != -100).sum().item() == len("language English<asr_text>hi<|im_end|>")
    assert (labels[1][batch["attention_mask"][1] == 0] == -100).all()

    # Now simulate one sample having 0 supervised tokens while another sample still has valid tokens
    class BrokenSecondSampleProcessor(FakeProcessor):
        def __call__(self, text, audio, sampling_rate, return_tensors, padding):
            if text[0] != "<PROMPT>":
                # Drop target for sample[1] so full_len == prompt_len on sample[1]
                text = [text[0], "<PROMPT>"]
            return super().__call__(text, audio, sampling_rate, return_tensors, padding)

    broken_collator = Qwen3ASRLoRACollator(processor=BrokenSecondSampleProcessor())
    with pytest.raises(RuntimeError, match=r"sample\(s\) \[1\]"):
        broken_collator(
            [
                {"audio": {"array": [0.0]}, "text": "hello", "source": "fleurs_en"},
                {"audio": {"array": [0.0]}, "text": "hi", "source": "fleurs_en"},
            ]
        )


def test_cli_merge_reports_default_output_does_not_overwrite_docs_results():
    parser = build_parser()
    args = parser.parse_args(["merge-reports", "outputs/exp0/eval_summary.json"])
    assert args.output == "outputs/merged_results.md"
    assert args.output != "docs/results.md"


def test_recording_ids_stay_unique_when_upstream_text_id_repeats_and_pairing_enforces_sample_id():
    from polyglot_asr.data.loaders import _extract_recording_and_text_ids
    from polyglot_asr.eval.error_analysis import pair_predictions

    class FakeDS(dict):
        @property
        def column_names(self):
            return list(self.keys())

        def __len__(self):
            return len(self["id"])

    # Same text_id (101) recorded by two distinct speakers/files
    ds = FakeDS(
        id=[101, 101, 102],
        audio=[
            {"path": "/tmp/spk1_101.wav"},
            {"path": "/tmp/spk2_101.wav"},
            {"path": "/tmp/spk1_102.wav"},
        ],
    )
    sample_ids, text_ids = _extract_recording_and_text_ids(ds, "audio", "fleurs_zh", "test")
    assert len(set(sample_ids)) == 3
    assert text_ids == ["101", "101", "102"]

    # Pairing must reject mismatched sample_id even when index and reference match
    a = [{"index": 0, "sample_id": "fleurs_zh:test:spk1_101.wav", "reference": "你好", "hypothesis": "你好"}]
    b = [{"index": 0, "sample_id": "fleurs_zh:test:spk2_101.wav", "reference": "你好", "hypothesis": "你好"}]
    with pytest.raises(ValueError, match="sample_id"):
        pair_predictions(a, b)


def test_loaders_cross_seed_and_partial_split_never_leak_and_probe_error_fails_closed(monkeypatch):
    import sys
    import types

    from polyglot_asr.data import loaders

    class FakeTable:
        def __init__(self, rows: list[dict]):
            self._rows = rows

        @property
        def column_names(self):
            return list(self._rows[0].keys()) if self._rows else []

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, key):
            return [r[key] for r in self._rows]

        def select(self, idxs):
            return FakeTable([self._rows[i] for i in idxs])

        def shuffle(self, seed=42):
            import random as _r

            idxs = list(range(len(self._rows)))
            _r.Random(seed).shuffle(idxs)
            return self.select(idxs)

        def remove_columns(self, cols):
            drop = set(cols)
            return FakeTable([{k: v for k, v in r.items() if k not in drop} for r in self._rows])

        def rename_column(self, old, new):
            return FakeTable([{(new if k == old else k): v for k, v in r.items()} for r in self._rows])

        def add_column(self, name, vals):
            return FakeTable([{**r, name: v} for r, v in zip(self._rows, vals)])

        def cast_column(self, col, _feat):
            return self

    full_rows = [
        {"audio": {"path": f"rec_{i:03d}.wav"}, "text": f"utt {i}", "duration": 2.0}
        for i in range(60)
    ]
    ds_cfg = {
        "sampling_rate": 16000,
        "min_duration_sec": 0.5,
        "max_duration_sec": 30.0,
        "datasets": {
            "partial_ds": {
                "hf_id": "fake/partial",
                "text_column": "text",
                "audio_column": "audio",
                "partition_seed": 42,
            }
        },
    }

    # Case 1: Upstream only has train+validation (missing test) AND different caller seeds (7 vs 99)
    fake_datasets = types.SimpleNamespace(
        Audio=lambda **kw: kw,
        get_dataset_split_names=lambda *a, **kw: ["train", "validation"],
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setattr(loaders, "_load_hf_dataset_safe", lambda *a, **kw: FakeTable(full_rows))

    train_ds = loaders.load_asr_split("partial_ds", split="train", seed=7, datasets_cfg=ds_cfg)
    val_ds = loaders.load_asr_split("partial_ds", split="validation", seed=13, datasets_cfg=ds_cfg)
    test_ds = loaders.load_asr_split("partial_ds", split="test", seed=99, datasets_cfg=ds_cfg)

    train_texts, val_texts, test_texts = set(train_ds["text"]), set(val_ds["text"]), set(test_ds["text"])
    assert train_texts.isdisjoint(test_texts)
    assert train_texts.isdisjoint(val_texts)
    assert val_texts.isdisjoint(test_texts)
    assert len(train_texts | val_texts | test_texts) == 60

    # Case 2: Split probing failure fails closed instead of silently returning unpartitioned train
    def _boom(*a, **kw):
        raise ConnectionError("network down")

    fake_datasets_fail = types.SimpleNamespace(Audio=lambda **kw: kw, get_dataset_split_names=_boom)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_fail)
    with pytest.raises(RuntimeError, match="prevent train/test leakage"):
        loaders.load_asr_split("partial_ds", split="train", seed=42, datasets_cfg=ds_cfg)


def test_eval_runner_busts_cache_on_inplace_weight_swap_corrupt_jsonl_and_removed_suite(
    tmp_path: Path, monkeypatch
):
    calls: list[str] = []

    class FakeDataset(list):
        def __getitem__(self, key):
            if key in {"text", "duration", "sample_id", "text_id"}:
                return [row[key] for row in self]
            return super().__getitem__(key)

    class FakeBackend:
        def __init__(self, model_cfg):
            self.adapter = model_cfg.get("adapter_path")

        def transcribe(self, dataset, suite_name: str):
            calls.append(suite_name)
            return [row["text"] for row in dataset], 0.05

        def close(self):
            pass

    def fake_load(dataset_name, split="test", max_samples=None, **kwargs):
        return FakeDataset(
            [
                {
                    "sample_id": f"{dataset_name}:{split}:rec_{i}.wav",
                    "text_id": str(i),
                    "text": "测试 Python",
                    "duration": 2.0,
                    "audio": {"array": [], "sampling_rate": 16000},
                }
                for i in range(2)
            ]
        )

    monkeypatch.setattr(runner, "_create_backend", FakeBackend)
    monkeypatch.setattr(runner, "load_asr_split", fake_load)

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    weight_file = adapter_dir / "adapter_model.safetensors"
    weight_file.write_bytes(b"weights-v1")

    ds_cfg = {"datasets": {"s1": {"hf_id": "a", "text_column": "raw"}, "s2": {"hf_id": "b", "text_column": "raw"}}}
    out_dir = tmp_path / "out"
    cfg = {
        "experiment_name": "hardening",
        "output_dir": str(out_dir),
        "models": [{"name": "m1", "backend": "whisper_hf", "model_id": "dummy", "adapter_path": str(adapter_dir)}],
        "eval_suites": [
            {"name": "suite1", "dataset": "s1", "split": "test"},
            {"name": "suite2", "dataset": "s2", "split": "test"},
        ],
        "normalizer": {"convert_t2s": False},
    }

    runner.run_eval_config(cfg, datasets_cfg=ds_cfg, resume=True)
    assert calls == ["suite1", "suite2"]

    # 1) Same adapter path, modified weights bytes -> MUST bust cache
    calls.clear()
    weight_file.write_bytes(b"weights-v2-changed-size")
    runner.run_eval_config(cfg, datasets_cfg=ds_cfg, resume=True)
    assert calls == ["suite1", "suite2"]

    # 2) Corrupted/truncated prediction JSONL ('{') -> MUST bust cache for that suite
    calls.clear()
    (out_dir / "predictions" / "m1__suite1.jsonl").write_text("{", encoding="utf-8")
    runner.run_eval_config(cfg, datasets_cfg=ds_cfg, resume=True)
    assert calls == ["suite1"]

    # 3) Removing suite2 from config -> MUST prune suite2 from summary
    calls.clear()
    pruned_cfg = json.loads(json.dumps(cfg))
    pruned_cfg["eval_suites"] = [cfg["eval_suites"][0]]
    summary = runner.run_eval_config(pruned_cfg, datasets_cfg=ds_cfg, resume=True)
    assert list(summary["results"]["m1"].keys()) == ["suite1"]


def test_qwen3_target_routes_pure_english_ascend_and_metric_matched_bootstrap():
    from polyglot_asr.metrics.mer import paired_bootstrap_metric_test
    from polyglot_asr.train.qwen3_asr_lora import format_qwen3_target

    assert format_qwen3_target("what about you", "ascend") == "language English<asr_text>what about you"
    assert format_qwen3_target("我喜欢 Python", "ascend") == "language Chinese<asr_text>我喜欢 Python"

    refs = ["hello world test"] * 10
    hyps_a = ["hello earth test"] * 10
    hyps_b = ["hello world test"] * 10
    res_wer = paired_bootstrap_metric_test(refs, hyps_a, hyps_b, metric="wer", num_bootstrap=200, seed=42)
    res_cer = paired_bootstrap_metric_test(refs, hyps_a, hyps_b, metric="cer", num_bootstrap=200, seed=42)
    assert res_wer.metric == "wer" and res_cer.metric == "cer"
    assert res_wer.mer_a != res_cer.mer_a
    assert res_wer.zero_crossing_draws == 0
    assert res_wer.mc_upper95_p > 0.0


def test_public_audit_counts_and_results_md_tables_stay_in_sync():
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    script_path = root / "scripts" / "verify_archived_results.py"
    spec = importlib.util.spec_from_file_location("verify_archived_results", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    audit_path = root / "docs" / "audit_summary.json"
    counts_path = root / "docs" / "public_utterance_counts.json.gz"
    results_md = (root / "docs" / "results.md").read_text(encoding="utf-8")

    # 1) Offline public verification must pass cleanly without private outputs/
    mod.verify_public_counts(audit_path, counts_path)

    # 2) Auto-generated tables embedded in docs/results.md must match audit_summary.json byte-for-byte
    start_marker = "<!-- AUTO-GENERATED-AUDIT-TABLES:START -->\n"
    end_marker = "<!-- AUTO-GENERATED-AUDIT-TABLES:END -->"
    assert start_marker in results_md and end_marker in results_md
    embedded = results_md.split(start_marker, 1)[1].split(end_marker, 1)[0]
    expected = mod.render_audit_markdown_tables(json.loads(audit_path.read_text(encoding="utf-8")))
    assert embedded == expected

    # 3) Strict alignment check must raise AuditFailureError on duration mismatch
    bad_data = {
        "m1": {s: [{"index": 0, "reference": "a", "hypothesis": "a", "duration": 1.0}] for s in mod.SUITES},
        "m2": {s: [{"index": 0, "reference": "a", "hypothesis": "a", "duration": 2.0}] for s in mod.SUITES},
    }
    with pytest.raises(mod.AuditFailureError, match="duration mismatch"):
        mod._validate_suite_alignment(bad_data, [("m1", "x"), ("m2", "y")])


def test_public_audit_rejects_tampered_metrics_metadata_and_swapped_recordings(tmp_path):
    import gzip
    import importlib.util

    from polyglot_asr.metrics.mer import paired_bootstrap_from_counts

    root = Path(__file__).resolve().parents[1]
    script_path = root / "scripts" / "verify_archived_results.py"
    spec = importlib.util.spec_from_file_location("verify_archived_results", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    orig_audit = json.loads((root / "docs" / "audit_summary.json").read_text(encoding="utf-8"))
    with gzip.open(root / "docs" / "public_utterance_counts.json.gz", "rt", encoding="utf-8") as fh:
        orig_pub = json.load(fh)

    def _run_tampered(audit_obj, pub_obj):
        a_path = tmp_path / "audit.json"
        c_path = tmp_path / "counts.json.gz"
        a_path.write_text(json.dumps(audit_obj), encoding="utf-8")
        c_path.write_bytes(gzip.compress(json.dumps(pub_obj).encode("utf-8"), mtime=0))
        mod.verify_public_counts(a_path, c_path)

    # 1) Tampering exp5c FLEURS-ZH CER to 99.99% MUST fail
    bad = json.loads(json.dumps(orig_audit))
    bad["fleurs_cross_rescore"]["exp5c_raw"]["zh_cer_fixed_raw_pct"] = 99.99
    with pytest.raises(mod.AuditFailureError, match="zh_cer_fixed_raw_pct"):
        _run_tampered(bad, orig_pub)

    # 2) Tampering exp2 embedded EN WER to 99.99% MUST fail
    bad = json.loads(json.dumps(orig_audit))
    bad["ascend_strata"]["exp2_all"]["strata"]["code_switched"]["latin_wer_pct"] = 99.99
    with pytest.raises(mod.AuditFailureError, match="Embedded EN WER"):
        _run_tampered(bad, orig_pub)

    # 3) Tampering metadata / input_sha256 MUST fail
    bad = json.loads(json.dumps(orig_audit))
    bad["input_sha256"]["exp0_whisper__ascend_test"] = "deadbeef00000000"
    with pytest.raises(mod.AuditFailureError, match="input_sha256"):
        _run_tampered(bad, orig_pub)

    # 4) Tampering a single FLEURS-ZH old-ref error count on exp3 MUST fail
    bad_pub = json.loads(json.dumps(orig_pub))
    bad_pub["suites"]["fleurs_zh_test"]["models"]["exp3_dora"]["fixed_old"][0][0] += 50
    with pytest.raises(mod.AuditFailureError, match="exp3_dora"):
        _run_tampered(orig_audit, bad_pub)

    # 5) Swapping recording sample_id on FLEURS MUST fail alignment
    swapped_fleurs = {
        "m1": {
            s: [
                {"index": 0, "sample_id": "rec_a", "reference": "a", "hypothesis": "a", "duration": 1.0},
                {"index": 1, "sample_id": "rec_b", "reference": "b", "hypothesis": "b", "duration": 1.0},
            ]
            for s in mod.SUITES
        },
        "m2": {
            s: [
                {"index": 0, "sample_id": "rec_b" if s == "fleurs_zh_test" else "rec_a", "reference": "a", "hypothesis": "a", "duration": 1.0},
                {"index": 1, "sample_id": "rec_a" if s == "fleurs_zh_test" else "rec_b", "reference": "b", "hypothesis": "b", "duration": 1.0},
            ]
            for s in mod.SUITES
        },
    }
    with pytest.raises(mod.AuditFailureError, match="sample_id mismatch"):
        mod._validate_suite_alignment(swapped_fleurs, [("m1", "x"), ("m2", "y")])

    # 6) Paired bootstrap from counts must reject different per-utterance ref lengths with same sum
    with pytest.raises(ValueError, match="per-utterance reference units"):
        paired_bootstrap_from_counts([(1, 2), (0, 4)], [(1, 4), (0, 2)], num_bootstrap=50, seed=42)

