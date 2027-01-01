"""Evaluation integrity tests: leakage prevention, strict schema checks, cache invalidation, and label masking."""

from __future__ import annotations

import copy
import gzip
import importlib.util
import json
from pathlib import Path

import pytest
from fakes import FakeTable

from polyglot_asr.cli import build_parser
from polyglot_asr.data.loaders import (
    DatasetSpec,
    _detect_text_column,
    _partition_single_split_indices,
)
from polyglot_asr.eval import runner
from polyglot_asr.metrics.mer import (
    compute_script_strata,
    paired_bootstrap_from_counts,
    tokenize_mixed,
)
from polyglot_asr.metrics.normalizer import TextNormalizer
from polyglot_asr.train.qwen3_asr_lora import Qwen3ASRLoRACollator

ROOT = Path(__file__).resolve().parents[1]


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
    assert res_wer.p_value == pytest.approx(2 / 201)


@pytest.fixture(scope="module")
def audit_script():
    spec = importlib.util.spec_from_file_location("verify_archived_results", ROOT / "scripts/verify_archived_results.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def published():
    audit = json.loads((ROOT / "docs/audit_summary.json").read_text(encoding="utf-8"))
    with gzip.open(ROOT / "docs/public_utterance_counts.json.gz", "rt", encoding="utf-8") as handle:
        return {"audit": audit, "counts": json.load(handle)}


def test_public_audit_recomputes_every_section_from_counts(audit_script, published):
    checked = audit_script.verify_public_counts(
        ROOT / "docs/audit_summary.json", ROOT / "docs/public_utterance_counts.json.gz"
    )
    expected = {*audit_script.METADATA_KEYS, *audit_script.AUDIT_SECTIONS} - {"alignment"}
    assert set(checked) == expected
    # B=5,000 comparisons: 12 ASCEND pairs x 8 scopes, and 8 pairs x 5 scopes in each FLEURS language.
    audit = published["audit"]
    assert sum(len(scopes) for scopes in audit["bootstrap_ascend"].values()) == 12 * 8
    assert sum(len(scopes) for pairs in audit["bootstrap_fleurs"].values() for scopes in pairs.values()) == 3 * 8 * 5


def test_results_md_tables_match_the_audit_file(audit_script, published, tmp_path):
    results_md = tmp_path / "results.md"
    text = (ROOT / "docs/results.md").read_text(encoding="utf-8")
    results_md.write_text(text, encoding="utf-8")
    audit_script.sync_results_tables(results_md, published["audit"], write=False)

    results_md.write_text(text.replace("| exp5c | 6.28% / 6.40% |", "| exp5c | 5.28% / 6.40% |"), encoding="utf-8")
    with pytest.raises(audit_script.AuditFailureError, match="generated tables differ"):
        audit_script.sync_results_tables(results_md, published["audit"], write=False)
    audit_script.sync_results_tables(results_md, published["audit"], write=True)
    assert results_md.read_text(encoding="utf-8") == text

    results_md.write_text(text.replace(audit_script.TABLES_START, ""), encoding="utf-8")
    with pytest.raises(audit_script.AuditFailureError, match="markers not found"):
        audit_script.sync_results_tables(results_md, published["audit"], write=True)


DELETE = object()
ZH_SCORES = ("fleurs_cross_rescore", "exp5c_raw")
EXP2_STRATA = ("ascend_strata", "exp2_all")
ZH_PAIRS = ("bootstrap_fleurs", "fleurs_zh_test")
ZH_COUNTS = ("suites", "fleurs_zh_test")


@pytest.mark.parametrize(
    ("target", "path", "value", "message"),
    [
        # Changed values
        ("audit", (*ZH_SCORES, "zh_cer_fixed_raw_pct"), 99.99, "zh_cer_fixed_raw_pct"),
        ("audit", (*ZH_SCORES, "zh_cer_format_neutral_pct"), 1.92, "zh_cer_format_neutral_pct"),
        ("audit", (*EXP2_STRATA, "strata", "code_switched", "latin_wer_pct"), 99.99, "latin_wer_pct"),
        ("audit", (*EXP2_STRATA, "strata", "code_switched", "latin_ref_tokens"), 944, "latin_ref_tokens"),
        ("audit", (*EXP2_STRATA, "num_samples"), 1196, "num_samples"),
        ("audit", ("alignment", "fleurs_ja_test", "num_samples"), 349, "num_samples"),
        ("audit", ("fleurs_references", "fleurs_zh_test", "unique_texts"), 350, "unique_texts"),
        ("audit", ("bootstrap_ascend", "exp0_qwen__vs__exp5c_raw", "all", "p_value"), 0.5, "p_value"),
        ("audit", (*ZH_PAIRS, "exp0_whisper__vs__exp2_all", "format_neutral", "ci95_diff_pct"), [-1.0, 0.5], "ci95"),
        ("audit", ("input_sha256", "exp0_whisper__ascend_test"), "deadbeef00000000", "input_sha256"),
        ("audit", ("num_bootstrap",), 1000, "num_bootstrap"),
        ("audit", ("opencc_active",), False, "opencc_active"),
        ("audit", ("format_neutral_spec_version",), 0, "format_neutral_spec_version"),
        # Missing values, models, comparisons, and sections
        ("audit", (*ZH_SCORES, "zh_cer_fixed_raw_pct"), DELETE, "missing keys"),
        ("audit", EXP2_STRATA, DELETE, "missing keys"),
        ("audit", ("bootstrap_ascend", "exp0_whisper__vs__exp2_all"), DELETE, "missing keys"),
        ("audit", (*ZH_PAIRS, "exp0_whisper__vs__exp2_all"), DELETE, "missing keys"),
        ("audit", (*ZH_PAIRS, "exp0_whisper__vs__exp2_all", "format_neutral"), DELETE, "missing keys"),
        ("audit", ("bootstrap_fleurs", "fleurs_en_test"), DELETE, "expected an object"),
        ("audit", ("whole_utterance_sensitivity",), DELETE, "missing keys"),
        # Values that the counts cannot support
        ("audit", ("bootstrap_ascend", "exp5c_raw__vs__exp9_fake"), {"all": {"p_value": 0.0004}}, "unexpected keys"),
        ("audit", (*ZH_PAIRS, "exp0_qwen__vs__exp9_fake"), {}, "unexpected keys"),
        ("audit", (*ZH_SCORES, "zh_cer_best_pct"), 1.0, "unexpected keys"),
        ("audit", ("fleurs_cross_rescore", "exp9_fake"), {}, "unexpected keys"),
        ("audit", ("verified_by",), "nobody", "unexpected keys"),
        # Changed counts
        ("counts", (*ZH_COUNTS, "tables", "fixed_old", "edits", "exp3_dora", 0, 0), 5000, "exp3_dora"),
        ("counts", (*ZH_COUNTS, "tables", "fixed_old", "edits", "exp3_dora", 0, 2), 50, "exp3_dora"),
        ("counts", (*ZH_COUNTS, "tables", "format_neutral", "edits", "exp5c_raw", 0, 2), 50, "zh_cer_format_neutral"),
        ("counts", (*ZH_COUNTS, "tables", "format_neutral"), DELETE, "missing keys"),
        ("counts", (*ZH_COUNTS, "tables", "fixed_raw", "ref_units"), [1], "expected 350 entries"),
        ("counts", ("suites", "ascend_test", "num_samples"), 1196, "num_samples"),
        ("counts", ("suites", "ascend_test", "reference", "script", 0), "latin_only", "ascend_strata"),
        ("counts", ("schema_version",), 2, "schema_version"),
    ],
)
def test_public_audit_rejects_changed_missing_and_injected_values(
    audit_script, published, target, path, value, message
):
    tampered = {**published, target: copy.deepcopy(published[target])}
    node = tampered[target]
    for key in path[:-1]:
        node = node[key]
    if value is DELETE:
        del node[path[-1]]
    else:
        assert path[-1] not in node if message == "unexpected keys" else node[path[-1]] != value
        node[path[-1]] = value
    with pytest.raises(audit_script.AuditFailureError, match=message):
        audit_script.verify_audit(tampered["audit"], tampered["counts"])


def test_audit_command_fails_on_a_tampered_file_and_protects_published_output(
    audit_script, published, tmp_path, monkeypatch, capsys
):
    (tmp_path / "docs").mkdir()
    for name in ("results.md", "public_utterance_counts.json.gz"):
        (tmp_path / "docs" / name).write_bytes((ROOT / "docs" / name).read_bytes())
    audit = copy.deepcopy(published["audit"])
    audit["ascend_strata"]["exp5c_raw"]["all_mer_pct"] = 1.0
    (tmp_path / "docs/audit_summary.json").write_text(json.dumps(audit), encoding="utf-8")

    def run(*argv: str) -> str:
        monkeypatch.setattr("sys.argv", ["verify_archived_results.py", "--root", str(tmp_path), *argv])
        with pytest.raises(SystemExit) as exit_info:
            audit_script.main()
        assert exit_info.value.code == 1
        captured = capsys.readouterr()
        assert "[VERIFIED]" not in captured.out
        return captured.err

    assert "all_mer_pct" in run("--verify-public")
    assert "non-default B or seed" in run("--bootstrap", "100")
    assert "together" in run("-o", "elsewhere.json")


def test_alignment_rejects_different_durations_and_swapped_recordings(audit_script):
    def rows(ids: tuple[str, str], duration: float = 1.0) -> list[dict[str, object]]:
        return [
            {"index": i, "sample_id": ids[i], "reference": text, "hypothesis": text, "duration": duration}
            for i, text in enumerate("ab")
        ]

    models = [("m1", "x"), ("m2", "y")]
    base = {suite: rows(("rec_a", "rec_b")) for suite in audit_script.SUITES}
    assert set(audit_script._validate_suite_alignment({"m1": base, "m2": base}, models)) == set(audit_script.SUITES)

    longer = {**base, "ascend_test": rows(("rec_a", "rec_b"), duration=2.0)}
    with pytest.raises(audit_script.AuditFailureError, match="duration mismatch"):
        audit_script._validate_suite_alignment({"m1": base, "m2": longer}, models)
    swapped = {**base, "fleurs_zh_test": rows(("rec_b", "rec_a"))}
    with pytest.raises(audit_script.AuditFailureError, match="sample_id mismatch"):
        audit_script._validate_suite_alignment({"m1": base, "m2": swapped}, models)


def test_bootstrap_from_counts_rejects_different_reference_lengths():
    with pytest.raises(ValueError, match="per-utterance reference units"):
        paired_bootstrap_from_counts([(1, 2), (0, 4)], [(1, 4), (0, 2)], num_bootstrap=50, seed=42)
