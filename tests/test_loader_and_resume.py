import json
from pathlib import Path

import pytest

from polyglot_asr.data.loaders import extract_duration_without_decoding
from polyglot_asr.eval import runner
from polyglot_asr.train.qwen3_asr_lora import Qwen3ASRLoRACollator, format_qwen3_target


def test_format_qwen3_target_protocol():
    assert format_qwen3_target("我喜欢 Python", "ascend") == "language Chinese<asr_text>我喜欢 Python"
    assert format_qwen3_target("テストです", "fleurs_ja") == "language Japanese<asr_text>テストです"
    assert format_qwen3_target("hello world", "fleurs_en") == "language English<asr_text>hello world"
    assert format_qwen3_target("language Chinese<asr_text>已格式化", "ascend") == "language Chinese<asr_text>已格式化"


def test_qwen3_collator_keeps_target_tokens_even_when_chat_template_drops_assistant():
    class FakeTokenizer:
        pad_token_id = 0
        eos_token = "<|im_end|>"
        padding_side = "left"

        def get_vocab(self):
            return {"<|im_end|>": 99}

        def decode(self, ids, skip_special_tokens=False):
            return f"decoded({len(ids)})"

    class FakeProcessor:
        tokenizer = FakeTokenizer()

        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False):
            # Intentionally mimics Qwen3-ASR's inference-only template that ignores assistant msgs
            return "<|im_start|>user\n<|audio_pad|><|im_end|>\n<|im_start|>assistant\n"

    collator = Qwen3ASRLoRACollator(processor=FakeProcessor())
    prompt_str, full_str = collator._build_prompt_and_full("language Chinese<asr_text>测试 Python")
    assert full_str.startswith(prompt_str)
    assert full_str.endswith("language Chinese<asr_text>测试 Python<|im_end|>")
    assert len(full_str) > len(prompt_str)


def test_extract_duration_prefers_metadata_without_decoding():
    assert extract_duration_without_decoding({"duration": 3.25}) == pytest.approx(3.25)
    assert extract_duration_without_decoding({"num_samples": 32000}, default_sr=16000) == pytest.approx(2.0)
    assert extract_duration_without_decoding(
        {"audio": {"array": [0.0] * 16000, "sampling_rate": 16000}}
    ) == pytest.approx(1.0)


def test_eval_runner_reuses_model_and_auto_resumes(tmp_path: Path, monkeypatch):
    created_backends = []
    closed_backends = []
    transcribe_calls = []

    class FakeDataset(list):
        def __getitem__(self, key):
            if key == "text":
                return [row["text"] for row in self]
            if key == "duration":
                return [row["duration"] for row in self]
            return super().__getitem__(key)

    class FakeBackend:
        def __init__(self, model_cfg):
            self.name = model_cfg["name"]
            created_backends.append(self.name)

        def transcribe(self, dataset, suite_name: str):
            transcribe_calls.append((self.name, suite_name))
            return [row["text"] for row in dataset], 0.1

        def close(self):
            closed_backends.append(self.name)

    def fake_load_asr_split(dataset_name, split="test", **kwargs):
        return FakeDataset(
            [
                {"text": "我喜欢 Python", "duration": 2.0, "audio": {"array": [], "sampling_rate": 16000}},
                {"text": "今天 remote work", "duration": 2.0, "audio": {"array": [], "sampling_rate": 16000}},
            ]
        )

    monkeypatch.setattr(runner, "_create_backend", FakeBackend)
    monkeypatch.setattr(runner, "load_asr_split", fake_load_asr_split)

    out_dir = tmp_path / "exp0"
    cfg = {
        "experiment_name": "exp0_test",
        "output_dir": str(out_dir),
        "models": [{"name": "m1", "backend": "whisper_hf", "model_id": "dummy"}],
        "eval_suites": [
            {"name": "ascend_test", "dataset": "ascend", "split": "test"},
            {"name": "fleurs_zh_test", "dataset": "fleurs_zh", "split": "test"},
        ],
        "normalizer": {"convert_t2s": False},
    }

    # First run: backend loaded ONCE for 2 suites, then closed
    summary = runner.run_eval_config(cfg, resume=True)
    assert created_backends == ["m1"]
    assert closed_backends == ["m1"]
    assert transcribe_calls == [("m1", "ascend_test"), ("m1", "fleurs_zh_test")]
    assert summary["results"]["m1"]["ascend_test"]["mer_pct"] == 0.0
    assert (out_dir / "eval_summary.json").exists()
    assert (out_dir / "predictions" / "m1__ascend_test.jsonl").exists()

    # Second run with resume=True: zero new model loads or transcriptions
    created_backends.clear()
    transcribe_calls.clear()
    summary2 = runner.run_eval_config(cfg, resume=True)
    assert created_backends == []
    assert transcribe_calls == []
    assert (
        json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))[
            "results"
        ]
        == summary2["results"]
    )


def test_runner_round_trips_duration_at_blowup_threshold(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from polyglot_asr.eval.error_analysis import analyze_predictions, load_predictions

    text = " ".join(f"word{i}" for i in range(24))
    backend = Mock()
    backend.transcribe.return_value = ([text], 0.1)
    monkeypatch.setattr(runner, "_create_backend", lambda cfg: backend)
    monkeypatch.setattr(
        runner,
        "load_asr_split",
        lambda **kw: {"text": [text], "duration": [1.9999]},
    )
    cfg = {
        "output_dir": str(tmp_path),
        "models": [{"name": "mock"}],
        "eval_suites": [{"name": "test", "dataset": "fixture"}],
        "normalizer": {
            "lowercase": False,
            "strip_punctuation": False,
            "convert_t2s": False,
        },
    }
    summary = runner.run_eval_config(cfg, datasets_cfg={"mock": True})
    assert summary["normalizer"] == cfg["normalizer"]
    rows = load_predictions(tmp_path / "predictions/mock__test.jsonl")
    assert rows[0]["duration"] == 1.9999
    flags = analyze_predictions(rows)["utterances"][0]["A"]["flags"]
    assert "length_blowup" not in flags
    assert summary["results"]["mock"]["test"]["hallucination_rate"] == 0


def test_qwen3_eval_dataset_mixes_validation_replay_sources(monkeypatch):
    import sys
    import types

    from polyglot_asr.train import qwen3_asr_lora

    calls = []

    def fake_load(dataset_name, split="validation", max_samples=None, **kwargs):
        calls.append((dataset_name, split, max_samples))
        n = max_samples or 4
        return [{"text": f"{dataset_name}_{i}", "source": dataset_name} for i in range(n)]

    fake_datasets_mod = types.SimpleNamespace(
        concatenate_datasets=lambda parts: [row for part in parts for row in part]
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)
    monkeypatch.setattr(qwen3_asr_lora, "load_asr_split", fake_load)

    data_cfg = {
        "eval_dataset": "ascend",
        "eval_split": "validation",
        "max_eval_samples": 10,
        "eval_replay_sources": [
            {"dataset": "fleurs_zh", "split": "validation", "max_samples": 3},
            {"dataset": "fleurs_ja", "split": "validation", "max_samples": 3},
        ],
    }

    ds = qwen3_asr_lora._load_qwen3_eval_dataset(data_cfg, seed=42, smoke_test=False)
    assert len(ds) == 16
    assert calls == [
        ("ascend", "validation", 10),
        ("fleurs_zh", "validation", 3),
        ("fleurs_ja", "validation", 3),
    ]

    calls.clear()
    ds_smoke = qwen3_asr_lora._load_qwen3_eval_dataset(data_cfg, seed=42, smoke_test=True)
    assert len(ds_smoke) == 32 + 8 + 8
    assert calls == [
        ("ascend", "validation", 32),
        ("fleurs_zh", "validation", 8),
        ("fleurs_ja", "validation", 8),
    ]


def test_exp5b_regularized_config_uses_validation_only_and_early_stopping():
    from polyglot_asr.config import load_yaml

    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml(root / "configs" / "exp5b_qwen3_asr_lora_reg.yaml")
    assert cfg["peft"]["r"] == 16
    assert cfg["data"]["replay_ratio"] == pytest.approx(0.25)
    assert cfg["training"]["learning_rate"] == pytest.approx(2e-5)
    assert cfg["training"]["load_best_model_at_end"] is True
    assert cfg["training"]["early_stopping_patience"] == 3
    for src in cfg["data"]["eval_replay_sources"]:
        assert src["split"] == "validation"
