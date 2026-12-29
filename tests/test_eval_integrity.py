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
