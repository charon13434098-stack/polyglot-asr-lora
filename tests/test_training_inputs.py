"""What the trainers feed the model and what they write down about it."""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from fakes import FakeTable, concatenate_tables

from polyglot_asr.config import apply_overrides, load_yaml
from polyglot_asr.data import mixer
from polyglot_asr.data.languages import utterance_language
from polyglot_asr.train import qwen3_asr_lora, whisper_peft
from polyglot_asr.train.summary import write_train_summary

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    ("source", "text", "expected"),
    [
        ("ascend", "我喜欢 Python", "zh"),
        ("ascend", "I like it", "en"),
        ("ascend", "123", "zh"),
        ("switchlingua_jpn", "これは test です", "ja"),
        ("switchlingua_jpn", "see you", "en"),
        ("fleurs_zh", "NBA", "zh"),
        ("fleurs_ja_spaced", "東京", "ja"),
        ("fleurs_en_spaced", "hello", "en"),
    ],
)
def test_utterance_language_follows_the_corpus_and_the_script(source, text, expected):
    assert utterance_language(source, text) == expected


def test_utterance_language_rejects_an_unknown_dataset():
    with pytest.raises(ValueError, match="No language is defined for dataset 'aishell'"):
        utterance_language("aishell", "你好")


class FakeWhisperTokenizer:
    """Keeps text as one token behind the prefix that ``set_prefix_tokens`` selects."""

    def __init__(self):
        self.prefix = ["<sot>", "<notimestamps>"]

    def set_prefix_tokens(self, *, language, task, predict_timestamps):
        assert not predict_timestamps
        self.prefix = ["<sot>", f"<{language}>", f"<{task}>", "<notimestamps>"]

    def __call__(self, text, *, truncation, max_length):
        assert truncation
        if isinstance(text, list):
            return SimpleNamespace(input_ids=[[*self.prefix, t][:max_length] for t in text])
        return SimpleNamespace(input_ids=[*self.prefix, text][:max_length])

    def convert_ids_to_tokens(self, ids):
        return list(ids)


def test_whisper_labels_carry_the_language_of_each_utterance():
    texts, sources = ["我喜欢 Python", "I like it", "東京"], ["ascend", "ascend", "fleurs_ja"]
    assert whisper_peft.encode_labels(FakeWhisperTokenizer(), texts, sources, "language_task", 16) == [
        ["<sot>", "<zh>", "<transcribe>", "<notimestamps>", "我喜欢 Python"],
        ["<sot>", "<en>", "<transcribe>", "<notimestamps>", "I like it"],
        ["<sot>", "<ja>", "<transcribe>", "<notimestamps>", "東京"],
    ]
    assert whisper_peft.encode_labels(FakeWhisperTokenizer(), texts, sources, "sot_notimestamps", 16) == [
        ["<sot>", "<notimestamps>", text] for text in texts
    ]
    with pytest.raises(ValueError, match="Unknown decoder_prefix 'zh'"):
        whisper_peft.encode_labels(FakeWhisperTokenizer(), texts, sources, "zh", 16)


def _fake_split(dataset_name, split="train", max_samples=None, optional=False, **_kwargs):
    """ASCEND rows last 3 s and FLEURS rows 12 s; the gated corpus is unavailable."""
    if dataset_name.startswith("switchlingua"):
        if not optional:
            raise OSError(f"{dataset_name} is gated")
        return None
    seconds = 12.0 if dataset_name.startswith("fleurs") else 3.0
    row = {"audio": {"array": [0.0]}, "text": "我喜欢 Python", "duration": seconds, "source": dataset_name}
    return FakeTable([row] * (max_samples or 80))


@pytest.fixture
def fake_data(monkeypatch):
    datasets = ModuleType("datasets")
    datasets.concatenate_datasets = concatenate_tables
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    for module in (mixer, whisper_peft, qwen3_asr_lora):
        monkeypatch.setattr(module, "load_asr_split", _fake_split)


def test_replay_source_must_load_unless_marked_optional(fake_data, caplog):
    data_cfg = {
        "train_sources": [{"dataset": "ascend"}],
        "replay_ratio": 0.2,
        "replay_sources": [{"dataset": "fleurs_zh"}, {"dataset": "switchlingua_jpn"}],
    }
    with pytest.raises(OSError, match="switchlingua_jpn is gated"):
        mixer.build_mixed_train_dataset(data_cfg)

    data_cfg["replay_sources"][1]["optional"] = True
    with caplog.at_level("WARNING"):
        assert len(mixer.build_mixed_train_dataset(data_cfg)) == 80 + 10
    assert "Replay share is 11.11%, not the configured 20.00%" in caplog.text

    data_cfg["train_sources"] = [{"dataset": "switchlingua_zho", "optional": True}]
    with pytest.raises(RuntimeError, match="No primary training datasets"):
        mixer.build_mixed_train_dataset(data_cfg)


def test_source_summary_reports_replay_by_utterances_and_by_audio(fake_data):
    table = concatenate_tables([_fake_split("ascend"), _fake_split("fleurs_zh_spaced", max_samples=20)])
    summary = mixer.summarize_sources(table, replay_sources=["fleurs_zh_spaced"])
    assert (summary["num_samples"], summary["duration_sec"]) == (100, 480.0)
    assert (summary["replay_samples_share_pct"], summary["replay_duration_share_pct"]) == (20.0, 50.0)
    assert summary["sources"]["fleurs_zh_spaced"] == {
        "num_samples": 20,
        "samples_share_pct": 20.0,
        "duration_sec": 240.0,
        "duration_share_pct": 50.0,
        "hf_id": "google/fleurs",
        "hf_config": "cmn_hans_cn",
        "hf_revision": None,
        "text_column": "transcription",
    }
    assert "replay_samples_share_pct" not in mixer.summarize_sources(table)


def test_train_summary_says_which_steps_its_loss_and_runtime_cover(tmp_path):
    def write(resume_from_checkpoint):
        path = write_train_summary(
            tmp_path,
            cfg={"experiment_name": "exp", "model": {"base_model_id": "m"}, "training": {"seed": 7}},
            seed=7,
            smoke_test=False,
            resume_from_checkpoint=resume_from_checkpoint,
            train_data={"num_samples": 3},
            eval_data={"num_samples": 1},
            state=SimpleNamespace(global_step=796, max_steps=796),
            metrics={"train_runtime": 12.345, "train_loss": 0.5},
            details={"best_model_checkpoint": "checkpoint-600"},
        )
        return json.loads(path.read_text(encoding="utf-8"))

    full = write(None)
    assert (full["train_metrics_scope"], full["resumed_from_checkpoint"]) == ("full_run", None)
    assert (full["seed"], full["train_data"], full["best_model_checkpoint"]) == (
        7,
        {"num_samples": 3},
        "checkpoint-600",
    )
    assert full["config"]["training"] == {"seed": 7}
    assert full["environment"]["libraries"]
    resumed = write("checkpoint-600")
    assert (resumed["train_metrics_scope"], resumed["resumed_from_checkpoint"]) == (
        "since_resume",
        "checkpoint-600",
    )


class FakeModel:
    """Enough of a model for the trainers to configure, wrap, and save."""

    def __init__(self):
        conv = SimpleNamespace(parameters=list, register_forward_hook=lambda _hook: None)
        self.model = SimpleNamespace(encoder=SimpleNamespace(conv1=conv, conv2=conv))
        self.config = SimpleNamespace(decoder_start_token_id=0)
        self.generation_config = SimpleNamespace()

    def print_trainable_parameters(self):
        pass

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)


@pytest.fixture
def training_calls(monkeypatch, fake_data):
    """Replace transformers and peft, and return the order in which the trainers call them."""
    pytest.importorskip("torch")
    calls = []

    class FakeTrainer:
        def __init__(self, *, model, args, train_dataset, **_kwargs):
            calls.append(("Trainer", args))
            self.model = model
            self.train_dataset = train_dataset
            self.state = SimpleNamespace(
                global_step=10, max_steps=10, best_model_checkpoint="checkpoint-5", best_metric=12.5
            )

        def train(self, resume_from_checkpoint=None):
            calls.append(("train", len(self.train_dataset)))
            return SimpleNamespace(metrics={"train_runtime": 1.0, "train_loss": 0.5})

    def get_peft_model(model, config):
        calls.append(("get_peft_model", config))
        return model

    processor = SimpleNamespace(
        tokenizer=FakeWhisperTokenizer(),
        feature_extractor=None,
        save_pretrained=lambda _path: calls.append(("processor", processor.tokenizer.prefix)),
    )
    transformers, peft = ModuleType("transformers"), ModuleType("peft")
    transformers.Trainer = transformers.Seq2SeqTrainer = FakeTrainer
    transformers.TrainingArguments = transformers.Seq2SeqTrainingArguments = SimpleNamespace
    transformers.EarlyStoppingCallback = SimpleNamespace
    transformers.WhisperProcessor = SimpleNamespace(from_pretrained=lambda *_a, **_k: processor)
    transformers.WhisperForConditionalGeneration = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: FakeModel()
    )
    transformers.set_seed = lambda seed: calls.append(("set_seed", seed))
    peft.LoraConfig = SimpleNamespace
    peft.get_peft_model = get_peft_model
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setattr(
        qwen3_asr_lora,
        "_load_qwen3_model_and_processor",
        lambda _model_id, dtype: (SimpleNamespace(thinker=FakeModel()), SimpleNamespace(), "stub"),
    )
    return calls


@pytest.mark.parametrize(
    ("config", "train", "text_column", "replay_count"),
    [
        ("exp2_whisper_lora_all", whisper_peft.train_whisper_peft, "transcription", 14),
        ("exp5c_qwen3_asr_lora_raw", qwen3_asr_lora.train_qwen3_asr_lora, "raw_transcription", 27),
    ],
)
def test_trainers_seed_the_adapter_and_record_their_data(
    config, train, text_column, replay_count, training_calls, tmp_path
):
    cfg = load_yaml(CONFIGS / f"{config}.yaml")
    apply_overrides(cfg, [f"training.output_dir={tmp_path / 'run'}", "training.seed=7"])
    train(cfg)

    names = [name for name, _ in training_calls]
    assert names.index("set_seed") < names.index("get_peft_model") < names.index("Trainer")
    values = dict(training_calls)
    assert (values["set_seed"], values["Trainer"].seed) == (7, 7)
    assert values["train"] == 80 + replay_count

    summary = json.loads((tmp_path / "run" / "train_summary.json").read_text(encoding="utf-8"))
    assert (summary["seed"], summary["train_metrics_scope"]) == (7, "full_run")
    sources = summary["train_data"]["sources"]
    assert sources["ascend"]["num_samples"] == 80
    replay = {name: source for name, source in sources.items() if name != "ascend"}
    assert sum(source["num_samples"] for source in replay.values()) == replay_count
    assert {source["text_column"] for source in replay.values()} == {text_column}
    assert set(replay) == {spec["dataset"] for spec in cfg["data"]["replay_sources"]}


@pytest.mark.parametrize(
    ("decoder_prefix", "expected"),
    [
        ("sot_notimestamps", ["<sot>", "<notimestamps>", "test"]),
        (None, ["<sot>", "<en>", "<transcribe>", "<notimestamps>", "test"]),
    ],
)
def test_whisper_trainer_records_its_decoder_prefix(decoder_prefix, expected, training_calls, tmp_path):
    cfg = load_yaml(CONFIGS / "exp2_whisper_lora_all.yaml")
    cfg["training"]["output_dir"] = str(tmp_path / "run")
    del cfg["model"]["decoder_prefix"]
    if decoder_prefix:
        cfg["model"]["decoder_prefix"] = decoder_prefix
    whisper_peft.train_whisper_peft(cfg)

    summary = json.loads((tmp_path / "run" / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["decoder_prefix"] == (decoder_prefix or "language_task")
    assert summary["label_example"] == expected
    assert dict(training_calls)["processor"] == ["<sot>", "<notimestamps>"], "the saved tokenizer was modified"

    cfg["model"]["decoder_prefix"] = "zh"
    with pytest.raises(ValueError, match="Unknown decoder_prefix 'zh'"):
        whisper_peft.train_whisper_peft(cfg)
