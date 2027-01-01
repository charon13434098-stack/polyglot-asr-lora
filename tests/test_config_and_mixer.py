import json
import math
from pathlib import Path

import pytest
import yaml

from polyglot_asr.config import (
    apply_overrides,
    load_yaml,
    resolve_datasets_config,
    validate_eval_config,
    validate_train_config,
)
from polyglot_asr.data.loaders import get_dataset_spec
from polyglot_asr.data.mixer import compute_replay_sample_counts

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
TRAIN_CONFIGS = sorted(CONFIGS.glob("exp[1-9]*.yaml"))


def _trainer(cfg):
    return "whisper" if "whisper" in cfg["model"]["base_model_id"] else "qwen3_asr"


def test_all_yaml_configs_load_cleanly():
    cfg_dir = ROOT / "configs"
    yaml_files = sorted(cfg_dir.glob("*.yaml"))
    assert len(yaml_files) >= 6
    for path in yaml_files:
        data = load_yaml(path)
        assert isinstance(data, dict) and data

    ds_cfg = resolve_datasets_config()
    for required in ("ascend", "switchlingua_jpn", "fleurs_zh", "fleurs_ja", "fleurs_en"):
        assert required in ds_cfg["datasets"]
    assert ds_cfg["datasets"]["fleurs_zh"]["config"] == "cmn_hans_cn"
    # The default FLEURS entries read raw_transcription. The other column spaces out Chinese characters.
    for fleurs_key in ("fleurs_zh", "fleurs_ja", "fleurs_en"):
        assert ds_cfg["datasets"][fleurs_key]["text_column"] == "raw_transcription"


@pytest.mark.parametrize("path", TRAIN_CONFIGS, ids=lambda p: p.stem)
def test_every_training_config_holds_only_keys_its_trainer_reads(path):
    cfg = load_yaml(path)
    validate_train_config(cfg, _trainer(cfg))
    datasets_cfg = resolve_datasets_config()
    sources = [cfg["data"]["eval_dataset"]] + [
        entry["dataset"]
        for key in ("train_sources", "replay_sources", "eval_replay_sources")
        for entry in cfg["data"].get(key) or []
    ]
    for name in sources:
        get_dataset_spec(name, datasets_cfg)


@pytest.mark.parametrize(
    ("config", "override", "message"),
    [
        ("exp1_whisper_lora_attn", "model.dtype=bf16", "no effect.*dtype"),
        ("exp5b_qwen3_asr_lora_reg", "peft.init_lora_weights=true", "no effect.*init_lora_weights"),
        ("exp5b_qwen3_asr_lora_reg", "training.lr=1e-4", "no effect.*lr"),
        ("exp3_whisper_dora_replay", "peft.use_dora=false", "select 'lora'"),
        ("exp4_whisper_pissa_replay", "peft.init_lora_weights=true", "select 'lora'"),
    ],
)
def test_training_keys_that_do_nothing_or_contradict_are_rejected(config, override, message):
    cfg = load_yaml(CONFIGS / f"{config}.yaml")
    validate_train_config(cfg, _trainer(cfg))
    apply_overrides(cfg, [override])
    with pytest.raises(ValueError, match=message):
        validate_train_config(cfg, _trainer(cfg))


def test_training_source_with_an_ignored_weight_is_rejected():
    cfg = load_yaml(CONFIGS / "exp2_whisper_lora_all.yaml")
    cfg["data"]["replay_sources"][0]["weight"] = 1.0
    with pytest.raises(ValueError, match="data.replay_sources entry 'fleurs_zh_spaced'.*weight"):
        validate_train_config(cfg, "whisper")
    del cfg["peft"]
    with pytest.raises(ValueError, match="needs a 'peft' section"):
        validate_train_config(cfg, "whisper")


@pytest.mark.parametrize(
    ("section", "change", "message"),
    [
        ("models", {"backend": "whisperx"}, "Unsupported backend"),
        ("models", {"beam_size": 5}, "no effect.*beam_size"),
        ("eval_suites", {"metric": "ser"}, "metric 'ser'"),
        ("eval_suites", {"limit": 5}, "no effect.*limit"),
    ],
)
def test_eval_config_rejects_unknown_backend_metric_and_keys(section, change, message):
    cfg = load_yaml(CONFIGS / "exp0_baseline.yaml")
    validate_eval_config(cfg)
    cfg[section][0].update(change)
    with pytest.raises(ValueError, match=message):
        validate_eval_config(cfg)


def test_spaced_fleurs_entries_keep_the_label_column_of_the_archived_runs():
    entries = resolve_datasets_config()["datasets"]
    for language in ("zh", "ja", "en"):
        raw, spaced = entries[f"fleurs_{language}"], entries[f"fleurs_{language}_spaced"]
        assert {**raw, "text_column": "transcription"} == spaced

    replay = {
        path.stem.split("_")[0]: {e["dataset"] for e in load_yaml(path)["data"]["replay_sources"]}
        for path in TRAIN_CONFIGS
    }
    raw_names = {"fleurs_zh", "fleurs_ja", "fleurs_en"}
    spaced_names = {f"{name}_spaced" for name in raw_names}
    assert replay == {
        "exp1": set(),
        **dict.fromkeys(("exp2", "exp3", "exp4", "exp5", "exp5b"), spaced_names),
        "exp5c": raw_names,
    }


def test_recipes_pin_the_behaviour_of_the_archived_runs_where_defaults_have_changed():
    recipes = {path.stem.split("_")[0]: load_yaml(path) for path in TRAIN_CONFIGS}
    for name, cfg in recipes.items():
        assert cfg["data"]["strip_unk_labels"] is False, name
    for name in ("exp1", "exp2", "exp3", "exp4"):
        assert recipes[name]["model"]["decoder_prefix"] == "sot_notimestamps", name
    assert recipes["exp5"]["training"]["load_best_model_at_end"] is False


def test_exp5c_differs_from_exp5b_only_in_the_fleurs_text_column():
    exp5b = (CONFIGS / "exp5b_qwen3_asr_lora_reg.yaml").read_text(encoding="utf-8")
    as_raw = yaml.safe_load(exp5b.replace("_spaced", ""))
    exp5c = load_yaml(CONFIGS / "exp5c_qwen3_asr_lora_raw.yaml")
    for cfg in (as_raw, exp5c):
        for section, key in ((cfg, "experiment_name"), (cfg, "description"),
                             (cfg["data"], "manifest_dir"), (cfg["training"], "output_dir")):
            del section[key]
    assert as_raw == exp5c


def test_exp5c_config_agrees_with_the_record_of_its_training_run():
    cfg = load_yaml(CONFIGS / "exp5c_qwen3_asr_lora_raw.yaml")
    record = json.loads((ROOT / "docs/provenance/exp5c_training_record.json").read_text(encoding="utf-8"))
    recorded, training = record["recorded"], cfg["training"]
    assert ROOT / record["config"] == CONFIGS / f"{cfg['experiment_name']}.yaml"
    for key in ("r", "lora_alpha", "lora_dropout", "use_dora"):
        assert recorded["adapter"][key] == cfg["peft"][key]
    assert recorded["adapter"]["target_modules"] == sorted(cfg["peft"]["target_modules"])
    assert recorded["output_dir"] == training["output_dir"]
    for key, value in recorded["trainer"].items():
        if key != "max_steps":
            assert training[key] == value, key

    rate = record["derived"]["learning_rate"]
    assert (rate["peak"], rate["schedule"]) == (training["learning_rate"], training["lr_scheduler_type"])
    assert rate["warmup_steps"] == math.ceil(training["warmup_ratio"] * recorded["trainer"]["max_steps"])
    assert record["derived"]["gradient_accumulation_steps"]["value"] == training["gradient_accumulation_steps"]

    samples = recorded["train_samples"]
    targets = compute_replay_sample_counts(samples["ascend"], cfg["data"]["replay_ratio"], 3)
    assert targets == [recorded["replay_targets"][name] for name in ("fleurs_zh", "fleurs_ja", "fleurs_en")]
    for entry in cfg["data"]["eval_replay_sources"]:
        assert recorded["validation_samples"][entry["dataset"]] == entry["max_samples"]


def test_apply_overrides_nested_types():
    cfg = {"training": {"learning_rate": 1e-4, "bf16": True}}
    apply_overrides(cfg, ["training.learning_rate=5e-5", "training.bf16=false", "extra.tag=v2"])
    assert cfg["training"]["learning_rate"] == pytest.approx(5e-5)
    assert cfg["training"]["bf16"] is False
    assert cfg["extra"]["tag"] == "v2"


def test_compute_replay_sample_counts_achieves_target_ratio():
    # 8500 primary with 0.15 replay ratio -> 1500 replay -> 500 per each of 3 languages
    counts = compute_replay_sample_counts(primary_count=8500, replay_ratio=0.15, num_replay_sources=3)
    assert counts == [500, 500, 500]
    assert sum(counts) / (8500 + sum(counts)) == pytest.approx(0.15)


def test_colab_notebooks_are_valid_nbformat_json():
    nb_dir = ROOT / "notebooks"
    notebooks = sorted(nb_dir.glob("*.ipynb"))
    assert len(notebooks) == 3
    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 4
