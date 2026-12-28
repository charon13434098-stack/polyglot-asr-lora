import json
from pathlib import Path

import pytest

from polyglot_asr.config import apply_overrides, load_yaml, resolve_datasets_config
from polyglot_asr.data.mixer import compute_replay_sample_counts

ROOT = Path(__file__).resolve().parents[1]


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
    # Guard against FLEURS `transcription` character-spacing bug that shatters CJK BPE priors
    for fleurs_key in ("fleurs_zh", "fleurs_ja", "fleurs_en"):
        assert ds_cfg["datasets"][fleurs_key]["text_column"] == "raw_transcription"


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
