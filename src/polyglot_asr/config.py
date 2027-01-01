"""YAML configuration loading and validation with dot-path CLI override support."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

_TRAINING_KEYS = frozenset({
    "output_dir", "seed", "num_train_epochs", "max_steps",
    "per_device_train_batch_size", "per_device_eval_batch_size", "gradient_accumulation_steps",
    "learning_rate", "warmup_ratio", "lr_scheduler_type", "weight_decay",
    "bf16", "gradient_checkpointing",
    "eval_steps", "save_steps", "logging_steps", "save_total_limit", "report_to",
})
_PEFT_KEYS = frozenset({"method", "r", "lora_alpha", "lora_dropout", "target_modules", "use_dora"})
_DATA_KEYS = frozenset({
    "train_sources", "replay_ratio", "replay_sources", "strip_unk_labels",
    "eval_dataset", "eval_split", "max_eval_samples",
})
# Every key a trainer reads. Anything else in the file would silently have no effect.
_TRAIN_CONFIG_KEYS: dict[str, dict[str, frozenset[str]]] = {
    "whisper": {
        "model": frozenset({
            "base_model_id", "decoder_prefix", "freeze_feature_encoder",
            "apply_spec_augment", "mask_time_prob", "mask_feature_prob",
        }),
        "peft": _PEFT_KEYS | {"init_lora_weights"},
        "data": _DATA_KEYS | {"max_label_length"},
        "training": _TRAINING_KEYS | {"dataloader_num_workers"},
    },
    "qwen3_asr": {
        "model": frozenset({"base_model_id"}),
        "peft": _PEFT_KEYS,
        "data": _DATA_KEYS | {"eval_replay_sources", "manifest_dir"},
        "training": _TRAINING_KEYS | {"load_best_model_at_end", "early_stopping_patience"},
    },
}
_DATA_SOURCE_KEYS = {
    "train_sources": frozenset({"dataset", "split", "max_samples", "optional"}),
    "replay_sources": frozenset({"dataset", "split", "optional"}),
    "eval_replay_sources": frozenset({"dataset", "split", "max_samples", "optional"}),
}
_EVAL_MODEL_KEYS = {
    "whisper_hf": frozenset({"adapter_path", "dtype", "batch_size", "language", "max_new_tokens"}),
    "faster_whisper": frozenset({
        "beam_size", "temperature", "language", "vad_filter", "device", "compute_type",
    }),
    "mlx_whisper": frozenset({"temperature", "language"}),
    "qwen3_asr": frozenset({"adapter_path", "dtype", "batch_size"}),
}
_EVAL_SUITE_KEYS = frozenset({"name", "dataset", "split", "metric", "max_samples", "optional"})
SUITE_METRICS = ("mer", "cer", "wer")


def reject_unknown_keys(mapping: Mapping[str, Any], allowed: Iterable[str], where: str) -> None:
    """Raise ValueError when a mapping holds keys that nothing reads."""
    unknown = sorted(str(key) for key in set(mapping) - set(allowed))
    if unknown:
        raise ValueError(f"{where} has keys with no effect: {unknown}. Allowed keys: {sorted(allowed)}")


def validate_train_config(cfg: Mapping[str, Any], trainer: str) -> None:
    """Check a training config for the ``whisper`` or ``qwen3_asr`` trainer."""
    sections = _TRAIN_CONFIG_KEYS[trainer]
    reject_unknown_keys(cfg, {"experiment_name", "description", *sections}, "Training config")
    for name, allowed in sections.items():
        if not cfg.get(name):
            raise ValueError(f"Training config needs a '{name}' section")
        reject_unknown_keys(cfg[name], allowed, f"Section '{name}' ({trainer} trainer)")
    for list_name, allowed in _DATA_SOURCE_KEYS.items():
        for entry in cfg["data"].get(list_name) or []:
            reject_unknown_keys(entry, allowed, f"data.{list_name} entry '{entry.get('dataset')}'")

    peft_cfg = cfg["peft"]
    if str(peft_cfg.get("init_lora_weights", True)).lower().startswith("pissa"):
        effective = "pissa"
    else:
        effective = "dora" if peft_cfg.get("use_dora") else "lora"
    if peft_cfg.get("method", effective) != effective:
        raise ValueError(f"peft.method is '{peft_cfg['method']}', but the other peft keys select '{effective}'")


def validate_eval_config(cfg: Mapping[str, Any]) -> None:
    """Check an evaluation config: known keys, known backends, known headline metrics."""
    reject_unknown_keys(
        cfg,
        {"experiment_name", "description", "models", "eval_suites", "output_dir", "normalizer"},
        "Evaluation config",
    )
    for model in cfg.get("models") or []:
        backend = model.get("backend", "whisper_hf")
        if backend not in _EVAL_MODEL_KEYS:
            raise ValueError(f"Unsupported backend: {backend!r}. Expected one of {sorted(_EVAL_MODEL_KEYS)}")
        reject_unknown_keys(
            model,
            {"name", "backend", "model_id"} | _EVAL_MODEL_KEYS[backend],
            f"Model '{model.get('name')}' ({backend})",
        )
    for suite in cfg.get("eval_suites") or []:
        reject_unknown_keys(suite, _EVAL_SUITE_KEYS, f"Suite '{suite.get('name')}'")
        if suite.get("metric", "mer") not in SUITE_METRICS:
            raise ValueError(f"Suite '{suite.get('name')}' has metric {suite['metric']!r}; use one of {SUITE_METRICS}")
    reject_unknown_keys(
        cfg.get("normalizer") or {}, {"convert_t2s", "lowercase", "strip_punctuation"}, "Section 'normalizer'"
    )


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a Python dictionary."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Config file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping at root of {file_path}, got {type(data).__name__}")
    return data


def _coerce_value(raw: str) -> Any:
    """Coerce a CLI override string using YAML scalar parsing (plus YAML 1.2 scientific floats)."""
    parsed = yaml.safe_load(raw)
    if isinstance(parsed, str):
        try:
            # PyYAML (YAML 1.1) treats '5e-5' (without decimal point) as a string
            if any(c in raw for c in ("e", "E")) and not raw.startswith(("'", '"')):
                return float(raw)
        except ValueError:
            pass
    return parsed


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply dot-separated key=value overrides to a nested config dict in place."""
    if not overrides:
        return config
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be in 'key.subkey=value' format, got: {item!r}")
        key_path, raw_val = item.split("=", 1)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Invalid override key path: {key_path!r}")
        cursor = config
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = _coerce_value(raw_val)
    return config


def resolve_datasets_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load configs/datasets.yaml relative to project root or explicit path."""
    if config_path is not None:
        return load_yaml(config_path)
    # Search upward from this module to find configs/datasets.yaml
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        candidate = parent / "configs" / "datasets.yaml"
        if candidate.exists():
            return load_yaml(candidate)
    cwd_candidate = Path.cwd() / "configs" / "datasets.yaml"
    if cwd_candidate.exists():
        return load_yaml(cwd_candidate)
    raise FileNotFoundError("Could not locate configs/datasets.yaml")
