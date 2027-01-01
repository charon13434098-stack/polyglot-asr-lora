"""Write ``train_summary.json``: what a training run used and where it ended."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from polyglot_asr.provenance import environment_record


def write_train_summary(
    output_dir: Path,
    *,
    cfg: dict[str, Any],
    seed: int,
    smoke_test: bool,
    resume_from_checkpoint: str | None,
    train_data: dict[str, Any],
    eval_data: dict[str, Any],
    state: Any,
    metrics: dict[str, Any],
    details: dict[str, Any],
) -> Path:
    """Save data composition, seed, resolved config, and environment next to the final metrics.

    After a resume the Trainer restarts its clock and its loss sum but still divides by all global
    steps, so ``train_runtime_sec`` and ``train_loss`` do not describe the whole run. The field
    ``train_metrics_scope`` says which case applies.
    """
    resumed = str(resume_from_checkpoint) if resume_from_checkpoint else None
    summary = {
        "experiment_name": cfg.get("experiment_name"),
        "smoke_test": smoke_test,
        "seed": seed,
        "resumed_from_checkpoint": resumed,
        "global_step": state.global_step,
        "max_steps": state.max_steps,
        "train_runtime_sec": round(metrics.get("train_runtime", 0.0), 2),
        "train_loss": metrics.get("train_loss"),
        "train_metrics_scope": "since_resume" if resumed else "full_run",
        **details,
        "train_data": train_data,
        "eval_data": eval_data,
        "config": {name: cfg.get(name) for name in ("model", "peft", "data", "training")},
        "environment": environment_record(),
    }
    path = output_dir / "train_summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
