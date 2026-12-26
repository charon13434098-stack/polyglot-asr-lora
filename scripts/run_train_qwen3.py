#!/usr/bin/env python3
"""Train Qwen3-ASR-0.6B with LoRA or export JSONL manifests."""

from __future__ import annotations

import argparse
import logging

from polyglot_asr.config import apply_overrides, load_yaml
from polyglot_asr.train.qwen3_asr_lora import train_qwen3_asr_lora


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen3-ASR-0.6B LoRA on code-switching ASR.")
    parser.add_argument("--config", required=True, help="Path to Qwen3-ASR training YAML config.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 10-step sanity check.")
    parser.add_argument("--resume", default=None, help="Checkpoint directory to resume from.")
    parser.add_argument(
        "--export-manifests-only",
        action="store_true",
        help="Only export WAV + JSONL manifests (compatible with official QwenLM/Qwen3-ASR finetuning).",
    )
    parser.add_argument("--override", action="append", default=[], help="Dot-path config override.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = apply_overrides(load_yaml(args.config), args.override)
    train_qwen3_asr_lora(
        cfg,
        smoke_test=args.smoke_test,
        resume_from_checkpoint=args.resume,
        export_manifests_only=args.export_manifests_only,
    )


if __name__ == "__main__":
    main()
