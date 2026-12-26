#!/usr/bin/env python3
"""Train Whisper-large-v3-turbo with LoRA / DoRA / PiSSA."""

from __future__ import annotations

import argparse
import logging

from polyglot_asr.config import apply_overrides, load_yaml
from polyglot_asr.train.whisper_peft import train_whisper_peft


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Whisper PEFT adapter for code-switching ASR.")
    parser.add_argument("--config", required=True, help="Path to Whisper training YAML config.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 10-step sanity check on tiny slice.")
    parser.add_argument("--resume", default=None, help="Checkpoint directory to resume from.")
    parser.add_argument("--override", action="append", default=[], help="Dot-path config override.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = apply_overrides(load_yaml(args.config), args.override)
    train_whisper_peft(cfg, smoke_test=args.smoke_test, resume_from_checkpoint=args.resume)


if __name__ == "__main__":
    main()
