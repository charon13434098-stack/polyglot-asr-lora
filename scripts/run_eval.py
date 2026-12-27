#!/usr/bin/env python3
"""Run unified evaluation from a YAML experiment config."""

from __future__ import annotations

import argparse
import logging

from polyglot_asr.config import apply_overrides, load_yaml
from polyglot_asr.eval.runner import run_eval_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ASR models across CS & monolingual suites.")
    parser.add_argument("--config", required=True, help="Path to evaluation YAML config.")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap samples per suite for quick check.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing eval_summary.json and recompute all suites.")
    parser.add_argument("--override", action="append", default=[], help="Dot-path override, e.g. output_dir=outputs/test")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = apply_overrides(load_yaml(args.config), args.override)
    run_eval_config(cfg, max_samples_override=args.max_samples, resume=not args.no_resume)


if __name__ == "__main__":
    main()
