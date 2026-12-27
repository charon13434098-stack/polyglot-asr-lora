#!/usr/bin/env python3
"""Merge PEFT adapter and export to CTranslate2 (faster-whisper) and/or Apple Silicon MLX."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from polyglot_asr.export.converter import (
    export_dependencies,
    export_to_ctranslate2,
    export_to_mlx,
    merge_peft_adapter,
    validate_export_paths,
    verify_export,
)

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge LoRA/DoRA adapter and export for edge inference."
    )
    parser.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--merged-dir", default=None)
    parser.add_argument(
        "--model-type", choices=["whisper", "qwen3_asr"], default="whisper"
    )
    parser.add_argument(
        "--ct2-dir",
        default=None,
        help="Output directory for CTranslate2 (faster-whisper).",
    )
    parser.add_argument(
        "--ct2-quant",
        default="int8_float16",
        help="CTranslate2 quantization (float16, int8, int8_float16).",
    )
    parser.add_argument(
        "--mlx-dir",
        default=None,
        help="Output directory for Apple Silicon MLX Whisper.",
    )
    precision_group = parser.add_mutually_exclusive_group()
    precision_group.add_argument(
        "--mlx-quantize",
        dest="mlx_precision",
        action="store_const",
        const="4-bit",
        help="Export or verify a 4-bit MLX model.",
    )
    precision_group.add_argument(
        "--mlx-precision",
        choices=("float16", "4-bit"),
        help="MLX precision to export or explicitly check in --verify-only mode.",
    )
    parser.add_argument(
        "--mlx-converter", help="Path to mlx-examples/whisper/convert.py"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Check dependencies only."
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Inspect existing exports."
    )
    parser.add_argument(
        "--force",
        "--overwrite",
        action="store_true",
        help="Allow replacing non-empty outputs. CT2 removes the entire destination.",
    )
    args = parser.parse_args()
    if args.model_type != "whisper" and (args.ct2_dir or args.mlx_dir):
        parser.error("CT2 and MLX exports require Whisper")
    if args.dry_run:
        status = export_dependencies(
            bool(args.ct2_dir),
            bool(args.mlx_dir),
            args.mlx_converter,
            args.model_type == "qwen3_asr",
        )
        print(json.dumps(status, indent=2))
        if not all(status.values()):
            raise SystemExit(1)
        return
    if args.verify_only:
        targets = {
            "hf": args.merged_dir,
            "faster-whisper": args.ct2_dir,
            "mlx-whisper": args.mlx_dir,
        }
        if not any(targets.values()):
            parser.error("Specify at least one export directory")
        print(
            json.dumps(
                {
                    name: verify_export(
                        path,
                        name,
                        args.mlx_precision if name == "mlx-whisper" else None,
                    )
                    for name, path in targets.items()
                    if path
                }
            )
        )
        return
    if not args.adapter_dir or not args.merged_dir:
        parser.error("--adapter-dir and --merged-dir are required for conversion")
    try:
        validate_export_paths(
            force=args.force,
            adapter_dir=args.adapter_dir,
            merged_dir=args.merged_dir,
            ct2_dir=args.ct2_dir,
            mlx_dir=args.mlx_dir,
            base_dir=args.base_model if Path(args.base_model).is_dir() else None,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.mlx_dir and not (args.mlx_converter and Path(args.mlx_converter).is_file()):
        parser.error("--mlx-dir requires --mlx-converter")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    merged = merge_peft_adapter(
        base_model_id=args.base_model,
        adapter_dir=args.adapter_dir,
        merged_dir=args.merged_dir,
        model_type=args.model_type,
        force=args.force,
    )
    logger.info("HF bytes = %d", verify_export(merged, "hf"))
    if args.ct2_dir:
        export_to_ctranslate2(
            merged, args.ct2_dir, quantization=args.ct2_quant, force=args.force
        )
        logger.info("CT2 bytes = %d", verify_export(args.ct2_dir, "faster-whisper"))
    if args.mlx_dir:
        export_to_mlx(
            merged,
            args.mlx_dir,
            quantize=args.mlx_precision == "4-bit",
            force=args.force,
            converter_script=args.mlx_converter,
        )
        precision = args.mlx_precision or "float16"
        logger.info(
            "MLX bytes = %d", verify_export(args.mlx_dir, "mlx-whisper", precision)
        )


if __name__ == "__main__":
    main()
