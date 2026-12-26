#!/usr/bin/env python3
"""Merge PEFT adapter and export to CTranslate2 (faster-whisper) and/or Apple Silicon MLX."""

from __future__ import annotations

import argparse
import logging

from polyglot_asr.export.converter import (
    export_to_ctranslate2,
    export_to_mlx,
    merge_peft_adapter,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA/DoRA adapter and export for edge inference.")
    parser.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--merged-dir", required=True)
    parser.add_argument("--model-type", choices=["whisper", "qwen3_asr"], default="whisper")
    parser.add_argument("--ct2-dir", default=None, help="Output directory for CTranslate2 (faster-whisper).")
    parser.add_argument("--ct2-quant", default="int8_float16", help="CTranslate2 quantization (float16, int8, int8_float16).")
    parser.add_argument("--mlx-dir", default=None, help="Output directory for Apple Silicon MLX Whisper.")
    parser.add_argument("--mlx-quantize", action="store_true", help="Enable 4-bit MLX quantization.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    merged = merge_peft_adapter(
        base_model_id=args.base_model,
        adapter_dir=args.adapter_dir,
        merged_dir=args.merged_dir,
        model_type=args.model_type,
    )
    if args.ct2_dir:
        export_to_ctranslate2(merged, args.ct2_dir, quantization=args.ct2_quant)
    if args.mlx_dir:
        export_to_mlx(merged, args.mlx_dir, quantize=args.mlx_quantize)


if __name__ == "__main__":
    main()
