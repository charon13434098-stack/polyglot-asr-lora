"""Model merge and edge export utilities (HF -> CTranslate2 / faster-whisper & Apple Silicon MLX)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def merge_peft_adapter(
    base_model_id: str,
    adapter_dir: str | Path,
    merged_dir: str | Path,
    model_type: str = "whisper",
    dtype: str = "float16",
) -> Path:
    """Merge a LoRA/DoRA/PiSSA adapter into base weights and save a standalone HF checkpoint."""
    import torch
    from peft import PeftModel

    torch_dtype = torch.bfloat16 if dtype in {"bf16", "bfloat16"} else torch.float16
    out_path = Path(merged_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    logger.info("Merging adapter %s into %s (%s)", adapter_dir, base_model_id, model_type)
    if model_type == "whisper":
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        processor = WhisperProcessor.from_pretrained(base_model_id)
        base_model = WhisperForConditionalGeneration.from_pretrained(
            base_model_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
        merged = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()
    elif model_type == "qwen3_asr":
        from polyglot_asr.train.qwen3_asr_lora import _load_qwen3_model_and_processor

        base_model, processor = _load_qwen3_model_and_processor(base_model_id, dtype=torch_dtype)
        if hasattr(base_model, "thinker"):
            base_model.thinker = PeftModel.from_pretrained(
                base_model.thinker, str(adapter_dir)
            ).merge_and_unload()
            merged = base_model
        else:
            merged = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}")

    merged.save_pretrained(out_path, safe_serialization=True)
    if hasattr(processor, "save_pretrained"):
        processor.save_pretrained(out_path)
    logger.info("Merged Hugging Face model saved to %s", out_path)
    return out_path


def export_to_ctranslate2(
    merged_dir: str | Path,
    ct2_dir: str | Path,
    quantization: str = "int8_float16",
    force: bool = True,
) -> Path:
    """Convert a merged Whisper HF directory to CTranslate2 format for faster-whisper."""
    converter = shutil.which("ct2-transformers-converter")
    if converter is None:
        raise RuntimeError(
            "ct2-transformers-converter not found. Install with: pip install ctranslate2 faster-whisper"
        )

    out_path = Path(ct2_dir)
    cmd = [
        converter,
        "--model",
        str(merged_dir),
        "--output_dir",
        str(out_path),
        "--quantization",
        quantization,
        "--copy_files",
        "tokenizer.json",
        "preprocessor_config.json",
    ]
    if force:
        cmd.append("--force")

    logger.info("Running CTranslate2 export: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    logger.info("CTranslate2 model ready at %s", out_path)
    return out_path


def export_to_mlx(
    merged_dir: str | Path,
    mlx_dir: str | Path,
    dtype: str = "float16",
    quantize: bool = False,
) -> Path:
    """Convert a merged Whisper HF checkpoint for native Apple Silicon inference via mlx-whisper."""
    out_path = Path(mlx_dir)
    cmd = [
        sys.executable,
        "-m",
        "mlx_whisper.convert",
        "--hf-path",
        str(merged_dir),
        "--mlx-path",
        str(out_path),
        "--dtype",
        dtype,
    ]
    if quantize:
        cmd.append("-q")

    logger.info("Running MLX Whisper export: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    logger.info("MLX Whisper model ready at %s", out_path)
    return out_path


def _dir_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def benchmark_local_rtf(
    model_path: str | Path,
    audio_files: list[str | Path],
    backend: str = "faster_whisper",
    compute_type: str = "int8",
    language: str | None = None,
) -> dict[str, Any]:
    """Measure local Real-Time Factor (RTF) and model disk footprint on sample audio files."""
    import soundfile as sf

    files = [Path(f) for f in audio_files]
    durations = [sf.info(str(f)).duration for f in files]
    total_audio_sec = sum(durations)
    transcripts: list[str] = []

    t0 = time.perf_counter()
    if backend == "faster_whisper":
        from faster_whisper import WhisperModel

        model = WhisperModel(str(model_path), device="auto", compute_type=compute_type)
        for f in files:
            segs, _ = model.transcribe(str(f), beam_size=5, language=language)
            transcripts.append(" ".join(s.text.strip() for s in segs).strip())
    elif backend == "mlx_whisper":
        import mlx_whisper

        for f in files:
            res = mlx_whisper.transcribe(str(f), path_or_hf_repo=str(model_path), language=language)
            transcripts.append(str(res.get("text", "")).strip())
    else:
        raise ValueError(f"Unsupported local benchmark backend: {backend!r}")
    elapsed = time.perf_counter() - t0

    rtf = (elapsed / total_audio_sec) if total_audio_sec > 0 else 0.0
    p = Path(model_path)
    return {
        "backend": backend,
        "model_path": str(model_path),
        "model_size_mb": round(_dir_size_mb(p), 2) if p.exists() else None,
        "num_files": len(files),
        "total_audio_sec": round(total_audio_sec, 2),
        "total_infer_sec": round(elapsed, 2),
        "rtf": round(rtf, 4),
        "transcripts": transcripts,
    }
