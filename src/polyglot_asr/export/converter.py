"""Model merge and edge export utilities (HF -> CTranslate2 / faster-whisper & Apple Silicon MLX)."""

from __future__ import annotations

import importlib.util
import json
import logging
import shutil
import subprocess
import sys
import time
import unicodedata
from itertools import combinations
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _comparison_path(path: Path) -> Path:
    # resolve() retains spelling even on case-insensitive macOS volumes.
    if sys.platform == "darwin":
        return Path(unicodedata.normalize("NFD", str(path)).casefold())
    return path


def validate_export_paths(*, force=False, **directories) -> dict[str, Path]:
    """Check every source/output pair before writing any artifact."""
    paths = {
        name: Path(path).resolve()
        for name, path in directories.items()
        if path is not None
    }
    canonical = {name: _comparison_path(path) for name, path in paths.items()}
    for (a, left), (b, right) in combinations(canonical.items(), 2):
        if left.is_relative_to(right) or right.is_relative_to(left):
            raise ValueError(f"Export paths overlap: {a}={paths[a]}, {b}={paths[b]}")
    for name, path in paths.items():
        if name in {"adapter_dir", "base_dir", "source_dir"}:
            continue
        if Path(directories[name]).is_symlink() or _comparison_path(
            Path.cwd()
        ).is_relative_to(canonical[name]):
            raise ValueError(f"Unsafe output directory: {path}")
        if path.exists():
            if not path.is_dir():
                raise ValueError(f"Expected output directory: {path}")
            if not force and any(path.iterdir()):
                raise FileExistsError(
                    f"Non-empty {name}: {path}. Use --force to overwrite."
                )
    return paths


def _check_adapter(adapter_dir: Path) -> None:
    config = json.loads(
        (adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
    )
    if str(config.get("init_lora_weights")).lower().startswith("pissa"):
        raise ValueError(
            "Unconverted PiSSA adapter: reinitializing the residual base may change the model. "
            "Use PEFT save_pretrained(..., path_initial_model_for_weight_conversion="
            "<original initial adapter>) and export the converted LoRA directory."
        )


def merge_peft_adapter(
    base_model_id: str,
    adapter_dir: str | Path,
    merged_dir: str | Path,
    model_type: str = "whisper",
    dtype: str = "float16",
    force: bool = False,
) -> Path:
    """Merge a LoRA/DoRA/PiSSA adapter into base weights and save a standalone HF checkpoint."""
    paths = validate_export_paths(
        force=force,
        adapter_dir=adapter_dir,
        merged_dir=merged_dir,
        base_dir=base_model_id if Path(base_model_id).is_dir() else None,
    )
    adapter_dir, out_path = paths["adapter_dir"], paths["merged_dir"]
    _check_adapter(adapter_dir)

    import torch
    from peft import PeftModel

    torch_dtype = torch.bfloat16 if dtype in {"bf16", "bfloat16"} else torch.float16
    out_path.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Merging adapter %s into %s (%s)", adapter_dir, base_model_id, model_type
    )
    if model_type == "whisper":
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        processor = WhisperProcessor.from_pretrained(base_model_id)
        base_model = WhisperForConditionalGeneration.from_pretrained(
            base_model_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
        merged = PeftModel.from_pretrained(
            base_model, str(adapter_dir)
        ).merge_and_unload()
    elif model_type == "qwen3_asr":
        from polyglot_asr.train.qwen3_asr_lora import _load_qwen3_model_and_processor

        base_model, processor = _load_qwen3_model_and_processor(
            base_model_id, dtype=torch_dtype
        )
        if hasattr(base_model, "thinker"):
            base_model.thinker = PeftModel.from_pretrained(
                base_model.thinker, str(adapter_dir)
            ).merge_and_unload()
            merged = base_model
        else:
            merged = PeftModel.from_pretrained(
                base_model, str(adapter_dir)
            ).merge_and_unload()
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}")

    merged.save_pretrained(out_path, safe_serialization=True)
    for component in (
        processor,
        getattr(processor, "feature_extractor", None),
        getattr(processor, "tokenizer", None),
    ):
        if hasattr(component, "save_pretrained"):
            component.save_pretrained(out_path)
    logger.info("Merged Hugging Face model saved to %s", out_path)
    return out_path


def _ct2_copy_files(merged: Path) -> list[str]:
    config = merged / "preprocessor_config.json"
    processor = merged / "processor_config.json"
    if not config.is_file() or not config.stat().st_size:
        # Transformers 5 may nest the extractor. faster-whisper reads a flat config.
        data = {}
        if processor.is_file() and processor.stat().st_size:
            data = json.loads(processor.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(
                    f"Expected a feature-extractor configuration in {processor}"
                )
        feature = data.get("feature_extractor") or data.get("audio_processor")
        if not feature and ("feature_extractor_type" in data or "feature_size" in data):
            feature = data
        if not isinstance(feature, dict) or not feature:
            raise ValueError(
                f"Missing feature-extractor config in {merged}. Save "
                "processor.feature_extractor.save_pretrained(merged_dir) to create "
                "preprocessor_config.json or supply processor_config.json with feature_extractor."
            )
        config.write_text(json.dumps(feature, indent=2), encoding="utf-8")

    tokenizer_file = merged / "tokenizer.json"
    if not tokenizer_file.is_file() or not tokenizer_file.stat().st_size:
        # Slow Whisper processors may only save vocabulary and merges.
        try:
            from transformers import WhisperTokenizerFast

            tokenizer = WhisperTokenizerFast.from_pretrained(
                str(merged), local_files_only=True
            )
            tokenizer.backend_tokenizer.save(str(tokenizer_file))
        except (ImportError, OSError, ValueError) as exc:
            raise ValueError(
                f"Cannot build tokenizer.json from local files in {merged}"
            ) from exc
        if not tokenizer_file.is_file() or not tokenizer_file.stat().st_size:
            raise ValueError(f"Missing or empty tokenizer.json in {merged}")
    files = [tokenizer_file.name, config.name]
    if processor.is_file() and processor.stat().st_size:
        files.append(processor.name)
    return files


def export_to_ctranslate2(
    merged_dir: str | Path,
    ct2_dir: str | Path,
    quantization: str = "int8_float16",
    force: bool = False,
) -> Path:
    """Convert a merged Whisper HF directory to CTranslate2 format for faster-whisper."""
    paths = validate_export_paths(force=force, source_dir=merged_dir, ct2_dir=ct2_dir)
    merged_dir, out_path = paths["source_dir"], paths["ct2_dir"]
    copy_files = _ct2_copy_files(merged_dir)
    converter = shutil.which("ct2-transformers-converter")
    if converter is None:
        raise RuntimeError(
            "ct2-transformers-converter not found. Install with: pip install ctranslate2 faster-whisper"
        )

    cmd = [
        converter,
        "--model",
        str(merged_dir),
        "--output_dir",
        str(out_path),
        "--quantization",
        quantization,
        "--copy_files",
        *copy_files,
    ]
    if force:
        cmd.append("--force")
    elif out_path.exists():
        # CT2 refuses even an empty directory. rmdir fails if it is no longer empty.
        out_path.rmdir()

    logger.info("Running CTranslate2 export: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    logger.info("CTranslate2 model ready at %s", out_path)
    return out_path


def export_to_mlx(
    merged_dir: str | Path,
    mlx_dir: str | Path,
    dtype: str = "float16",
    quantize: bool = False,
    converter_script: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Convert a merged Whisper HF checkpoint for native Apple Silicon inference via mlx-whisper."""
    paths = validate_export_paths(force=force, source_dir=merged_dir, mlx_dir=mlx_dir)
    merged_dir, out_path = paths["source_dir"], paths["mlx_dir"]
    if converter_script is None or not Path(converter_script).is_file():
        raise ValueError(
            "Supply the mlx-examples whisper/convert.py via --mlx-converter"
        )
    cmd = [
        sys.executable,
        str(converter_script),
        "--torch-name-or-path",
        str(merged_dir),
        "--mlx-path",
        str(out_path),
        "--dtype",
        dtype,
    ]
    if quantize:
        cmd.extend(["-q", "--q-bits", "4"])

    logger.info("Running MLX Whisper export: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    # mlx-examples and the packaged mlx-whisper loader use different filenames.
    produced = out_path / "model.safetensors"
    if produced.is_file():
        produced.replace(out_path / "weights.safetensors")
    logger.info("MLX Whisper model ready at %s", out_path)
    return out_path


def disk_bytes(directory: str | Path) -> int:
    """Sum logical file lengths, including files reached via symlinks."""
    root = Path(directory)
    if root.is_file():
        return root.stat().st_size
    if not root.is_dir():
        raise FileNotFoundError(root)
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def verify_export(directory, backend, precision=None):
    """Return the byte size after checking local, nonempty artifacts."""
    path = Path(directory)
    required = {
        "hf": ["config.json", "model.safetensors|model.safetensors.index.json|pytorch_model.bin"],
        "faster-whisper": ["config.json", "model.bin", "tokenizer.json"],
        "mlx-whisper": ["config.json", "weights.safetensors|weights.npz"],
    }[backend]
    if backend == "faster-whisper":
        # Older Systran Whisper checkpoints use the default 80 mel bins and
        # ship vocabulary.txt without a preprocessor. Keep modern exports strict.
        if (path / "preprocessor_config.json").exists() or not (path / "vocabulary.txt").is_file():
            required.append("preprocessor_config.json")
        else:
            required.append("vocabulary.txt")
    index = path / "model.safetensors.index.json"
    if backend == "hf" and index.is_file():
        shards = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        if not shards:
            raise ValueError("Missing HF shard map")
        required.extend(set(shards.values()))
    for group in required:
        if not any(p.is_file() and p.stat().st_size for p in (path / f for f in group.split("|"))):
            raise FileNotFoundError(f"Missing or empty {group} in {path}")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if backend == "mlx-whisper" and precision:
        quant = config.get("quantization")
        if (precision == "4-bit" and (quant or {}).get("bits") != 4) or (
            precision == "float16" and quant is not None
        ):
            raise ValueError(f"MLX quantization does not match {precision}")
    return disk_bytes(path)


def export_dependencies(ct2=False, mlx=False, converter_script=None, qwen=False):
    modules = ["torch", "peft", "transformers", "accelerate", "safetensors"]
    if qwen:
        modules.append("qwen_asr")
    if ct2:
        modules.append("ctranslate2")
    if mlx:
        modules.extend(["mlx", "mlx_whisper"])
    status = {name: importlib.util.find_spec(name) is not None for name in modules}
    if ct2:
        status["ct2-transformers-converter"] = shutil.which("ct2-transformers-converter") is not None
    if mlx:
        status["--mlx-converter"] = bool(converter_script and Path(converter_script).is_file())
    return status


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
        "model_size_mb": round(disk_bytes(p) / (1024 * 1024), 2) if p.exists() else None,
        "num_files": len(files),
        "total_audio_sec": round(total_audio_sec, 2),
        "total_infer_sec": round(elapsed, 2),
        "rtf": round(rtf, 4),
        "transcripts": transcripts,
    }
