"""Unified evaluation runner across Whisper HF/PEFT, faster-whisper, MLX, and Qwen3-ASR."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from polyglot_asr.config import resolve_datasets_config
from polyglot_asr.data.loaders import load_asr_split
from polyglot_asr.eval.report import save_eval_summary
from polyglot_asr.metrics.mer import evaluate_predictions
from polyglot_asr.metrics.normalizer import TextNormalizer

logger = logging.getLogger(__name__)


def _resolve_torch_dtype(name: str):
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(name.lower(), torch.bfloat16)


def _transcribe_whisper_hf(
    model_cfg: dict[str, Any],
    dataset,
) -> tuple[list[str], float]:
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    base_id = model_cfg["model_id"]
    adapter_path = model_cfg.get("adapter_path")
    dtype = _resolve_torch_dtype(model_cfg.get("dtype", "bfloat16"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = int(model_cfg.get("batch_size", 16))
    language = model_cfg.get("language")  # None = auto-detect (recommended for code-switching)

    processor = WhisperProcessor.from_pretrained(base_id)
    model = WhisperForConditionalGeneration.from_pretrained(base_id, torch_dtype=dtype)
    if adapter_path:
        logger.info("Loading PEFT adapter from %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.to(device)
    model.eval()

    # Clear forced_decoder_ids so code-switching is not locked to a single language unless explicitly set
    model.generation_config.forced_decoder_ids = None
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(model_cfg.get("max_new_tokens", 224)),
        "task": "transcribe",
    }
    if language is not None:
        gen_kwargs["language"] = language

    preds: list[str] = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in tqdm(range(0, len(dataset), batch_size), desc=f"Eval {model_cfg['name']}"):
            batch = dataset[start : start + batch_size]
            arrays = [a["array"] for a in batch["audio"]]
            inputs = processor.feature_extractor(
                arrays,
                sampling_rate=16000,
                return_tensors="pt",
            ).input_features.to(device=device, dtype=dtype)
            pred_ids = model.generate(inputs, **gen_kwargs)
            decoded = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
            preds.extend([d.strip() for d in decoded])
    elapsed = time.perf_counter() - t0
    return preds, elapsed


def _transcribe_faster_whisper(
    model_cfg: dict[str, Any],
    dataset,
) -> tuple[list[str], float]:
    from faster_whisper import WhisperModel

    device = model_cfg.get("device", "auto")
    compute_type = model_cfg.get("compute_type", "int8")
    beam_size = int(model_cfg.get("beam_size", 5))
    language = model_cfg.get("language")

    model = WhisperModel(model_cfg["model_id"], device=device, compute_type=compute_type)
    preds: list[str] = []
    t0 = time.perf_counter()
    for ex in tqdm(dataset, desc=f"Eval {model_cfg['name']}"):
        segments, _ = model.transcribe(
            ex["audio"]["array"],
            beam_size=beam_size,
            language=language,
            vad_filter=bool(model_cfg.get("vad_filter", False)),
        )
        preds.append(" ".join(seg.text.strip() for seg in segments).strip())
    elapsed = time.perf_counter() - t0
    return preds, elapsed


def _transcribe_mlx_whisper(
    model_cfg: dict[str, Any],
    dataset,
) -> tuple[list[str], float]:
    import mlx_whisper

    repo = model_cfg["model_id"]
    language = model_cfg.get("language")
    preds: list[str] = []
    t0 = time.perf_counter()
    for ex in tqdm(dataset, desc=f"Eval {model_cfg['name']}"):
        res = mlx_whisper.transcribe(
            ex["audio"]["array"],
            path_or_hf_repo=repo,
            language=language,
        )
        preds.append(str(res.get("text", "")).strip())
    elapsed = time.perf_counter() - t0
    return preds, elapsed


def _transcribe_qwen3_asr(
    model_cfg: dict[str, Any],
    dataset,
) -> tuple[list[str], float]:
    """Evaluate Qwen3-ASR via official qwen_asr package or transformers fallback."""
    import torch

    model_id = model_cfg["model_id"]
    adapter_path = model_cfg.get("adapter_path")
    dtype = _resolve_torch_dtype(model_cfg.get("dtype", "bfloat16"))
    batch_size = int(model_cfg.get("batch_size", 8))

    try:
        from qwen_asr import Qwen3ASRModel

        asr = Qwen3ASRModel.from_pretrained(
            model_id,
            dtype=dtype,
            device_map="cuda:0" if torch.cuda.is_available() else "cpu",
            max_inference_batch_size=batch_size,
        )
        if adapter_path:
            from peft import PeftModel

            asr.model = PeftModel.from_pretrained(asr.model, adapter_path).merge_and_unload()

        preds: list[str] = []
        t0 = time.perf_counter()
        for start in tqdm(range(0, len(dataset), batch_size), desc=f"Eval {model_cfg['name']}"):
            batch = dataset[start : start + batch_size]
            audio_inputs = [(a["array"], a["sampling_rate"]) for a in batch["audio"]]
            results = asr.transcribe(audio=audio_inputs, language=None)
            preds.extend([r.text.strip() for r in results])
        elapsed = time.perf_counter() - t0
        return preds, elapsed
    except ImportError:
        logger.info("qwen_asr not installed; using transformers AutoProcessor/AutoModel fallback.")

    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
    model.to(device)
    model.eval()

    preds = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for ex in tqdm(dataset, desc=f"Eval {model_cfg['name']}"):
            inputs = processor(
                audio=ex["audio"]["array"],
                sampling_rate=ex["audio"]["sampling_rate"],
                return_tensors="pt",
            ).to(device)
            gen_ids = model.generate(**inputs, max_new_tokens=224)
            text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
            preds.append(text.strip())
    elapsed = time.perf_counter() - t0
    return preds, elapsed


def _dispatch_transcribe(model_cfg: dict[str, Any], dataset) -> tuple[list[str], float]:
    backend = model_cfg.get("backend", "whisper_hf")
    if backend == "whisper_hf":
        return _transcribe_whisper_hf(model_cfg, dataset)
    if backend == "faster_whisper":
        return _transcribe_faster_whisper(model_cfg, dataset)
    if backend == "mlx_whisper":
        return _transcribe_mlx_whisper(model_cfg, dataset)
    if backend == "qwen3_asr":
        return _transcribe_qwen3_asr(model_cfg, dataset)
    raise ValueError(f"Unsupported backend: {backend!r}")


def run_eval_config(
    cfg: dict[str, Any],
    max_samples_override: int | None = None,
    datasets_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute all configured models across all configured evaluation suites."""
    ds_cfg = datasets_cfg or resolve_datasets_config()
    norm_cfg = cfg.get("normalizer", {})
    normalizer = TextNormalizer(
        convert_t2s=bool(norm_cfg.get("convert_t2s", True)),
        lowercase=bool(norm_cfg.get("lowercase", True)),
        strip_punctuation=bool(norm_cfg.get("strip_punctuation", True)),
    )

    loaded_suites: dict[str, Any] = {}
    for suite in cfg.get("eval_suites", []):
        ds = load_asr_split(
            dataset_name=suite["dataset"],
            split=suite.get("split", "test"),
            max_samples=max_samples_override or suite.get("max_samples"),
            optional=bool(suite.get("optional", False)),
            datasets_cfg=ds_cfg,
        )
        if ds is not None and len(ds) > 0:
            loaded_suites[suite["name"]] = ds

    output_dir = cfg.get("output_dir")
    pred_dir = (Path(output_dir) / "predictions") if output_dir else None
    if pred_dir is not None:
        pred_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    for model_cfg in cfg.get("models", []):
        model_name = model_cfg["name"]
        results[model_name] = {}
        for suite_name, ds in loaded_suites.items():
            logger.info("Evaluating %s on %s (%d samples)", model_name, suite_name, len(ds))
            hyps, elapsed = _dispatch_transcribe(model_cfg, ds)
            refs = list(ds["text"])
            durations = list(ds["duration"])
            metrics = evaluate_predictions(
                references=refs,
                hypotheses=hyps,
                durations_sec=durations,
                total_inference_sec=elapsed,
                normalizer=normalizer,
            )
            results[model_name][suite_name] = metrics.to_dict()
            if pred_dir is not None:
                safe_name = f"{model_name}__{suite_name}".replace("/", "_")
                pred_file = pred_dir / f"{safe_name}.jsonl"
                with pred_file.open("w", encoding="utf-8") as f:
                    for idx, (r, h, d) in enumerate(zip(refs, hyps, durations)):
                        f.write(
                            json.dumps(
                                {"index": idx, "reference": r, "hypothesis": h, "duration": round(d, 3)},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
            cjk_s = f"{metrics.cjk_cer * 100:.2f}%" if metrics.cjk_cer is not None else "n/a"
            lat_s = f"{metrics.latin_wer * 100:.2f}%" if metrics.latin_wer is not None else "n/a"
            logger.info(
                "[%s | %s] MER=%.2f%% (CJK=%s, EN=%s) CER=%.2f%% WER=%.2f%% Halluc=%.2f%% RTF=%s",
                model_name,
                suite_name,
                metrics.mer * 100,
                cjk_s,
                lat_s,
                metrics.cer * 100,
                metrics.wer * 100,
                metrics.hallucination_rate * 100,
                f"{metrics.rtf:.4f}" if metrics.rtf is not None else "n/a",
            )

    summary = {
        "experiment_name": cfg.get("experiment_name", "eval"),
        "description": cfg.get("description", ""),
        "opencc_active": normalizer.opencc_active,
        "results": results,
    }
    if output_dir:
        save_eval_summary(summary, output_dir)
    return summary
