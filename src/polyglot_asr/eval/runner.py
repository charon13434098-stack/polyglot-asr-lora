"""Unified evaluation runner with model reuse, sequential suite loading, GPU cleanup, and auto-resume."""

from __future__ import annotations

import gc
import hashlib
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


def _release_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class _WhisperHFBackend:
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        import torch
        from peft import PeftModel
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.name = model_cfg["name"]
        base_id = model_cfg["model_id"]
        adapter_path = model_cfg.get("adapter_path")
        self.dtype = _resolve_torch_dtype(model_cfg.get("dtype", "bfloat16"))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = int(model_cfg.get("batch_size", 16))
        language = model_cfg.get("language")

        logger.info("Loading Whisper model once: %s (adapter=%s)", base_id, adapter_path)
        self.processor = WhisperProcessor.from_pretrained(base_id)
        model = WhisperForConditionalGeneration.from_pretrained(base_id, torch_dtype=self.dtype)
        if adapter_path:
            model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
        model.to(self.device)
        model.eval()
        model.generation_config.forced_decoder_ids = None
        self.model = model

        self.gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(model_cfg.get("max_new_tokens", 224)),
            "task": "transcribe",
        }
        if language is not None:
            self.gen_kwargs["language"] = language

    def transcribe(self, dataset, suite_name: str) -> tuple[list[str], float]:
        import torch

        preds: list[str] = []
        t0 = time.perf_counter()
        with torch.inference_mode():
            for start in tqdm(
                range(0, len(dataset), self.batch_size),
                desc=f"{self.name} [{suite_name}]",
            ):
                batch = dataset[start : start + self.batch_size]
                arrays = [a["array"] for a in batch["audio"]]
                inputs = self.processor.feature_extractor(
                    arrays,
                    sampling_rate=16000,
                    return_tensors="pt",
                ).input_features.to(device=self.device, dtype=self.dtype)
                pred_ids = self.model.generate(inputs, **self.gen_kwargs)
                decoded = self.processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
                preds.extend([d.strip() for d in decoded])
        return preds, time.perf_counter() - t0

    def close(self) -> None:
        del self.model
        del self.processor
        _release_memory()


class _FasterWhisperBackend:
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        from faster_whisper import WhisperModel

        self.name = model_cfg["name"]
        self.beam_size = int(model_cfg.get("beam_size", 5))
        self.language = model_cfg.get("language")
        self.vad_filter = bool(model_cfg.get("vad_filter", False))
        self.model = WhisperModel(
            model_cfg["model_id"],
            device=model_cfg.get("device", "auto"),
            compute_type=model_cfg.get("compute_type", "int8"),
        )

    def transcribe(self, dataset, suite_name: str) -> tuple[list[str], float]:
        preds: list[str] = []
        t0 = time.perf_counter()
        for ex in tqdm(dataset, desc=f"{self.name} [{suite_name}]"):
            segments, _ = self.model.transcribe(
                ex["audio"]["array"],
                beam_size=self.beam_size,
                language=self.language,
                vad_filter=self.vad_filter,
            )
            preds.append(" ".join(seg.text.strip() for seg in segments).strip())
        return preds, time.perf_counter() - t0

    def close(self) -> None:
        del self.model
        _release_memory()


class _MLXWhisperBackend:
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        self.name = model_cfg["name"]
        self.repo = model_cfg["model_id"]
        self.language = model_cfg.get("language")

    def transcribe(self, dataset, suite_name: str) -> tuple[list[str], float]:
        import mlx_whisper

        preds: list[str] = []
        t0 = time.perf_counter()
        for ex in tqdm(dataset, desc=f"{self.name} [{suite_name}]"):
            res = mlx_whisper.transcribe(
                ex["audio"]["array"],
                path_or_hf_repo=self.repo,
                language=self.language,
            )
            preds.append(str(res.get("text", "")).strip())
        return preds, time.perf_counter() - t0

    def close(self) -> None:
        _release_memory()


class _Qwen3ASRBackend:
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        import torch

        self.name = model_cfg["name"]
        model_id = model_cfg["model_id"]
        adapter_path = model_cfg.get("adapter_path")
        dtype = _resolve_torch_dtype(model_cfg.get("dtype", "bfloat16"))
        self.batch_size = int(model_cfg.get("batch_size", 8))
        self._mode = "qwen_asr"
        self.asr = None
        self.model = None
        self.processor = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            from qwen_asr import Qwen3ASRModel

            logger.info("Loading Qwen3-ASR once via qwen_asr: %s", model_id)
            asr = Qwen3ASRModel.from_pretrained(
                model_id,
                dtype=dtype,
                device_map="cuda:0" if torch.cuda.is_available() else "cpu",
                max_inference_batch_size=self.batch_size,
            )
            if adapter_path:
                from peft import PeftModel

                if hasattr(asr.model, "thinker"):
                    asr.model.thinker = PeftModel.from_pretrained(
                        asr.model.thinker, adapter_path
                    ).merge_and_unload()
                else:
                    asr.model = PeftModel.from_pretrained(asr.model, adapter_path).merge_and_unload()
            self.asr = asr
            return
        except ImportError:
            logger.info("qwen_asr not installed; using transformers AutoProcessor/AutoModel fallback.")

        import transformers
        from peft import PeftModel
        from transformers import AutoProcessor

        self._mode = "transformers"
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = None
        for cls_name in ("Qwen3ASRForConditionalGeneration", "AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModel"):
            cls = getattr(transformers, cls_name, None)
            if cls is not None:
                try:
                    model = cls.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True)
                    break
                except (ImportError, ValueError, RuntimeError, OSError, TypeError, AttributeError) as exc:
                    logger.debug("Could not load %s: %s", cls_name, exc)
        if model is None:
            raise RuntimeError(f"Could not load {model_id}. Install qwen-asr.")
        if adapter_path:
            if hasattr(model, "thinker"):
                model.thinker = PeftModel.from_pretrained(model.thinker, adapter_path).merge_and_unload()
            else:
                model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
        model.to(self.device)
        model.eval()
        self.model = model

    def transcribe(self, dataset, suite_name: str) -> tuple[list[str], float]:
        import torch

        preds: list[str] = []
        t0 = time.perf_counter()
        if self._mode == "qwen_asr":
            for start in tqdm(
                range(0, len(dataset), self.batch_size),
                desc=f"{self.name} [{suite_name}]",
            ):
                batch = dataset[start : start + self.batch_size]
                audio_inputs = [(a["array"], a["sampling_rate"]) for a in batch["audio"]]
                results = self.asr.transcribe(audio=audio_inputs, language=None)
                preds.extend([r.text.strip() for r in results])
            return preds, time.perf_counter() - t0

        with torch.inference_mode():
            for ex in tqdm(dataset, desc=f"{self.name} [{suite_name}]"):
                inputs = self.processor(
                    audio=ex["audio"]["array"],
                    sampling_rate=ex["audio"]["sampling_rate"],
                    return_tensors="pt",
                ).to(self.device)
                gen_ids = self.model.generate(**inputs, max_new_tokens=224)
                text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
                preds.append(text.strip())
        return preds, time.perf_counter() - t0

    def close(self) -> None:
        self.asr = None
        self.model = None
        self.processor = None
        _release_memory()


def _create_backend(model_cfg: dict[str, Any]):
    backend = model_cfg.get("backend", "whisper_hf")
    if backend == "whisper_hf":
        return _WhisperHFBackend(model_cfg)
    if backend == "faster_whisper":
        return _FasterWhisperBackend(model_cfg)
    if backend == "mlx_whisper":
        return _MLXWhisperBackend(model_cfg)
    if backend == "qwen3_asr":
        return _Qwen3ASRBackend(model_cfg)
    raise ValueError(f"Unsupported backend: {backend!r}")


def _artifact_fingerprint(path_str: str | None) -> str | None:
    """Hash local model/adapter directory contents (size + sampled bytes) so in-place weight swaps bust cache."""
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    hasher = hashlib.sha256()
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
    for f in files:
        rel = f.name if p.is_file() else str(f.relative_to(p))
        st = f.stat()
        hasher.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}\n".encode())
        with f.open("rb") as fh:
            if st.st_size <= 2 * 1024 * 1024:
                hasher.update(fh.read())
            else:
                hasher.update(fh.read(1024 * 1024))
                fh.seek(-1024 * 1024, 2)
                hasher.update(fh.read(1024 * 1024))
    return hasher.hexdigest()[:16]


def _compute_run_fingerprint(
    model_cfg: dict[str, Any],
    suite: dict[str, Any],
    normalizer: TextNormalizer,
    ds_cfg: dict[str, Any],
    max_samples_override: int | None,
) -> str:
    """Hash all evaluation-affecting settings + local weight artifacts + actual OpenCC state."""
    ds_entry = (ds_cfg.get("datasets") or {}).get(suite["dataset"], {})
    req_split = suite.get("split", "test")
    resolved_split = (ds_entry.get("splits") or {}).get(req_split, req_split)
    payload = {
        "model": {
            "backend": model_cfg.get("backend", "whisper_hf"),
            "model_id": model_cfg.get("model_id"),
            "model_artifact_fp": _artifact_fingerprint(model_cfg.get("model_id")),
            "adapter_path": model_cfg.get("adapter_path"),
            "adapter_artifact_fp": _artifact_fingerprint(model_cfg.get("adapter_path")),
            "dtype": model_cfg.get("dtype"),
            "language": model_cfg.get("language"),
            "beam_size": model_cfg.get("beam_size"),
            "batch_size": model_cfg.get("batch_size"),
            "compute_type": model_cfg.get("compute_type"),
            "vad_filter": model_cfg.get("vad_filter"),
            "max_new_tokens": model_cfg.get("max_new_tokens"),
        },
        "suite": {
            "name": suite["name"],
            "dataset": suite["dataset"],
            "split": req_split,
            "resolved_hf_split": resolved_split,
            "partition_seed": int(ds_entry.get("partition_seed", 42)),
            "max_samples": max_samples_override or suite.get("max_samples") or ds_entry.get("max_eval_samples"),
            "text_column": ds_entry.get("text_column"),
            "text_column_candidates": ds_entry.get("text_column_candidates"),
            "audio_column": ds_entry.get("audio_column"),
            "language_filter": ds_entry.get("language_filter"),
            "sampling_rate": ds_cfg.get("sampling_rate", 16000),
            "hf_id": ds_entry.get("hf_id"),
            "config": ds_entry.get("config"),
            "min_duration_sec": ds_cfg.get("min_duration_sec", 0.5),
            "max_duration_sec": ds_cfg.get("max_duration_sec", 30.0),
        },
        "normalizer": {
            "convert_t2s": normalizer.convert_t2s,
            "opencc_active": normalizer.opencc_active,
            "lowercase": normalizer.lowercase,
            "strip_punctuation": normalizer.strip_punctuation,
        },
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _can_reuse_cached_suite(
    cached_entry: dict[str, Any] | None,
    expected_fingerprint: str,
    pred_file: Path | None,
) -> bool:
    if not isinstance(cached_entry, dict):
        return False
    if cached_entry.get("run_fingerprint") != expected_fingerprint:
        return False
    if pred_file is None:
        return True
    if not pred_file.is_file() or pred_file.stat().st_size == 0:
        return False
    # Verify cached prediction JSONL is structurally valid and matches expected sample count
    from polyglot_asr.eval.error_analysis import load_predictions

    try:
        rows = load_predictions(pred_file)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    expected_n = cached_entry.get("num_samples")
    if expected_n is not None and len(rows) != expected_n:
        return False
    expected_sha = cached_entry.get("predictions_sha256")
    if expected_sha is not None:
        actual_sha = hashlib.sha256(pred_file.read_bytes()).hexdigest()[:16]
        if actual_sha != expected_sha:
            return False
    return True


def _load_existing_results(output_dir: str | Path | None, resume: bool) -> dict[str, dict[str, Any]]:
    if not resume or not output_dir:
        return {}
    summary_path = Path(output_dir) / "eval_summary.json"
    if not summary_path.exists():
        return {}
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        existing = data.get("results", {})
        if isinstance(existing, dict):
            logger.info("Resuming from existing summary at %s", summary_path)
            return existing
    except (ValueError, OSError, AttributeError) as exc:
        logger.warning("Failed to parse existing summary %s (%s); starting fresh.", summary_path, exc)
    return {}


def run_eval_config(
    cfg: dict[str, Any],
    max_samples_override: int | None = None,
    datasets_cfg: dict[str, Any] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute evaluation one model and one suite at a time with fingerprint-verified auto-resume."""
    ds_cfg = datasets_cfg or resolve_datasets_config()
    norm_cfg = cfg.get("normalizer", {})
    normalizer = TextNormalizer(
        convert_t2s=bool(norm_cfg.get("convert_t2s", True)),
        lowercase=bool(norm_cfg.get("lowercase", True)),
        strip_punctuation=bool(norm_cfg.get("strip_punctuation", True)),
    )

    output_dir = cfg.get("output_dir")
    pred_dir = (Path(output_dir) / "predictions") if output_dir else None
    if pred_dir is not None:
        pred_dir.mkdir(parents=True, exist_ok=True)

    results = _load_existing_results(output_dir, resume=resume)
    suites_cfg = cfg.get("eval_suites", [])
    configured_models = {m["name"] for m in cfg.get("models", [])}
    configured_suites = {s["name"] for s in suites_cfg}

    # Drop models or suites removed from the active configuration so stale entries never linger
    for stale_model in list(results.keys()):
        if stale_model not in configured_models:
            results.pop(stale_model, None)

    def _build_summary() -> dict[str, Any]:
        return {
            "experiment_name": cfg.get("experiment_name", "eval"),
            "description": cfg.get("description", ""),
            "opencc_active": normalizer.opencc_active,
            "normalizer": {
                "convert_t2s": normalizer.convert_t2s,
                "lowercase": normalizer.lowercase,
                "strip_punctuation": normalizer.strip_punctuation,
            },
            "results": results,
        }

    for model_cfg in cfg.get("models", []):
        model_name = model_cfg["name"]
        model_results = results.setdefault(model_name, {})
        for stale_suite in list(model_results.keys()):
            if stale_suite not in configured_suites:
                model_results.pop(stale_suite, None)

        pending_suites: list[tuple[dict[str, Any], str]] = []
        for s in suites_cfg:
            suite_name = s["name"]
            fp = _compute_run_fingerprint(model_cfg, s, normalizer, ds_cfg, max_samples_override)
            safe_name = f"{model_name}__{suite_name}".replace("/", "_")
            pred_file = (pred_dir / f"{safe_name}.jsonl") if pred_dir is not None else None
            if resume and _can_reuse_cached_suite(model_results.get(suite_name), fp, pred_file):
                continue
            if suite_name in model_results:
                logger.info(
                    "Invalidating stale cached result for '%s' [%s] (fingerprint or prediction mismatch).",
                    model_name,
                    suite_name,
                )
                model_results.pop(suite_name, None)
            pending_suites.append((s, fp))

        if not pending_suites:
            logger.info("All suites already completed with matching fingerprints for '%s'; skipping.", model_name)
            continue

        backend = _create_backend(model_cfg)
        try:
            for suite, run_fp in pending_suites:
                suite_name = suite["name"]
                ds = load_asr_split(
                    dataset_name=suite["dataset"],
                    split=suite.get("split", "test"),
                    max_samples=max_samples_override or suite.get("max_samples"),
                    optional=bool(suite.get("optional", False)),
                    datasets_cfg=ds_cfg,
                )
                if ds is None or len(ds) == 0:
                    continue

                try:
                    logger.info("Evaluating %s on %s (%d samples)", model_name, suite_name, len(ds))
                    hyps, elapsed = backend.transcribe(ds, suite_name=suite_name)
                    refs = list(ds["text"])
                    durations = list(ds["duration"])
                    try:
                        sample_ids = list(ds["sample_id"])
                    except (KeyError, TypeError, IndexError):
                        sample_ids = [f"{suite['dataset']}:{suite.get('split', 'test')}:{i}" for i in range(len(refs))]
                    try:
                        text_ids = list(ds["text_id"])
                    except (KeyError, TypeError, IndexError):
                        text_ids = [None] * len(refs)
                finally:
                    del ds
                    gc.collect()

                metrics = evaluate_predictions(
                    references=refs,
                    hypotheses=hyps,
                    durations_sec=durations,
                    total_inference_sec=elapsed,
                    normalizer=normalizer,
                )
                suite_result = metrics.to_dict()
                ds_entry = (ds_cfg.get("datasets") or {}).get(suite["dataset"], {})
                suite_result["run_fingerprint"] = run_fp
                suite_result["dataset"] = suite["dataset"]
                suite_result["split"] = suite.get("split", "test")
                suite_result["text_column"] = ds_entry.get("text_column")
                model_results[suite_name] = suite_result

                if pred_dir is not None:
                    safe_name = f"{model_name}__{suite_name}".replace("/", "_")
                    pred_file = pred_dir / f"{safe_name}.jsonl"
                    with pred_file.open("w", encoding="utf-8") as f:
                        for idx, (sid, tid, r, h, d) in enumerate(zip(sample_ids, text_ids, refs, hyps, durations)):
                            rec = {
                                "index": idx,
                                "sample_id": sid,
                                "reference": r,
                                "hypothesis": h,
                                "duration": float(d),
                            }
                            if tid is not None:
                                rec["text_id"] = tid
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    suite_result["predictions_sha256"] = hashlib.sha256(pred_file.read_bytes()).hexdigest()[:16]

                # Flush incremental checkpoint after EVERY suite so Colab disconnects lose zero work
                if output_dir:
                    save_eval_summary(_build_summary(), output_dir)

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
        finally:
            backend.close()

    summary = _build_summary()
    if output_dir:
        save_eval_summary(summary, output_dir)
    return summary
