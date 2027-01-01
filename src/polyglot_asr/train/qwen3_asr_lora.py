"""Qwen3-ASR-0.6B LoRA trainer for cross-architecture comparison against Whisper-large-v3-turbo."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from polyglot_asr.config import resolve_datasets_config, validate_train_config
from polyglot_asr.data.languages import utterance_language
from polyglot_asr.data.loaders import load_asr_split
from polyglot_asr.data.mixer import (
    build_mixed_train_dataset,
    export_jsonl_manifest,
    summarize_sources,
)
from polyglot_asr.train.summary import write_train_summary

logger = logging.getLogger(__name__)

# Language names in Qwen3-ASR's target prefix
_QWEN_LANGUAGE_NAMES = {"zh": "Chinese", "ja": "Japanese", "en": "English"}


def format_qwen3_target(text: str, source: str = "ascend") -> str:
    """Format target text using Qwen3-ASR's `language <Lang><asr_text>...` protocol.

    The language is the source's own, except that purely English utterances of a code-switching
    corpus are labelled `language English`.
    """
    clean = str(text or "").strip()
    if "<asr_text>" in clean:
        return clean
    return f"language {_QWEN_LANGUAGE_NAMES[utterance_language(source, clean)]}<asr_text>{clean}"


@dataclass
class Qwen3ASRLoRACollator:
    """Formats Qwen3-ASR audio + transcript pairs and masks ONLY prompt/pad tokens with -100."""

    processor: Any
    _logged_first_batch: bool = False

    def _eos_token(self) -> str:
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None:
            vocab = getattr(tok, "get_vocab", dict)()
            if "<|im_end|>" in vocab:
                return "<|im_end|>"
            if getattr(tok, "eos_token", None):
                return str(tok.eos_token)
        return "<|im_end|>"

    def _build_prompt_and_full(self, target_text: str) -> tuple[str, str]:
        """Build (prompt_str, full_str) explicitly — never rely on apply_chat_template keeping assistant turns."""
        if hasattr(self.processor, "apply_chat_template"):
            prompt_msgs = [
                {"role": "system", "content": ""},
                {"role": "user", "content": [{"type": "audio", "audio": ""}]},
            ]
            prompt_str = self.processor.apply_chat_template(
                prompt_msgs, add_generation_prompt=True, tokenize=False
            )
            if isinstance(prompt_str, list):
                prompt_str = prompt_str[0]
        else:
            prompt_str = "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"

        eos = self._eos_token()
        full_str = f"{prompt_str}{target_text}{eos}"
        return prompt_str, full_str

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        audios = [f["audio"]["array"] for f in features]
        texts = [format_qwen3_target(f["text"], f.get("source", "ascend")) for f in features]

        prompts: list[str] = []
        full_texts: list[str] = []
        for target_text in texts:
            p_str, f_str = self._build_prompt_and_full(target_text)
            prompts.append(p_str)
            full_texts.append(f_str)

        # Ensure right-padding during training so prompt prefix masking aligns cleanly
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "right"

        batch = self.processor(
            text=full_texts,
            audio=audios,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        prompt_batch = self.processor(
            text=prompts,
            audio=audios,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )

        labels = batch["input_ids"].clone()
        pad_id = getattr(getattr(self.processor, "tokenizer", None), "pad_token_id", None)
        if pad_id is not None:
            labels[labels == pad_id] = -100

        # Mask out prompt + audio placeholder tokens safely regardless of left/right padding
        full_attn = batch.get("attention_mask")
        prompt_attn = prompt_batch.get("attention_mask")
        if prompt_attn is None and "input_ids" in prompt_batch:
            p_ids = prompt_batch["input_ids"]
            prompt_attn = (p_ids != pad_id).long() if pad_id is not None else (p_ids * 0 + 1)
        if prompt_attn is None:
            raise RuntimeError("Qwen3ASRLoRACollator could not determine prompt length to mask labels.")

        for idx in range(labels.shape[0]):
            prompt_len = int(prompt_attn[idx].sum().item())
            if full_attn is not None:
                non_pad = (full_attn[idx] == 1).nonzero(as_tuple=False)
                start_pos = int(non_pad[0].item()) if len(non_pad) > 0 else 0
            elif pad_id is not None:
                non_pad = (batch["input_ids"][idx] != pad_id).nonzero(as_tuple=False)
                start_pos = int(non_pad[0].item()) if len(non_pad) > 0 else 0
            else:
                start_pos = 0
            labels[idx, start_pos : start_pos + prompt_len] = -100

        # Validate every individual sample in the batch has supervised target tokens (not only batch sum)
        per_sample_valid = [int((labels[idx] != -100).sum().item()) for idx in range(labels.shape[0])]
        zero_indices = [idx for idx, cnt in enumerate(per_sample_valid) if cnt == 0]
        if zero_indices:
            first_bad = zero_indices[0]
            raise RuntimeError(
                f"Qwen3ASRLoRACollator produced 0 supervised label tokens for sample(s) {zero_indices}! "
                f"prompt_str={prompts[first_bad]!r}, full_str={full_texts[first_bad]!r}"
            )
        valid_tokens = sum(per_sample_valid)

        if not self._logged_first_batch:
            self._logged_first_batch = True
            sample_ids = [int(t) for t in labels[0].tolist() if t != -100]
            tok = getattr(self.processor, "tokenizer", None)
            decoded = tok.decode(sample_ids, skip_special_tokens=False) if tok is not None else str(sample_ids)
            logger.info(
                "Qwen3ASRLoRACollator sanity check OK: %d supervised tokens in batch; sample[0] target=%r",
                valid_tokens,
                decoded[:160],
            )

        batch["labels"] = labels
        return batch


def _load_qwen3_model_and_processor(base_model_id: str, dtype):
    """Load Qwen3-ASR and return (model, processor, name of the loader that worked).

    The official qwen_asr package comes first; the archived exp5c log shows that path. The others
    are fallbacks that no archived run used, so taking one is logged as a warning.
    """
    # Path 1: Official qwen_asr package (verified working in Stage 1 on Colab)
    try:
        from qwen_asr import Qwen3ASRModel

        asr = Qwen3ASRModel.from_pretrained(base_model_id, dtype=dtype)
        logger.info("Loaded Qwen3-ASR via qwen_asr.Qwen3ASRModel")
        return asr.model, asr.processor, "qwen_asr.Qwen3ASRModel"
    except (ImportError, ValueError, RuntimeError, OSError, TypeError, AttributeError) as exc:
        logger.warning("qwen_asr.Qwen3ASRModel unavailable (%s); trying transformers_backend.", exc)

    # Path 2: qwen_asr transformers_backend classes directly
    try:
        from qwen_asr.core.transformers_backend import (
            Qwen3ASRForConditionalGeneration,
            Qwen3ASRProcessor,
        )

        processor = Qwen3ASRProcessor.from_pretrained(base_model_id)
        model = Qwen3ASRForConditionalGeneration.from_pretrained(base_model_id, torch_dtype=dtype)
        logger.info("Loaded Qwen3-ASR via qwen_asr.core.transformers_backend")
        return model, processor, "qwen_asr.core.transformers_backend"
    except (ImportError, ValueError, RuntimeError, OSError, TypeError, AttributeError) as exc:
        logger.warning("qwen_asr.core.transformers_backend unavailable (%s); trying transformers fallback.", exc)

    # Path 3: Lazy fallback compatible with transformers 4.57+ (no unconditional AutoModelForMultimodalLM)
    import transformers
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
    for cls_name in (
        "Qwen3ASRForConditionalGeneration",
        "AutoModelForMultimodalLM",
        "AutoModelForImageTextToText",
        "AutoModel",
    ):
        cls = getattr(transformers, cls_name, None)
        if cls is not None:
            try:
                model = cls.from_pretrained(base_model_id, torch_dtype=dtype, trust_remote_code=True)
                logger.info("Loaded Qwen3-ASR via transformers.%s", cls_name)
                return model, processor, f"transformers.{cls_name}"
            except (ImportError, ValueError, RuntimeError, OSError, TypeError, AttributeError) as exc:
                logger.warning("Could not load %s: %s", cls_name, exc)
    raise RuntimeError(
        f"Could not load {base_model_id}. Install official package with: pip install qwen-asr"
    )


def _load_qwen3_eval_dataset(
    data_cfg: dict[str, Any],
    seed: int,
    smoke_test: bool = False,
    datasets_cfg: dict[str, Any] | None = None,
):
    """Load validation split, optionally mixing monolingual validation slices for joint eval_loss selection."""
    strip_unk_labels = bool(data_cfg.get("strip_unk_labels", True))
    primary_eval = load_asr_split(
        dataset_name=data_cfg.get("eval_dataset", "ascend"),
        split=data_cfg.get("eval_split", "validation"),
        max_samples=32 if smoke_test else data_cfg.get("max_eval_samples"),
        seed=seed,
        datasets_cfg=datasets_cfg,
        strip_unk_labels=strip_unk_labels,
    )
    replay_specs = data_cfg.get("eval_replay_sources") or []
    if not replay_specs:
        return primary_eval

    from datasets import concatenate_datasets

    parts = [primary_eval]
    for spec in replay_specs:
        max_n = 8 if smoke_test else spec.get("max_samples")
        ds = load_asr_split(
            dataset_name=spec["dataset"],
            split=spec.get("split", "validation"),
            max_samples=max_n,
            seed=seed,
            optional=bool(spec.get("optional", False)),
            datasets_cfg=datasets_cfg,
            strip_unk_labels=strip_unk_labels,
        )
        if ds is not None and len(ds) > 0:
            logger.info("Loaded eval replay source '%s': %d samples", spec["dataset"], len(ds))
            parts.append(ds)

    return concatenate_datasets(parts) if len(parts) > 1 else primary_eval


def prepare_qwen3_manifests(
    cfg: dict[str, Any],
    smoke_test: bool = False,
    datasets_cfg: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Export identical CS + replay datasets as JSONL manifests compatible with QwenLM/Qwen3-ASR."""
    validate_train_config(cfg, "qwen3_asr")
    ds_cfg = datasets_cfg or resolve_datasets_config()
    data_cfg = cfg["data"]
    seed = int(cfg["training"].get("seed", 42))
    manifest_dir = Path(data_cfg.get("manifest_dir", "data/qwen3_manifests"))
    if smoke_test:
        manifest_dir = manifest_dir.parent / f"{manifest_dir.name}_smoke"

    train_ds = build_mixed_train_dataset(
        data_cfg,
        seed=seed,
        smoke_test_samples=64 if smoke_test else None,
        datasets_cfg=ds_cfg,
    )
    eval_ds = _load_qwen3_eval_dataset(
        data_cfg,
        seed=seed,
        smoke_test=smoke_test,
        datasets_cfg=ds_cfg,
    )

    train_manifest = export_jsonl_manifest(train_ds, manifest_dir, split_name="train")
    eval_manifest = export_jsonl_manifest(eval_ds, manifest_dir, split_name="val")
    return train_manifest, eval_manifest


def train_qwen3_asr_lora(
    cfg: dict[str, Any],
    smoke_test: bool = False,
    resume_from_checkpoint: str | None = None,
    export_manifests_only: bool = False,
    datasets_cfg: dict[str, Any] | None = None,
) -> Path:
    """Fine-tune Qwen3-ASR-0.6B with PEFT LoRA on the identical code-switching + replay mix."""
    if export_manifests_only:
        train_m, _ = prepare_qwen3_manifests(cfg, smoke_test=smoke_test, datasets_cfg=datasets_cfg)
        return train_m

    validate_train_config(cfg, "qwen3_asr")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    ds_cfg = datasets_cfg or resolve_datasets_config()
    model_cfg = cfg["model"]
    peft_cfg = cfg["peft"]
    data_cfg = cfg["data"]
    train_cfg = dict(cfg["training"])

    seed = int(train_cfg.get("seed", 42))
    base_model_id = model_cfg["base_model_id"]
    output_dir = Path(train_cfg["output_dir"])
    if smoke_test:
        output_dir = output_dir.parent / f"{output_dir.name}_smoke"
    output_dir.mkdir(parents=True, exist_ok=True)

    use_bf16 = bool(train_cfg.get("bf16", True)) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    model, processor, model_loader = _load_qwen3_model_and_processor(base_model_id, dtype=dtype)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "right"

    # Qwen3ASRForConditionalGeneration wraps the causal audio-LLM inside `.thinker`
    peft_target_name = "thinker" if hasattr(model, "thinker") else "root"
    train_module = model.thinker if hasattr(model, "thinker") else model

    use_grad_ckpt = bool(train_cfg.get("gradient_checkpointing", True)) or smoke_test
    if use_grad_ckpt:
        if hasattr(train_module, "gradient_checkpointing_enable"):
            train_module.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if hasattr(train_module, "enable_input_require_grads"):
            train_module.enable_input_require_grads()

    if hasattr(train_module, "config"):
        train_module.config.use_cache = False

    # The Trainer seeds only when it is constructed, which is after the adapter weights are drawn.
    set_seed(seed)

    lora_config = LoraConfig(
        r=int(peft_cfg.get("r", 32)),
        lora_alpha=int(peft_cfg.get("lora_alpha", 64)),
        lora_dropout=float(peft_cfg.get("lora_dropout", 0.05)),
        target_modules=list(
            peft_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
        ),
        bias="none",
        use_dora=bool(peft_cfg.get("use_dora", False)),
    )
    train_module = get_peft_model(train_module, lora_config)
    train_module.print_trainable_parameters()

    train_ds = build_mixed_train_dataset(
        data_cfg,
        seed=seed,
        smoke_test_samples=64 if smoke_test else None,
        datasets_cfg=ds_cfg,
    )
    eval_ds = _load_qwen3_eval_dataset(
        data_cfg,
        seed=seed,
        smoke_test=smoke_test,
        datasets_cfg=ds_cfg,
    )
    replay_names = [spec["dataset"] for spec in data_cfg.get("replay_sources") or []]
    eval_replay_names = [spec["dataset"] for spec in data_cfg.get("eval_replay_sources") or []]
    train_data = summarize_sources(train_ds, ds_cfg, replay_sources=replay_names)
    eval_data = summarize_sources(eval_ds, ds_cfg, replay_sources=eval_replay_names)

    train_bs = int(train_cfg.get("per_device_train_batch_size", 4))
    eval_bs = int(train_cfg.get("per_device_eval_batch_size", 4))
    grad_acc = int(train_cfg.get("gradient_accumulation_steps", 8))
    if smoke_test:
        train_bs = min(train_bs, 2)
        eval_bs = min(eval_bs, 4)
        grad_acc = 2

    load_best = bool(train_cfg.get("load_best_model_at_end", True))
    eval_steps = 5 if smoke_test else int(train_cfg.get("eval_steps", 200))
    save_steps = 5 if smoke_test else int(train_cfg.get("save_steps", eval_steps))
    if load_best and save_steps % eval_steps != 0:
        save_steps = eval_steps

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=train_bs,
        per_device_eval_batch_size=eval_bs,
        gradient_accumulation_steps=grad_acc,
        learning_rate=float(train_cfg.get("learning_rate", 1e-4)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.05)),
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "cosine")),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        num_train_epochs=1 if smoke_test else float(train_cfg.get("num_train_epochs", 3)),
        max_steps=10 if smoke_test else int(train_cfg.get("max_steps", -1)),
        bf16=use_bf16,
        fp16=(not use_bf16) and torch.cuda.is_available(),
        gradient_checkpointing=use_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_grad_ckpt else None,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        logging_steps=2 if smoke_test else int(train_cfg.get("logging_steps", 25)),
        save_total_limit=int(train_cfg.get("save_total_limit", 2)),
        load_best_model_at_end=load_best,
        metric_for_best_model="eval_loss" if load_best else None,
        greater_is_better=False if load_best else None,
        label_names=["labels"],
        remove_unused_columns=False,
        report_to=train_cfg.get("report_to", "tensorboard"),
        seed=seed,
    )

    callbacks = []
    patience = train_cfg.get("early_stopping_patience")
    if patience is not None and not smoke_test and load_best:
        from transformers import EarlyStoppingCallback

        callbacks.append(EarlyStoppingCallback(early_stopping_patience=int(patience)))

    trainer = Trainer(
        model=train_module,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=Qwen3ASRLoRACollator(processor=processor),
        callbacks=callbacks,
    )

    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    adapter_dir = output_dir / "best_adapter"
    trainer.model.save_pretrained(adapter_dir)
    if hasattr(processor, "save_pretrained"):
        processor.save_pretrained(adapter_dir)

    write_train_summary(
        output_dir,
        cfg=cfg,
        seed=seed,
        smoke_test=smoke_test,
        resume_from_checkpoint=resume_from_checkpoint,
        train_data=train_data,
        eval_data=eval_data,
        state=trainer.state,
        metrics=train_result.metrics,
        details={
            "peft_target": peft_target_name,
            "model_loader": model_loader,
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "best_metric_eval_loss": trainer.state.best_metric,
            "adapter_dir": str(adapter_dir),
        },
    )
    logger.info(
        "Saved Qwen3-ASR LoRA adapter (%s) to %s (best_eval_loss=%s, ckpt=%s)",
        peft_target_name,
        adapter_dir,
        trainer.state.best_metric,
        trainer.state.best_model_checkpoint,
    )
    return adapter_dir
