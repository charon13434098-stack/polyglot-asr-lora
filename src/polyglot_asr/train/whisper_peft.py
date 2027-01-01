"""Whisper-large-v3-turbo PEFT trainer supporting LoRA, DoRA, PiSSA, SpecAugment, and MER selection."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

from polyglot_asr.config import resolve_datasets_config, validate_train_config
from polyglot_asr.data.collator import DataCollatorSpeechSeq2SeqWithPadding
from polyglot_asr.data.languages import utterance_language
from polyglot_asr.data.loaders import load_asr_split
from polyglot_asr.data.mixer import build_mixed_train_dataset, summarize_sources
from polyglot_asr.metrics.mer import compute_mer
from polyglot_asr.metrics.normalizer import TextNormalizer
from polyglot_asr.train.summary import write_train_summary

logger = logging.getLogger(__name__)

# What the decoder is taught to emit before the transcript:
# * language_task: <|startoftranscript|><|zh|><|transcribe|><|notimestamps|>, the prompt Whisper is
#   decoded with at evaluation time.
# * sot_notimestamps: <|startoftranscript|><|notimestamps|>, without language or task. The archived
#   runs exp1-exp3 were trained this way; their effect on accuracy was not measured separately.
DECODER_PREFIXES = ("language_task", "sot_notimestamps")


def encode_labels(
    tokenizer,
    texts: list[str],
    sources: list[str],
    decoder_prefix: str,
    max_length: int,
) -> list[list[int]]:
    """Tokenize transcripts behind the decoder prefix selected by ``model.decoder_prefix``."""
    if decoder_prefix == "sot_notimestamps":
        return tokenizer(texts, truncation=True, max_length=max_length).input_ids
    if decoder_prefix != "language_task":
        raise ValueError(f"Unknown decoder_prefix {decoder_prefix!r}; use one of {DECODER_PREFIXES}")
    labels = []
    for text, source in zip(texts, sources):
        tokenizer.set_prefix_tokens(
            language=utterance_language(source, text), task="transcribe", predict_timestamps=False
        )
        labels.append(tokenizer(text, truncation=True, max_length=max_length).input_ids)
    return labels


def _prepare_adapter(model, config, output_dir: Path, resume_from_checkpoint):
    """Keep the original PiSSA factors so export never reruns randomized SVD."""
    from peft import get_peft_model

    if not str(config.init_lora_weights).lower().startswith("pissa"):
        return get_peft_model(model, config), None

    initial = output_dir / "pissa_initial"
    if resume_from_checkpoint:
        import torch
        from peft import LoraConfig, PeftModel
        from peft.tuners.lora import LoraLayer

        if (
            Path(resume_from_checkpoint).resolve().parent != output_dir.resolve()
            or not (initial / "adapter_config.json").is_file()
        ):
            raise ValueError(
                "Resume PiSSA from a checkpoint alongside its original pissa_initial"
            )
        # Restore W - B0 A0 before Trainer loads the checkpoint's trained factors.
        saved = LoraConfig.from_pretrained(str(initial))
        saved.init_lora_weights = True
        model = PeftModel.from_pretrained(
            model, str(initial), config=saved, is_trainable=True
        )
        with torch.no_grad():
            for layer in model.modules():
                if isinstance(layer, LoraLayer):
                    layer.get_base_layer().weight.sub_(
                        layer.get_delta_weight("default")
                    )
        saved.init_lora_weights = config.init_lora_weights
    else:
        initial.mkdir(exist_ok=False)
        model = get_peft_model(model, config)
        model.save_pretrained(initial)
    return model, initial


def _save_adapter(model, adapter_dir: Path, initial: Path | None) -> None:
    if initial is None:
        model.save_pretrained(adapter_dir)
        return
    init = model.peft_config["default"].init_lora_weights
    model.save_pretrained(
        adapter_dir, path_initial_model_for_weight_conversion=str(initial)
    )
    config = json.loads(
        (adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
    )
    if config.get("init_lora_weights") is not True:
        raise RuntimeError(
            "PEFT did not convert PiSSA to LoRA. Check the installed PEFT version."
        )
    (adapter_dir / "pissa_conversion_meta.json").write_text(
        json.dumps(
            {
                "init_lora_weights": init,
                "initial_adapter": initial.name,
                "converted_to": "lora",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_whisper_peft(
    cfg: dict[str, Any],
    smoke_test: bool = False,
    resume_from_checkpoint: str | None = None,
    datasets_cfg: dict[str, Any] | None = None,
) -> Path:
    """Train a Whisper PEFT adapter (LoRA / DoRA / PiSSA) from a YAML config dict."""
    validate_train_config(cfg, "whisper")

    import torch
    from peft import LoraConfig
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        set_seed,
    )

    ds_cfg = datasets_cfg or resolve_datasets_config()
    model_cfg = cfg["model"]
    peft_cfg = cfg["peft"]
    data_cfg = cfg["data"]
    train_cfg = dict(cfg["training"])

    seed = int(train_cfg.get("seed", 42))
    base_model_id = model_cfg["base_model_id"]
    decoder_prefix = str(model_cfg.get("decoder_prefix", "language_task"))
    if decoder_prefix not in DECODER_PREFIXES:
        raise ValueError(f"Unknown decoder_prefix {decoder_prefix!r}; use one of {DECODER_PREFIXES}")

    output_dir = Path(train_cfg["output_dir"])
    if smoke_test:
        output_dir = output_dir.parent / f"{output_dir.name}_smoke"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Whisper processor & base model (FP32 master weights + AMP bf16): %s", base_model_id)
    processor = WhisperProcessor.from_pretrained(base_model_id)
    # Keep FP32 master weights (~3.2 GB) so AMP bf16 updates never underflow in LoRA/DoRA/PiSSA
    model = WhisperForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch.float32,
    )

    # Critical for code-switching: do NOT lock decoder to a single language token
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.suppress_tokens = []
    model.config.use_cache = False

    if model_cfg.get("freeze_feature_encoder", True) and hasattr(model, "freeze_encoder"):
        # Freeze only the conv feature extractor stem, not the transformer encoder layers
        for param in model.model.encoder.conv1.parameters():
            param.requires_grad = False
        for param in model.model.encoder.conv2.parameters():
            param.requires_grad = False

    if model_cfg.get("apply_spec_augment", True):
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = float(model_cfg.get("mask_time_prob", 0.05))
        model.config.mask_feature_prob = float(model_cfg.get("mask_feature_prob", 0.05))

    use_grad_ckpt = bool(train_cfg.get("gradient_checkpointing", True)) or smoke_test
    if use_grad_ckpt:
        # Ensure gradients flow into BOTH encoder and decoder LoRA layers when checkpointing is enabled
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "model") and hasattr(model.model, "encoder") and hasattr(model.model.encoder, "conv2"):
            def _make_encoder_outputs_require_grad(_module, _args, output):
                output.requires_grad_(True)

            model.model.encoder.conv2.register_forward_hook(_make_encoder_outputs_require_grad)

    lora_config = LoraConfig(
        r=int(peft_cfg.get("r", 32)),
        lora_alpha=int(peft_cfg.get("lora_alpha", 64)),
        lora_dropout=float(peft_cfg.get("lora_dropout", 0.05)),
        target_modules=list(peft_cfg.get("target_modules", ["q_proj", "v_proj"])),
        bias="none",
        use_dora=bool(peft_cfg.get("use_dora", False)),
        init_lora_weights=peft_cfg.get("init_lora_weights", True),
    )
    # The Trainer seeds only when it is constructed, which is after the adapter weights are drawn.
    set_seed(seed)
    model, initial_adapter = _prepare_adapter(
        model, lora_config, output_dir, resume_from_checkpoint
    )
    model.print_trainable_parameters()

    # Load datasets (smoke_test limits sample count so validation completes in ~2 minutes on T4/L4)
    smoke_n = 64 if smoke_test else None
    train_ds = build_mixed_train_dataset(
        data_cfg,
        seed=seed,
        smoke_test_samples=smoke_n,
        datasets_cfg=ds_cfg,
    )
    eval_ds = load_asr_split(
        dataset_name=data_cfg.get("eval_dataset", "ascend"),
        split=data_cfg.get("eval_split", "validation"),
        max_samples=32 if smoke_test else data_cfg.get("max_eval_samples"),
        seed=seed,
        datasets_cfg=ds_cfg,
        strip_unk_labels=bool(data_cfg.get("strip_unk_labels", True)),
    )
    replay_names = [spec["dataset"] for spec in data_cfg.get("replay_sources") or []]
    train_data = summarize_sources(train_ds, ds_cfg, replay_sources=replay_names)
    eval_data = summarize_sources(eval_ds, ds_cfg)

    max_label_length = int(data_cfg.get("max_label_length", 256))
    # encode_labels changes the tokenizer's prefix per utterance; the copy keeps the saved processor as loaded.
    label_tokenizer = copy.deepcopy(processor.tokenizer)
    example_ids = encode_labels(
        label_tokenizer, ["test"], [next(iter(train_data["sources"]))], decoder_prefix, max_label_length
    )[0]
    label_example = processor.tokenizer.convert_ids_to_tokens(example_ids)
    logger.info("Training labels look like %s (decoder_prefix=%s)", label_example, decoder_prefix)

    # On-the-fly transform avoids writing gigabytes of log-Mel spectrograms to Colab disk
    def _transform_batch(batch: dict[str, Any]) -> dict[str, Any]:
        arrays = [a["array"] for a in batch["audio"]]
        feats = processor.feature_extractor(
            arrays,
            sampling_rate=16000,
        ).input_features
        labels = encode_labels(
            label_tokenizer, batch["text"], batch["source"], decoder_prefix, max_label_length
        )
        return {"input_features": feats, "labels": labels}

    train_ds = train_ds.with_transform(_transform_batch)
    eval_ds = eval_ds.with_transform(_transform_batch)

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=int(model.config.decoder_start_token_id),
        max_label_length=max_label_length,
    )

    normalizer = TextNormalizer(convert_t2s=True, lowercase=True, strip_punctuation=True)

    def _compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        mer = compute_mer(label_str, pred_str, normalizer=normalizer)
        return {"mer": round(mer * 100.0, 4)}

    use_bf16 = bool(train_cfg.get("bf16", True)) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = (not use_bf16) and torch.cuda.is_available()
    train_bs = int(train_cfg.get("per_device_train_batch_size", 8))
    eval_bs = int(train_cfg.get("per_device_eval_batch_size", 8))
    grad_acc = int(train_cfg.get("gradient_accumulation_steps", 4))
    if smoke_test:
        train_bs = min(train_bs, 4)
        eval_bs = min(eval_bs, 8)
        grad_acc = 2

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=train_bs,
        per_device_eval_batch_size=eval_bs,
        gradient_accumulation_steps=grad_acc,
        learning_rate=float(train_cfg.get("learning_rate", 1e-4)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.08)),
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "cosine")),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        num_train_epochs=1 if smoke_test else float(train_cfg.get("num_train_epochs", 3)),
        max_steps=10 if smoke_test else int(train_cfg.get("max_steps", -1)),
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=use_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_grad_ckpt else None,
        eval_strategy="steps",
        eval_steps=5 if smoke_test else int(train_cfg.get("eval_steps", 200)),
        save_strategy="steps",
        save_steps=5 if smoke_test else int(train_cfg.get("save_steps", 200)),
        logging_steps=2 if smoke_test else int(train_cfg.get("logging_steps", 25)),
        save_total_limit=int(train_cfg.get("save_total_limit", 2)),
        predict_with_generate=True,
        generation_max_length=max_label_length,
        load_best_model_at_end=True,
        metric_for_best_model="mer",
        greater_is_better=False,
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=0 if smoke_test else int(train_cfg.get("dataloader_num_workers", 4)),
        report_to=train_cfg.get("report_to", "tensorboard"),
        seed=seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        compute_metrics=_compute_metrics,
        processing_class=processor.feature_extractor,
    )

    logger.info("Starting Whisper PEFT training (%s, smoke_test=%s)...", peft_cfg.get("method"), smoke_test)
    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    adapter_dir = output_dir / "best_adapter"
    _save_adapter(model, adapter_dir, initial_adapter)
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
            "decoder_prefix": decoder_prefix,
            "label_example": label_example,
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "best_metric_mer_pct": trainer.state.best_metric,
            "adapter_dir": str(adapter_dir),
        },
    )
    logger.info("Saved best adapter to %s (best MER=%.2f%%)", adapter_dir, trainer.state.best_metric or -1.0)
    return adapter_dir
