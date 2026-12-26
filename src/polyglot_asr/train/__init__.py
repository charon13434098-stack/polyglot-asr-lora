"""Training entry points for Whisper PEFT (LoRA/DoRA/PiSSA) and Qwen3-ASR LoRA."""

from polyglot_asr.train.qwen3_asr_lora import train_qwen3_asr_lora
from polyglot_asr.train.whisper_peft import train_whisper_peft

__all__ = [
    "train_qwen3_asr_lora",
    "train_whisper_peft",
]
