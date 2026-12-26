# Polyglot ASR Evaluation Results

> Auto-generated or updated via `polyglot-asr merge-reports outputs/*/eval_summary.json -o docs/results.md`.
> All metrics use unified NFKC + OpenCC `t2s` text normalization (`src/polyglot_asr/metrics/normalizer.py`).

## Main Ablation Table

| Model / Experiment | Method / Scope | Replay | ASCEND MER ↓ | SwitchLingua-JP MER ↓ | FLEURS-ZH CER ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER ↓ | Avg Halluc. ↓ | Avg RTF ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `whisper-large-v3-turbo-zero-shot` | Zero-shot | — | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `qwen3-asr-0.6b-zero-shot` | Zero-shot | — | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `exp1_whisper_lora_attn` | LoRA (`q,v`) | 0% | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `exp2_whisper_lora_all` | LoRA (all-linear) | 15% | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `exp3_whisper_dora_replay` | DoRA (all-linear) | 15% | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `exp4_whisper_pissa_replay` | PiSSA (all-linear) | 15% | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `exp5_qwen3_asr_lora` | Qwen3-ASR LoRA | 15% | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

## Local Edge Deployment Benchmark (Post-Merge)

| Export Format | Hardware | Precision | Disk Size (MB) | ASCEND MER ↓ | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `faster-whisper` (CTranslate2) | Colab L4 / Local CPU | `int8_float16` / `int8` | *TBD* | *TBD* | *TBD* |
| `mlx-whisper` | Apple Silicon Mac | `float16` / `4-bit` | *TBD* | *TBD* | *TBD* |
