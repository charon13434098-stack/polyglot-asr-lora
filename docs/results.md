# Polyglot ASR Evaluation Results

> Updated with verified **Stage 1 Zero-Shot Full Baselines** (Colab L4, `CAiRE/ASCEND` test n=1,315 + `google/fleurs` ZH/JA/EN n=350 each).
> All metrics use unified NFKC + OpenCC `t2s` text normalization ([normalizer.py](../src/polyglot_asr/metrics/normalizer.py)).

## Main Ablation Table

| Model / Experiment | Method / Scope | Replay | ASCEND MER ↓ | ASCEND CJK / EN ↓ | FLEURS-ZH CER ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER ↓ | Avg Halluc. ↓ | Avg RTF ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `whisper-large-v3-turbo-zero-shot` | Zero-shot (809M) | — | **20.07%** | 18.17% / **43.48%** | 8.56% | **6.10%** | **4.76%** | 0.07% | **0.0273** |
| `qwen3-asr-0.6b-zero-shot` | Zero-shot (600M) | — | **11.34%** | 9.64% / 26.39% | **7.55%** | 9.00% | 4.77% | **0.00%** | 0.0381 |
| `exp1_whisper_lora_attn` | Whisper LoRA (`q,v`) | 0% | *Stage 2* | *Stage 2* | *Stage 2* | *Stage 2* | *Stage 2* | *Stage 2* | *Stage 2* |
| `exp2_whisper_lora_all` | Whisper LoRA (all-linear) | 15% | *Stage 2* | *Stage 2* | *Stage 2* | *Stage 2* | *Stage 2* | *Stage 2* | *Stage 2* |
| `exp3_whisper_dora_replay` | Whisper DoRA (all-linear) | 15% | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* |
| `exp4_whisper_pissa_replay` | Whisper PiSSA (all-linear) | 15% | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* |
| `exp5_qwen3_asr_lora` | Qwen3-ASR LoRA | 20% | *Stage 4* | *Stage 4* | *Stage 4* | *Stage 4* | *Stage 4* | *Stage 4* | *Stage 4* |

### Key Stage 1 Findings (Driving Stage 2–4 Design)
1. **Whisper-large-v3-turbo's code-switching bottleneck is overwhelmingly embedded English (`43.48% EN WER` vs. `18.17% CJK CER`)**, even though it is faster (`RTF 0.0273`) and stronger on Japanese (`6.10%` vs. `9.00%`). Stage 2–3 tests whether all-linear LoRA/DoRA/PiSSA + 15% FLEURS replay can rescue Whisper's embedded English recognition without sacrificing its Japanese advantage.
2. **Qwen3-ASR-0.6B leads zero-shot code-switching by 8.73 MER points (`11.34%` vs. `20.07%`) with `0.00%` hallucination**, yet trails Whisper on Japanese (`9.00%` vs. `6.10%`) and still loses `26.39%` on embedded English words. Stage 4 tests whether LoRA with ZH/JA/EN replay (20%) pushes Qwen3-ASR below `10%` ASCEND MER while closing its Japanese gap.

## Local Edge Deployment Benchmark (Post-Merge)

| Export Format | Hardware | Precision | Disk Size (MB) | ASCEND MER ↓ | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `faster-whisper` (CTranslate2) | Colab L4 / Local CPU | `int8_float16` / `int8` | *Stage 5* | *Stage 5* | *Stage 5* |
| `mlx-whisper` | Apple Silicon Mac | `float16` / `4-bit` | *Stage 5* | *Stage 5* | *Stage 5* |
