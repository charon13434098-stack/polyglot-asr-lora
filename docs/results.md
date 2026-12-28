# Polyglot ASR Evaluation Results

> Updated with verified **Stage 1 Zero-Shot Baselines**, **Stage 2 Whisper LoRA Ablations**, **Stage 3 Whisper DoRA Ablation**, **Stage 4 Qwen3-ASR LoRA (`exp5` & `exp5b`)**, and **Stage 5 CTranslate2 INT8 Export** (`CAiRE/ASCEND` test n=1,315 + `google/fleurs` ZH/JA/EN n=350 each).
> All metrics use unified NFKC + OpenCC `t2s` text normalization ([normalizer.py](../src/polyglot_asr/metrics/normalizer.py)).

## Main Ablation Table

| Model / Experiment | Method / Scope | Replay | ASCEND MER ↓ | ASCEND CJK / EN ↓ | FLEURS-ZH CER ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER ↓ | Bootstrap vs. Base (ASCEND) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `whisper-large-v3-turbo-zero-shot` | Zero-shot (809M) | — | 20.07% | 18.17% / 43.48% | **8.56%** | 6.10% | 4.76% | baseline (`RTF 0.0273`) |
| `qwen3-asr-0.6b-zero-shot` | Zero-shot (600M) | — | 11.34% | 9.64% / 26.39% | **7.55%** | 9.00% | 4.77% | baseline (`RTF 0.0381`) |
| `exp1_whisper_lora_attn` | Whisper LoRA (`q,v`) | 0% | 13.08% | 12.00% / 22.32% | 11.53% | 5.41% | 7.30% | **-34.81% rel** ($p = 0.006$) |
| `exp2_whisper_lora_all` | Whisper LoRA (`all-linear`) | 15% | 10.97% | 9.74% / **21.21%** | 10.17% | 4.64% | 4.74% | **-45.34% rel** ($p < 0.001$) |
| `exp2_whisper_lora_all-ct2-int8` | Merged `exp2` → CT2 `int8` (782 MB) | 15% | 10.84% | — | 10.05% | **4.52%** | **4.65%** | **-0.13% vs. HF `bf16`** (lossless INT8) |
| `exp3_whisper_dora_replay` | Whisper DoRA (`all-linear`) | 15% | 11.02% | 9.77% / 21.44% | 9.93% | 4.68% | 5.00% | **-45.08% rel** ($p < 0.001$); vs. `exp2`: +0.05% ($p = 0.806$, n.s.) |
| `exp5_qwen3_asr_lora` | Qwen3-ASR LoRA (`thinker`, `r=32`, `lr=1e-4`) | 20% | 10.01% | 8.12% / 22.32% | 16.72% | 11.62% | 5.09% | **-11.69% rel**, CI `[-1.98, -0.66]` ($p < 0.001$) |
| `exp5b_qwen3_asr_lora_reg` | Qwen3-ASR LoRA (`thinker`, `r=16`, `lr=2e-5`, joint val) | 25% | **9.83%** | **7.85%** / 22.92% | 21.12% | 13.16% | *pending log* | **-13.31% rel** ($p < 0.001$); vs. `exp5`: -0.18% ($p = 0.42$, n.s.) |

### Verified Key Findings
1. **Embedded English rescued on Whisper (-51.2% relative)**: Whisper-turbo's code-switching bottleneck was embedded English (`43.48% EN WER`). All-linear LoRA + 15% replay (`exp2`) slashed `EN WER` from **43.48% → 21.21%** and overall `ASCEND MER` from **20.07% → 10.97%** (**-45.34% relative**, $p < 0.001$), **surpassing zero-shot `Qwen3-ASR-0.6B` (`11.34%`)** while preserving Japanese (`6.10% → 4.64%`) and English (`4.76% → 4.74%`).
2. **DoRA yields no statistically significant gain over all-linear LoRA (`exp3` vs. `exp2`)**: Under identical 15% replay and all-linear targets (`train_loss=0.3045`, 1,053 steps on A100 at `4.79 s/step` with `batch=8×4` and `gradient_checkpointing=False`), DoRA reached `11.02%` ASCEND MER vs. LoRA's `10.97%` (**+0.05% diff, paired bootstrap $p = 0.806$, not significant**), with virtually identical monolingual preservation (`ZH 9.93% / JA 4.68% / EN 5.00%`). Combined with DoRA's severe micro-batch overhead when `gradient_checkpointing=True` (16× column-norm recomputation per step, >29 s/step on L4 vs. 4.4 s/step for LoRA), **standard all-linear LoRA (`exp2`) is the clear Whisper winner** for this data regime.
3. **Cross-architecture forgetting persists on Qwen3-ASR even under aggressive regularization (`exp5` → `exp5b`)**:
   * `exp5b` (`lr=2e-5`, `r=16`, `25%` replay, joint CS + FLEURS validation, best at `checkpoint-700` / 796 steps) pushed `ASCEND MER` below 10% for the first time (**`9.83%`**, CJK `7.85%` / EN `22.92%`, **-13.31% rel** vs. Qwen baseline, $p < 0.001$; vs. `exp5` -0.18%, $p = 0.42$ n.s.).
   * Crucially, **stronger regularization and higher FLEURS replay did NOT cure monolingual regression**—`FLEURS-ZH` degraded further (`16.72% → 21.12%`) and `FLEURS-JA` degraded (`11.62% → 13.16%`), ruling out naive learning-rate overfitting as the sole cause. Inspecting saved `exp5`/`exp5b` prediction JSONLs (`polyglot-asr analyze`) is the next diagnostic step to isolate whether this stems from `qwen_asr` prompt/target formatting, length truncation, or frozen-encoder thinker drift.
4. **Lossless INT8 CTranslate2 quantization on champion `exp2`**: Merging `exp2` (1.6 GB HF FP16) and quantizing to CTranslate2 `int8` cuts disk footprint by **>50% (`782 MB`)** while *improving* across all four test suites (`ASCEND 10.84%` vs. `10.97%`, `FLEURS ZH 10.05% / JA 4.52% / EN 4.65%` via beam=5 decoding).

## Local Edge Deployment Benchmark (Post-Merge `exp2_whisper_lora_all`)

| Export Format | Hardware | Precision | Disk Size (MB) | ASCEND MER ↓ | FLEURS ZH / JA / EN ↓ | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `faster-whisper` (CTranslate2) | Colab GPU (CUDA) | `int8` | **782 MB** | **10.84%** | **10.05% / 4.52% / 4.65%** | *see eval log* |
| `faster-whisper` (CTranslate2) | Apple M1 CPU | `int8` | **782 MB** | *Stage 5 local* | *—* | *Stage 5 local* |
| `mlx-whisper` | Apple M1 Metal | `float16` / `4-bit` | *Stage 5 local* | *Stage 5 local* | *—* | *Stage 5 local* |
