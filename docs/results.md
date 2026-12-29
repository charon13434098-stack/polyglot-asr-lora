# Polyglot ASR Evaluation Results

> Final verified results across **Stage 1 Zero-Shot Baselines**, **Stage 2 Whisper LoRA Ablations**, **Stage 3 Whisper DoRA Ablation**, **Stage 4 Qwen3-ASR LoRA (`exp5` → `exp5b` → `exp5c` root-cause closure)**, and **Stage 5 Edge Exports (Colab CT2 INT8 + Apple M1 MLX FP16 / 4-bit)** (`CAiRE/ASCEND` test + `google/fleurs` ZH/JA/EN n=350 each).
> All metrics use unified NFKC + OpenCC `t2s` text normalization ([normalizer.py](../src/polyglot_asr/metrics/normalizer.py)).

## Main Ablation Table

| Model / Experiment | Method / Scope | Replay | ASCEND MER ↓ | ASCEND CJK / EN ↓ | FLEURS-ZH CER ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER ↓ | Bootstrap vs. Base (ASCEND) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `whisper-large-v3-turbo-zero-shot` | Zero-shot (809M) | — | 20.07% | 18.17% / 43.48% | 8.56% | 6.10% | 4.76% | baseline (`RTF 0.0273`) |
| `qwen3-asr-0.6b-zero-shot` | Zero-shot (600M) | — | 11.34% | 9.64% / 26.39% | 7.55% | 9.00% | 4.77% | baseline (`RTF 0.0381`) |
| `exp1_whisper_lora_attn` | Whisper LoRA (`q,v`) | 0% | 13.08% | 12.00% / 22.32% | 11.53% | 5.41% | 7.30% | **-34.81% rel** ($p = 0.006$) |
| `exp2_whisper_lora_all` | Whisper LoRA (`all-linear`) | 15% | 10.97% | 9.74% / **21.21%** | 10.17% | 4.64% | 4.74% | **-45.34% rel** ($p < 0.001$) |
| `exp2_whisper_lora_all-ct2-int8` | Merged `exp2` → CT2 `int8` (782 MB) | 15% | 10.84% | — | 10.05% | **4.52%** | 4.65% | **-0.13% vs. HF `bf16`** (lossless INT8) |
| `exp3_whisper_dora_replay` | Whisper DoRA (`all-linear`) | 15% | 11.02% | 9.77% / 21.44% | 9.93% | 4.68% | 5.00% | **-45.08% rel** ($p < 0.001$); vs. `exp2`: +0.05% ($p = 0.806$, n.s.) |
| `exp5_qwen3_asr_lora` | Qwen3-ASR LoRA (`r=32`, `lr=1e-4`, `transcription`) | 20% | 10.01% | 8.12% / 22.32% | 16.72% | 11.62% | 5.09% | **-11.69% rel**, CI `[-1.98, -0.66]` ($p < 0.001$) |
| `exp5b_qwen3_asr_lora_reg` | Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `transcription`) | 25% | 9.83% | 7.85% / 22.92% | 21.12% | 13.16% | 5.08% | **-13.31% rel** ($p < 0.001$); vs. `exp5`: -0.18% ($p = 0.42$, n.s.) |
| **`exp5c_qwen3_asr_lora_raw`** | **Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `raw_transcription`)** | **25%** | **9.75%** | **7.71%** / 23.24% | **6.28%** | 8.05% | **4.47%** | **-14.01% rel** ($p < 0.001$); vs. `exp5b`: -0.08% ($p = 0.608$, n.s.) |

### Verified Key Findings
1. **Embedded English rescued on Whisper (-51.2% relative)**: Whisper-turbo's code-switching bottleneck was embedded English (`43.48% EN WER`). All-linear LoRA + 15% replay (`exp2`) slashed `EN WER` from **43.48% → 21.21%** and overall `ASCEND MER` from **20.07% → 10.97%** (**-45.34% relative**, $p < 0.001$), **surpassing zero-shot `Qwen3-ASR-0.6B` (`11.34%`)** while improving Japanese (`6.10% → 4.64%`) and holding English (`4.76% → 4.74%`).
2. **DoRA yields no statistically significant gain over all-linear LoRA (`exp3` vs. `exp2`)**: Under identical 15% replay and all-linear targets (`train_loss=0.3045`, 1,053 steps on A100 at `4.79 s/step` with `batch=8×4` and `gradient_checkpointing=False`), DoRA reached `11.02%` ASCEND MER vs. LoRA's `10.97%` (**+0.05% diff, paired bootstrap $p = 0.806$, not significant**), with virtually identical monolingual preservation (`ZH 9.93% / JA 4.68% / EN 5.00%`). Combined with DoRA's severe micro-batch overhead when `gradient_checkpointing=True` (16× column-norm recomputation per step, >29 s/step on L4 vs. 4.4 s/step for LoRA), **standard all-linear LoRA (`exp2`) is the clear Whisper winner** for this data regime.
3. **Closed-loop root-cause proof on Qwen3-ASR (`exp5` → `exp5b` → `exp5c`): FLEURS character-spacing BPE corruption**:
   * **Symptom**: Even after cutting LR 5× (`1e-4 → 2e-5`), halving rank (`32 → 16`), raising FLEURS replay (`20% → 25%`), and adding joint validation (`exp5b`), `FLEURS-ZH` degraded *further* (`16.72% → 21.12%`) and `FLEURS-JA` degraded (`11.62% → 13.16%`), ruling out naive overfitting.
   * **Forensic diagnosis**: Inspecting saved `exp5b` predictions revealed that `google/fleurs` (`cmn_hans_cn`) puts space-separated single Chinese characters in `transcription` (**98.3% = 344/350** utterances, e.g., `"月 球 的 表 面..."`). Training Qwen3-ASR's BPE LLM `thinker` on `transcription` caused it to emit space-delimited Chinese on **98.6% (345/350)** of `fleurs_zh_test` predictions (vs. `0.0%` on `ascend_test`), shattering multi-character Chinese BPE tokens (`S = 1,738`) and triggering mid-UTF-8 truncation (`` on 8 long clips).
   * **Controlled verification (`exp5c`)**: Changing *only* `text_column: transcription → raw_transcription` in `configs/datasets.yaml` (guarded by a unit test in `tests/test_config_and_mixer.py`) completely reversed the regression and **beat the Qwen3-ASR zero-shot baseline on every single benchmark**:
     * `ASCEND MER`: **9.75%** (CJK `7.71%` / EN `23.24%`, **-14.01% rel** vs. base, $p < 0.001$; vs. `exp5b` -0.08%, $p = 0.608$ n.s., confirming ASCEND had zero spacing corruption)
     * `FLEURS-ZH CER`: **`21.12% → 6.28%`** (**-14.84 pp**, beating Qwen base `7.55%` and Whisper base `8.56%` — overall best)
     * `FLEURS-JA CER`: **`13.16% → 8.05%`** (**-5.11 pp**, beating Qwen base `9.00%`)
     * `FLEURS-EN WER`: **`5.08% → 4.47%`** (**-0.61 pp**, beating both Qwen `4.77%` and Whisper `4.76%` — overall best)
4. **Lossless edge compression on champion `exp2` (Colab CT2 INT8 + Apple M1 MLX 4-bit)**:
   * **Colab full-test (`n=1,315`)**: Merging `exp2` (1.6 GB HF FP16) and quantizing to CTranslate2 `int8` cuts disk footprint by **~50% (`819 MB` decimal / `781 MiB`)** while *improving* across all four suites (`ASCEND 10.84%` vs. `10.97%`, `FLEURS ZH 10.05% / JA 4.52% / EN 4.65%`).
   * **Apple M1 paired local benchmark (`ASCEND-30`, 30 real test clips, `83.4s` total audio, isolated worker processes)**:
     * `mlx-whisper` on Metal GPU runs **2.63× faster** than `faster-whisper` on M1 CPU (`RTF 1.001` vs. `2.636` on short ~2.8s utterances that Whisper pads to 30s Mel windows).
     * `mlx-whisper 4-bit` shrinks disk size by **71.3%** (`463.5 MB` vs. `1,614.0 MB` FP16) and cuts Peak RSS by **43.1%** (`704.6 MB` vs. `1,238.9 MB`), with **no statistically significant accuracy loss** vs. MLX FP16 (`13.53%` vs. `13.20%`, +0.33%, paired bootstrap $p = 0.796$).
     * `faster-whisper` CT2 INT8 (`beam=5`) achieved `10.89%` on `ASCEND-30` (matching Colab full-test `10.84%`); difference vs. greedy `mlx-whisper float16` (`13.20%`) was not statistically significant on `n=30` ($p = 0.29$).

## Local Edge Deployment Benchmark (Post-Merge `exp2_whisper_lora_all`)

Measured locally on **Apple M1** (`polyglot-asr benchmark-edge`, isolated per-engine processes, `temperature=0`, `output_consistent=True` for all 3 engines) over 30 real `CAiRE/ASCEND` test utterances (`83.42s` total audio, ~2.8s/clip):

| Export Format | Hardware | Precision | Disk Size (MB) | Cold Load (s) | Peak RSS (MB) | ASCEND-30 MER ↓ | CJK / EN ↓ | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `faster-whisper` (CT2) | Colab GPU (CUDA, full `n=1,315`) | `int8` | 819.1 | — | — | **10.84%** *(full test)* | — | — |
| `faster-whisper` (CT2) | Apple M1 CPU (`beam=5`) | `int8` | 819.1 | **0.49** | 1,454.6 | **10.89%** | **8.47% / 25.45%** | 2.6362 |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `float16` | 1,614.0 | 1.98 | 1,238.9 | 13.20% | 10.89% / 27.27% | **1.0007** |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `4-bit` | **463.5** | 1.18 | **704.6** | 13.53% | 10.48% / 30.91% | 1.0668 |

> **Paired Bootstrap on `ASCEND-30`**: `MLX 4-bit` vs. `MLX FP16` = +0.33% ($p = 0.796$, n.s., 95% CI `[-0.73, +1.42]`); `MLX FP16` vs. `CT2 INT8` = +2.31% ($p = 0.290$, n.s., 95% CI `[-0.58, +8.20]`).
