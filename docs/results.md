# Polyglot ASR Evaluation Results

> Verified results across **Stage 1 Zero-Shot Baselines**, **Stage 2 Whisper LoRA Ablations**, **Stage 3 Whisper DoRA Ablation**, **Stage 4 Qwen3-ASR LoRA (`exp5` → `exp5b` → `exp5c`)**, and **Stage 5 Edge Exports (Colab CT2 INT8 + Apple M1 MLX FP16 / 4-bit)**.
> **Evaluation Scope**: `CAiRE/ASCEND` test (`1,315` raw → **`1,197` filtered** utterances after `0.5–30.0s` duration & non-empty text filtering) and `google/fleurs` ZH / JA / EN (`n = 350` each), under unified NFKC + OpenCC `t2s` normalization ([normalizer.py](../src/polyglot_asr/metrics/normalizer.py)).

## Main Ablation Table

| Model / Experiment | Method / Scope | Target Replay | ASCEND MER ↓ | ASCEND CJK / Latin-Num ↓ | FLEURS-ZH CER ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER ↓ | Paired Bootstrap vs. Base (`B=1,000`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `whisper-large-v3-turbo-zero-shot` | Zero-shot (809M) | — | 20.07% | 18.17% / 43.48% | 8.56% | 6.10% | 4.76% | baseline (`RTF 0.0273`) |
| `qwen3-asr-0.6b-zero-shot` | Zero-shot (600M) | — | 11.34% | 9.64% / 26.39% | 7.55% | 9.00% | 4.77% | baseline (`RTF 0.0381`) |
| `exp1_whisper_lora_attn` | Whisper LoRA (`q,v`) | 0% | 13.08% | 12.00% / 22.32% | 11.53% | 5.41% | 7.30% | **-34.81% rel** ($p = 0.006$) |
| `exp2_whisper_lora_all` | Whisper LoRA (`all-linear`) | 15% | 10.97% | 9.74% / **21.21%** | 10.17% | 4.64% | 4.74% | **-45.34% rel** ($p = 0.000$, $<0.002$) |
| `exp2_whisper_lora_all-ct2-int8` | Merged `exp2` → CT2 `int8` (`819.1 MB`, `beam=5`) | 15% | 10.84% | — | 10.05% | **4.52%** | 4.65% | -0.13 pp vs. HF `bf16` *(diff. decoder)* |
| `exp3_whisper_dora_replay` | Whisper DoRA (`all-linear`, `lr=8e-5`) | 15% | 11.02% | 9.77% / 21.44% | 9.93% | 4.68% | 5.00% | **-45.08% rel** ($p = 0.000$); vs. `exp2`: +0.05 pp ($p = 0.806$, n.s.) |
| `exp5_qwen3_asr_lora` | Qwen3-ASR LoRA (`r=32`, `lr=1e-4`, `transcription`) | 20% | 10.01% | 8.12% / 22.32% | 16.72% | 11.62% | 5.09% | **-11.69% rel**, CI `[-1.98, -0.66]` ($p = 0.000$) |
| `exp5b_qwen3_asr_lora_reg` | Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `transcription`) | 25% | 9.83% | 7.85% / 22.92% | 21.12% | 13.16% | 5.08% | **-13.31% rel** ($p = 0.000$); vs. `exp5`: -0.18 pp ($p = 0.42$, n.s.) |
| **`exp5c_qwen3_asr_lora_raw`** | **Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `raw_transcription`*)** | **25%** | **9.75%** | **7.71%** / 23.24% | **6.28%*** | 8.05%* | **4.47%*** | **-14.01% rel** ($p = 0.000$); vs. `exp5b`: -0.08 pp ($p = 0.608$, n.s.) |

> **Statistical & Methodological Notes**:
> * With `B = 1,000` bootstrap resamples, the smallest non-zero two-sided $p$-value step is `0.002`; `p = 0.000` denotes 0/1,000 sign-crossing draws under utterance-level resampling (capturing fixed-model sampling uncertainty, not multi-seed training variance).
> * `p > 0.05` (e.g., `exp3` vs. `exp2` $p = 0.806$, `MLX 4-bit` vs. `FP16` $p = 0.796$) means **no statistically significant difference was detected**, not formal statistical equivalence.
> * `*` In `exp5c`, switching `configs/datasets.yaml` `text_column` from `transcription` to `raw_transcription` updated both FLEURS training replay and default evaluation reference loading; see Finding #3 below for the exact evidentiary boundary and planned 2×2 fixed-reference cross-rescoring.

## Script-Stratified ASCEND Breakdown (Locally Audited `exp5b`, `n = 1,197`)

Because corpus-wide `ASCEND Latin/Numeric WER` pools both mixed-script utterances and monolingual English utterances in `CAiRE/ASCEND`, [mer.py](../src/polyglot_asr/metrics/mer.py) (`compute_script_strata`) isolates true code-switching utterances from single-script utterances:

| ASCEND Subset (`n = 1,197` filtered) | Utterances | Share | MER ↓ | CJK CER ↓ | Latin/Num WER ↓ | Latin/Num Ref Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CJK-only** | 591 | 49.4% | 7.29% | 7.21% | — | 0 |
| **True Code-Switched (CJK + Latin)** | 373 | 31.2% | 9.82% | 7.55% | **26.56%** | 945 (43.7%) |
| **Latin/Numeric-only** | 233 | 19.5% | 19.61% | — | 19.11% | 1,219 (56.3%) |
| **All Filtered Utterances** | **1,197** | **100%** | **9.83%** | **7.85%** | **22.92%** | **2,164 (100%)** |

*(Over half of ASCEND Latin reference tokens come from monolingual English utterances; reporting stratified metrics alongside overall MER prevents conflating monolingual English gains with intra-sentential code-switching gains.)*

### Verified Key Findings & Explicit Boundaries
1. **Substantial Whisper ASCEND gain (`20.07% → 10.97%`, -9.10 pp / -45.34% rel)**:
   * Whisper-turbo's primary error source on `ASCEND` was Latin/numeric recognition (`43.48%` corpus Latin WER), cut to `21.21%` under `exp2` (`all-linear` LoRA + 15% replay) while improving `FLEURS-JA` (`6.10% → 4.64%`) and holding `FLEURS-EN` (`4.76% → 4.74%`).
   * **Boundary**: `exp1` (`q,v`, 0% replay) and `exp2` (`all-linear`, 15% replay) changed both adapter scope and replay simultaneously, so their individual contributions are not factored here; additionally, `FLEURS-ZH` still regressed by `+1.61 pp` (`8.56% → 10.17%`), and `exp2` vs. zero-shot `Qwen3-ASR-0.6B` (`10.97%` vs. `11.34%`) was not directly paired-tested.
2. **DoRA showed no statistically significant gain over standard LoRA (`exp3` vs. `exp2`)**:
   * Under 15% replay and all-linear targets (`lr=8e-5`, `batch=8×4`, `gradient_checkpointing=False` on A100 at `4.79 s/step`, `1,053` steps, `train_loss=0.3045`), DoRA reached `11.02%` ASCEND MER vs. LoRA's `10.97%` (**+0.05 pp, paired bootstrap $p = 0.806$, not significant**), with `FLEURS ZH 9.93% / JA 4.68% / EN 5.00%`.
   * **Engineering takeaway**: PEFT's `use_dora=True` recomputes column norms (`||W + BA||_2`) every micro-batch; combining `gradient_checkpointing=True` (2× forwards) with `grad_acc=8` across `fc1/fc2` caused >29 s/step on L4 (vs. ~4.4 s/step for LoRA). Given no detected accuracy gain and substantially higher training cost, standard all-linear LoRA (`exp2`) was selected for export.
3. **Qwen3-ASR monolingual regression forensics (`exp5` → `exp5b` → `exp5c`)**:
   * **Observed anomaly**: Cutting LR 5× (`1e-4 → 2e-5`), halving rank (`32 → 16`), raising target replay (`20% → 25%`), and using joint validation (`exp5b`) improved `ASCEND MER` (`10.01% → 9.83%`) yet worsened `FLEURS-ZH` (`16.72% → 21.12%`, CER alignment `S=1,784 / D=722 / I=319`; MER alignment `S=1,738`) and `FLEURS-JA` (`11.62% → 13.16%`), ruling out naive high-LR overfitting as the sole cause.
   * **Verified prediction forensics (`exp5b` JSONLs)**: `google/fleurs` (`cmn_hans_cn`) stores space-separated single Chinese characters in `transcription` (**98.3% = 344/350** utterances). `exp5b` learned to emit inter-character spaces on **98.6% (345/350)** of `fleurs_zh_test` predictions (vs. `0.0%` on `ascend_test`), with `8` predictions containing `U+FFFD` (7 trailing, 1 mid-sentence; excluding those 8 still leaves `20.19%` CER, so truncation alone does not explain the bulk of the regression).
   * **Turnaround (`exp5c`) & boundary**: Switching `configs/datasets.yaml` to `raw_transcription` produced **`9.75%` ASCEND MER** (-14.01% rel vs. Qwen base, $p = 0.000$; vs. `exp5b` -0.08 pp, $p = 0.608$ n.s.) and **`6.28%` FLEURS-ZH / `8.05%` FLEURS-JA / `4.47%` FLEURS-EN**—outperforming zero-shot Qwen on all four suites. **Important boundary**: because `datasets.yaml` governs both training replay and default evaluation loading, `exp5c` changed both training labels and default FLEURS reference text (`raw_transcription` vs. `transcription`, e.g., numeric/punctuation normalization). A **2×2 fixed-reference cross-rescoring** of archived `exp5b`/`exp5c` predictions (and a whitespace-only ablation) is needed before claiming a pure BPE causal proof.
4. **End-to-end edge export & Apple M1 deployment trade-offs (`exp2_whisper_lora_all`)**:
   * **Colab full-test**: Merged HF FP16 (`1,623.5 MB`) → CTranslate2 `int8` (`819.1 MB`, **-49.55%** disk footprint) achieved `10.84%` ASCEND MER and `10.05% / 4.52% / 4.65%` on FLEURS ZH/JA/EN (note: CT2 uses `beam=5` vs. HF default decoding, so this verifies combined export + decoder quality rather than isolated INT8 quantization).
   * **Apple M1 paired local benchmark (`ASCEND-30`, 30 real test clips, `83.42s` total audio, ~2.78s/clip, isolated worker processes)**:
     * `mlx-whisper` on Metal GPU ran **2.63× faster** (`RTF 1.001` vs. `2.636` for CT2 CPU) on this short-utterance workload (both backends pad short clips to 30s Mel windows; continuous longer streams yield lower RTF).
     * `mlx-whisper 4-bit` reduced disk footprint by **71.28%** (`463.5 MB` vs. `1,614.0 MB` FP16) and process Peak RSS by **43.12%** (`704.6 MB` vs. `1,238.9 MB`, note RSS does not capture all Metal GPU allocations), at a `+6.6%` warm-time overhead (`89.0s` vs. `83.5s`) and `+0.33 pp` MER difference (`13.53%` vs. `13.20%`, paired bootstrap $p = 0.796$, no significant difference detected).
     * **Outlier sensitivity check**: On `ASCEND-30`, `MLX FP16` had 7 more edit errors than `CT2 INT8` (`13.20%` vs. `10.89%`, $p = 0.290$ n.s.), of which **6 errors came from a single `0.91s` clip** (`idx=5`, ref `"哦"` → CT2 `"哦"`, MLX FP16 & 4-bit `"哦哦哦哦哦哦哦"`). Retaining all 30 clips in official scores while checking sensitivity (`n = 29` excl. `idx=5`: CT2 `10.93%`, MLX FP16 `11.26%`, MLX 4-bit `11.59%`) illustrates how a single short-clip repetition loop can dominate small-sample MER comparisons.

## Local Edge Deployment Benchmark (Post-Merge `exp2_whisper_lora_all`)

Measured locally on **Apple M1** (`polyglot-asr benchmark-edge`, isolated per-engine processes, `temperature=0`, `repeats=1`, `output_consistent=True`) over 30 real `CAiRE/ASCEND` test utterances (`83.42s` total audio, mean `2.78s`/clip):

| Export Format | Hardware & Decoding | Precision | Disk Size (MB) | Cold Load (s) | Peak RSS (MB) | ASCEND-30 MER ↓ | Excl. `idx=5` (`n=29`) | CJK / Latin ↓ | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `faster-whisper` (CT2) | Colab CUDA (`n=1,197`, `beam=5`) | `int8` | 819.1 | — | — | **10.84%** *(full test)* | — | — | — |
| `faster-whisper` (CT2) | Apple M1 CPU (`beam=5`) | `int8` | 819.1 | **0.49** | 1,454.6 | **10.89%** | 10.93% | **8.47% / 25.45%** | 2.6362 |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `float16` | 1,614.0 | 1.98 | 1,238.9 | 13.20% | 11.26% | 10.89% / 27.27% | **1.0007** |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `4-bit` | **463.5** | 1.18 | **704.6** | 13.53% | 11.59% | 10.48% / 30.91% | 1.0668 |

> **Paired Bootstrap on `ASCEND-30` (`B = 1,000`)**: `MLX 4-bit` vs. `MLX FP16` = `+0.33 pp` ($p = 0.796$, n.s., 95% CI `[-0.73, +1.42]`); `MLX FP16` vs. `CT2 INT8` = `+2.31 pp` ($p = 0.290$, n.s., 95% CI `[-0.58, +8.20]`, reflecting different decoding strategies `beam=5` vs. `greedy` and the single `idx=5` repetition outlier).
