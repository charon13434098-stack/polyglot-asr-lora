# Polyglot ASR Evaluation Results

> Independently audited across **all 32 archived prediction JSONLs** (`exp0`–`exp5c`, 8 models × 4 suites) via [`scripts/verify_archived_results.py`](../scripts/verify_archived_results.py) → [`docs/audit_summary.json`](audit_summary.json) (`B = 5,000` paired bootstrap resamples, `seed = 42`, `opencc_active = true`).
> **Verified Sample Alignment**: All 8 models were evaluated on the **exact same audio clips and durations** — `CAiRE/ASCEND` test (`1,315` raw → **`1,197` filtered** utterances after `0.5–30.0s` & empty-text filtering) and `google/fleurs` ZH / JA / EN (`n = 350` each).

---

## 1. Main Ablation Table (Fixed-Reference Unified Scoring)

To eliminate reference-column confounding between `exp0`–`exp5b` (`transcription`) and `exp5c` (`raw_transcription`), every model below is re-scored on the **exact same fixed FLEURS `raw_transcription` reference** (and Section 2 shows the complete 2×2 cross-rescoring against *both* `transcription` and `raw_transcription` — normalized CER difference between the two refs is only `0.18%` on ZH, `0.00%` on JA, and `0.13%` WER on EN):

| Model / Experiment | Method / Scope | Target Replay | ASCEND All (`n=1,197`) ↓ | **True CS-373 MER ↓** | **True CS-373 Emb. EN ↓** | FLEURS-ZH CER (`raw` / `old`) ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER (`raw` / `old`) ↓ | Paired Bootstrap vs. Base (`B=5,000`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `whisper-large-v3-turbo-zero-shot` | Zero-shot (809M) | — | 20.07% | 19.63% | 43.70% | 8.45% / 8.56% | 6.09% | 4.88% / 4.76% | baseline (`RTF 0.0273`) |
| `qwen3-asr-0.6b-zero-shot` | Zero-shot (600M) | — | 11.34% | 12.47% | 32.17% | 7.42% / 7.55% | 8.99% | 4.90% / 4.77% | baseline (`RTF 0.0381`) |
| `exp1_whisper_lora_attn` | Whisper LoRA (`q,v`) | 0% | 13.08% | 10.54% | 24.97% | 11.65% / 11.53% | 5.40% | 7.38% / 7.30% | **-34.81% rel** ($p = 0.0064$); CS-373 $p < 0.0004$ |
| `exp2_whisper_lora_all` | Whisper LoRA (`all-linear`) | 15% | 10.97% | 10.05% | **22.75%** | 10.34% / 10.17% | 4.63% | 4.87% / 4.74% | **-45.34% rel** ($p < 0.0004$); CS-373 vs Qwen base **-2.42 pp** ($p < 0.0004$) |
| `exp2_whisper_lora_all-ct2-int8` | Merged `exp2` → CT2 `int8` (`819.1 MB`, `beam=5`) | 15% | 10.84% | — | — | — / 10.05% | **4.52%** | — / 4.65% | -0.13 pp vs. HF `bf16` *(diff. decoder)* |
| `exp3_whisper_dora_replay` | Whisper DoRA (`all-linear`, `lr=8e-5`) | 15% | 11.02% | 10.42% | 23.49% | 10.09% / 9.93% | 4.68% | 5.13% / 5.00% | **-45.08% rel** ($p < 0.0004$); vs. `exp2`: +0.05 pp ($p = 0.783$, n.s.) |
| `exp5_qwen3_asr_lora` | Qwen3-ASR LoRA (`r=32`, `lr=1e-4`, `transcription`) | 20% | 10.01% | **9.73%** | 25.40% | 16.86% / 16.72% | 11.63% | 5.22% / 5.09% | **-11.69% rel** ($p < 0.0004$) |
| `exp5b_qwen3_asr_lora_reg` | Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `transcription`) | 25% | 9.83% | 9.82% | 26.56% | 21.24% / 21.12% | 13.15% | 5.18% / 5.08% | **-13.31% rel** ($p < 0.0004$); vs. `exp5`: $p = 0.440$ (n.s.) |
| **`exp5c_qwen3_asr_lora_raw`** | **Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `raw_transcription`)** | **25%** | **9.75%** | 9.85% | 26.46% | **6.28% / 6.40%** | 8.04% | **4.47% / 4.37%** | **-14.01% rel** ($p < 0.0004$); vs. `exp5b`: $p = 0.594$ (n.s.) |

> **Bootstrap Precision**: With `B = 5,000` resamples, the minimum non-zero two-sided $p$-value step is `0.0004`; `p < 0.0004` indicates `0 / 5,000` sign-crossing draws (utterance-level sampling uncertainty for fixed checkpoints). `p > 0.05` indicates **no statistically significant difference detected**, not formal statistical equivalence. Note: `exp0`–`exp5b` FLEURS-JA values reflect the `normalizer.py` fix preserving Japanese `々` (`U+3005`, changing CER by ≤0.01 pp).

---

## 2. Fixed-Reference 2×2 Cross-Rescoring & Cross-Architecture BPE Spacing Forensics

Because `exp5c` switched `configs/datasets.yaml` `text_column` from `transcription` to `raw_transcription`, we cross-rescored **all 8 models** against *both* fixed reference sets on the exact same 350 FLEURS clips per language:

* **Reference Equivalence after `TextNormalizer`**: `CER(old, raw)` = **`0.18%`** on `FLEURS-ZH`, **`0.00%`** on `FLEURS-JA`, and `WER(old, raw)` = **`0.13%`** (6/350 utterances) on `FLEURS-EN`.
* **Fixed-Reference `exp5b → exp5c` Turnaround (`B = 5,000`)**:
  * **Under fixed old `transcription` ref**: `FLEURS-ZH` CER **`21.12% → 6.40%`** (**-14.72 pp**, MER `19.00% → 3.48%`, $p < 0.0004$); `FLEURS-JA` CER **`13.15% → 8.04%`** (**-5.11 pp**, $p < 0.0004$); `FLEURS-EN` WER **`5.08% → 4.37%`** (**-0.71 pp**, $p = 0.0128$).
  * **Under fixed `raw_transcription` ref**: `FLEURS-ZH` CER **`21.24% → 6.28%`** (**-14.96 pp**, $p < 0.0004$); `FLEURS-JA` **`13.15% → 8.04%`** ($p < 0.0004$); `FLEURS-EN` **`5.18% → 4.47%`** ($p = 0.0128$).
  * **Over 99% of the `14.84 pp` ZH recovery is genuine model recovery** (only `0.12 pp` stems from reference-text differences). Furthermore, `exp5c` **significantly beat zero-shot Qwen3-ASR** on fixed-reference `FLEURS-ZH` (`7.55% → 6.40%` old / `7.42% → 6.28%` raw, $p < 0.0004$) and `FLEURS-JA` (`8.99% → 8.04%`, $p = 0.0032$), with zero regression on `FLEURS-EN` (`4.77% → 4.37%`, $p = 0.089$ n.s.).

| Model | Replay Config (`fleurs_zh` col) | `FLEURS-ZH` Spaced Hyps (`[\u4e00-\u9fff]\s+[\u4e00-\u9fff]`) | `U+FFFD` Clips | `FLEURS-ZH` CER (`old` ref) ↓ | `FLEURS-ZH` MER (`raw` ref) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `exp0_whisper` | Zero-shot | 0.3% | 0 | 8.56% | 5.71% |
| `exp1_attn` | 0% replay | 0.0% | 0 | 11.53% | 9.13% |
| `exp2_all` (Whisper) | 15% replay (`transcription`) | **100.0%** | 0 | 10.17% *(+1.61 pp)* | 7.77% |
| `exp3_dora` (Whisper) | 15% replay (`transcription`) | **97.4%** | 0 | 9.93% *(+1.37 pp)* | 7.49% |
| `exp0_qwen` | Zero-shot | 0.0% | 0 | 7.55% | 4.84% |
| `exp5_qwen` (Qwen3) | 20% replay (`transcription`) | **98.3%** | **3** | 16.72% *(+9.17 pp)* | 14.37% |
| `exp5b_reg` (Qwen3) | 25% replay (`transcription`) | **98.6%** | **8** | 21.12% *(+13.57 pp)* | 19.00% |
| **`exp5c_raw` (Qwen3)** | **25% replay (`raw_transcription`)** | **0.0%** | **0** | **6.40% (-1.15 pp)** | **3.48%** |

> **Cross-Architecture Insight & Benchmark Artifact Note**:
> * **Both** Whisper (`exp2`: `100.0%`, `exp3`: `97.4%`) and Qwen3-ASR (`exp5`: `98.3%`, `exp5b`: `98.6%`) learned inter-character Chinese spacing from `fleurs_zh` `transcription` replay (`98.3%` spaced refs)—yet Whisper's encoder–decoder only drifted `+1.37 to +1.61 pp` (`0` `U+FFFD`), whereas Qwen3-ASR's frozen-encoder BPE LLM `thinker` collapsed `+9.17 to +13.57 pp` (`3–8` `U+FFFD` clips). Switching to `raw_transcription` eliminated spacing (`0.0%`) and `U+FFFD` (`0`) completely.
> * **Why `FLEURS-ZH CER (6.28%) > MER (3.48%)`**: `45/350` `google/fleurs` Chinese references include parenthetical untranscribed English translator glosses (e.g., `雷杰普·塔伊普·埃尔多安（Recep Tayyip Erdoğan）`), inflating character-level CER by ~`2.8 pp` even when spoken Chinese is transcribed accurately.

---

## 3. Full Script-Stratified ASCEND Breakdown (`n = 1,197` Filtered from `1,315` Raw)

| Model | All (`1,197`) MER ↓ | CJK-Only (`591`) MER ↓ | **True CS (`373`) MER ↓** | **True CS (`373`) CJK ↓** | **True CS (`373`) Emb. EN ↓** | EN-Only (`233`) WER ↓ | Switch `3+` (`97`) MER ↓ | Boundary Errors ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp0_whisper` | 20.07% | 18.84% | 19.63% | 18.13% | 43.70% | 26.66% | 19.39% | 411 |
| `exp1_attn` | 13.08%* | 14.33%* | 10.54% | 8.60% | 24.97% | **18.79%** | 11.11% | 243 |
| `exp2_all` | 10.97% | 9.56% | 10.05% | 8.54% | **22.75%** | 19.28% | 10.40% | 244 |
| `exp3_dora` | 11.02% | 9.33% | 10.42% | 8.71% | 23.49% | 19.20% | 10.78% | 243 |
| `exp0_qwen` | 11.34% | 7.34% | 12.47% | 11.24% | 32.17% | 20.59% | 12.19% | 352 |
| `exp5_qwen` | 10.01% | 7.98% | **9.73%** | **7.55%** | 25.40% | 18.87% | **9.79%** | 246 |
| `exp5b_reg` | 9.83% | 7.29% | 9.82% | **7.55%** | 26.56% | 19.11% | 10.07% | 246 |
| `exp5c_raw` | **9.75%** | **6.89%** | 9.85% | 7.70% | 26.46% | 19.85% | 9.98% | **241** |

### Key Stratified & Paired-Test Findings (`B = 5,000`)
1. **True embedded English halved on Whisper (`43.70% → 22.75%`, -47.9% rel)**: Restricting strictly to the **373 mixed-script utterances** (excluding the 233 monolingual English utterances), `exp2_all` cut Whisper's True CS MER from **`19.63% → 10.05%`** (`-9.58 pp`, CI `[-11.76, -7.56]`, $p < 0.0004$) and **significantly outperformed zero-shot `Qwen3-ASR-0.6B` (`12.47%`) by `-2.42 pp`** ($p < 0.0004$), even though overall ASCEND (`10.97%` vs. `11.34%`, $p = 0.308$) was not significant.
2. **Complementary strengths of fine-tuned `exp2` (Whisper) vs. `exp5c` (Qwen3-ASR)**: Overall, `exp5c` beat `exp2` by `-1.22 pp` (`9.75%` vs. `10.97%`, CI `[-1.77, -0.67]`, $p < 0.0004$), driven by **CJK-only (`6.89%` vs. `9.56%`)**. On **True CS-373**, the two architectures are statistically indistinguishable (`9.85%` vs. `10.05%`, $p = 0.663$): `exp5c` leads on mixed-sentence CJK (`7.70%` vs. `8.54%`) while **`exp2` leads on embedded English (`22.75%` vs. `26.46%`)**.
3. **Outlier forensics on `exp1` vs. `exp2`**: On overall ASCEND, `exp1 → exp2` (`13.08% → 10.97%`, `-2.11 pp`, CI `[-6.36, +0.15]`, $p = 0.162$) was dominated by **one single 220-char repetition loop in `exp1`** (`idx=949`, `"公公公..."`, `1,708%` MER, adding `1.93 pp` by itself; excluding `idx=949`, `n=1,196` gives `11.15% → 10.97%`, $p = 0.424$). By contrast, `exp2` beat `exp1` with **`p < 0.0004` on all three FLEURS monolingual suites** (`ZH -1.36 pp`, `JA -0.85 pp`, `EN -2.53 pp` MER), proving `exp2`'s statistically robust advantage was preventing monolingual forgetting and repetition blowups (while noting `exp1`/`exp2` varied both scope and replay together).
4. **DoRA vs. LoRA (`exp3` vs. `exp2`)**: No statistically significant difference on overall ASCEND (`+0.05 pp`, CI `[-0.29, +0.39]`, $p = 0.783$) or True CS-373 (`+0.36 pp`, $p = 0.220$), while PEFT `use_dora=True` incurred severe column-norm overhead (>29 s/step on L4 with `gradient_checkpointing=True` + `grad_acc=8`; `4.79 s/step` on A100 `8×4` without checkpointing).

---

## 4. Local Edge Deployment Benchmark (Post-Merge `exp2_whisper_lora_all`)

Measured locally on **Apple M1** (`polyglot-asr benchmark-edge`, isolated per-engine processes, `temperature=0`, `repeats=1`, `output_consistent=True`) over 30 real `CAiRE/ASCEND` test utterances (`83.42s` total audio, mean `2.78s`/clip):

| Export Format | Hardware & Decoding | Precision | Disk Size (MB) | Cold Load (s) | Peak RSS (MB) | ASCEND-30 MER ↓ | Excl. `idx=5` (`n=29`) | CJK / Latin ↓ | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `faster-whisper` (CT2) | Colab CUDA (`n=1,197`, `beam=5`) | `int8` | 819.1 (-49.55% vs HF) | — | — | **10.84%** *(full test)* | — | — | — |
| `faster-whisper` (CT2) | Apple M1 CPU (`beam=5`) | `int8` | 819.1 | **0.49** | 1,454.6 | **10.89%** | 10.93% | **8.47% / 25.45%** | 2.6362 |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `float16` | 1,614.0 | 1.98 | 1,238.9 | 13.20% | 11.26% | 10.89% / 27.27% | **1.0007** |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `4-bit` | **463.5** (-71.28%) | 1.18 | **704.6** (-43.12%) | 13.53% | 11.59% | 10.48% / 30.91% | 1.0668 |

* **Paired Bootstrap (`ASCEND-30`)**: `MLX 4-bit` vs. `MLX FP16` = `+0.33 pp` ($p = 0.796$, n.s., 95% CI `[-0.73, +1.42]`, no significant MER difference detected, at `+6.6%` warm-time overhead); `MLX FP16` vs. `CT2 INT8` = `+2.31 pp` ($p = 0.290$, n.s., 95% CI `[-0.58, +8.20]`, reflecting `beam=5` vs. `greedy` and one `0.91s` repetition outlier `idx=5` `"哦" → "哦哦哦哦哦哦哦"` accounting for 6 of the 7 extra edit errors). Both backends pad short clips to 30s Mel windows; continuous longer streams achieve lower RTF.
