# Polyglot ASR Evaluation Results

> Independently audited across **all 32 archived prediction JSONLs** (`exp0`–`exp5c`, 8 models × 4 suites) via [`scripts/verify_archived_results.py`](../scripts/verify_archived_results.py) → [`docs/audit_summary.json`](audit_summary.json) (`B = 5,000`, `seed = 42`, `opencc_active = true`, **metric-matched**: `MER` for ASCEND, `CER` for FLEURS ZH/JA, `WER` for FLEURS EN).
> **Offline Public Verification (zero models or private predictions needed)**:
> ```bash
> python scripts/verify_archived_results.py --verify-public
> ```
> Recomputes every headline metric and paired bootstrap CI from anonymized per-utterance error counts in [`docs/public_utterance_counts.json.gz`](public_utterance_counts.json.gz) and asserts exact match with [`docs/audit_summary.json`](audit_summary.json).

---

## 1. Main Ablation Summary (Unified Fixed-Reference Scoring)

All 8 archived models share identical sample counts and per-clip durations on `CAiRE/ASCEND` test (`1,315` raw → **`1,197` filtered** after `0.5–30.0s` & non-empty filtering; `2` speakers / `4` sessions) and `google/fleurs` ZH / JA / EN (`n = 350` each). FLEURS scores are shown under both fixed `raw_transcription` and fixed `transcription` references (normalized diff between the two refs: `0.18%` CER on ZH, `0.00%` CER on JA, `0.13%` WER on EN):

| Model / Experiment | Method / Scope | Target Replay | ASCEND All (`1,197`) ↓ | True CS (`373`) MER ↓ | True CS (`373`) Emb. EN ↓ | FLEURS-ZH CER (`raw` / `old`) ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER (`raw` / `old`) ↓ | Paired Bootstrap vs. Base (`B=5,000`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `whisper-large-v3-turbo-zero-shot` | Zero-shot (809M) | — | 20.07% | 19.63% | 43.70% | 8.45% / 8.56% | 6.09% | 4.88% / 4.76% | baseline (`RTF 0.0273`) |
| `qwen3-asr-0.6b-zero-shot` | Zero-shot (600M) | — | 11.34% | 12.47% | 32.17% | 7.42% / 7.55% | 8.99% | 4.90% / 4.77% | baseline (`RTF 0.0381`) |
| `exp1_whisper_lora_attn` | Whisper LoRA (`q,v`) | 0% | 13.08% | 10.54% | 24.97% | 11.65% / 11.53% | 5.40% | 7.38% / 7.30% | -34.81% rel (`p=0.0064`); CS-373 `0/5,000` |
| `exp2_whisper_lora_all` | Whisper LoRA (`all-linear`) | 15% | 10.97% | 10.05% | **22.75%** | 10.34% / 10.17% | 4.63% | 4.87% / 4.74% | -45.34% rel (`0/5,000`); CS-373 vs Qwen base -2.42 pp (`0/5,000`) |
| `exp2_whisper_lora_all-ct2-int8` | Merged `exp2` → CT2 `int8` (`819.1 MB`, `beam=5`) | 15% | 10.84% | — | — | — / 10.05% | **4.52%** | — / 4.65% | -0.13 pp vs. HF `bf16` *(not in 32-file archive; diff. decoder)* |
| `exp3_whisper_dora_replay` | Whisper DoRA (`all-linear`, `lr=8e-5`) | 15% | 11.02% | 10.42% | 23.49% | 10.09% / 9.93% | 4.68% | 5.13% / 5.00% | -45.08% rel (`0/5,000`); vs. `exp2` +0.05 pp (`p=0.7832`, n.s.) |
| `exp5_qwen3_asr_lora` | Qwen3-ASR LoRA (`r=32`, `lr=1e-4`, `transcription`) | 20% | 10.01% | **9.73%** | 25.40% | 16.86% / 16.72% | 11.63% | 5.22% / 5.09% | -11.69% rel (`0/5,000`) |
| `exp5b_qwen3_asr_lora_reg` | Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `transcription`) | 25% | 9.83% | 9.82% | 26.56% | 21.24% / 21.12% | 13.15% | 5.18% / 5.08% | -13.31% rel (`0/5,000`); vs. `exp5` `p=0.4400` (n.s.) |
| **`exp5c_qwen3_asr_lora_raw`** | **Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `raw_transcription`)** | **25%** | **9.75%** | 9.85% | 26.46% | **6.28% / 6.40%** | 8.04% | **4.47% / 4.37%** | -14.01% rel (`0/5,000`); vs. `exp5b` `p=0.5944` (n.s.) |

> **Statistical & Scope Notes**:
> * `0/5,000` denotes zero sign-crossing draws across 5,000 utterance-level paired bootstrap resamples (one-sided 95% Monte Carlo upper bound on two-sided crossing probability `MC95 < 0.0012`). Utterance-level resampling captures fixed-checkpoint sampling variance only, not multi-seed training variance or speaker-level generalization.
> * `p > 0.05` indicates **no statistically significant difference detected**, not formal statistical equivalence. Multi-pair comparisons are exploratory without family-wise adjustment.
> * `exp0`–`exp5b` FLEURS-JA values reflect the `normalizer.py` fix preserving Japanese `々` (`U+3005`, shifting CER by ≤0.01 pp). Default `OpenCC` `t2s` runs uniformly across suites (`318/350` FLEURS-JA refs contain kanji normalized by OpenCC; disabling OpenCC shifts `exp5c` JA CER by `0.005 pp`, `8.043% → 8.048%`, leaving all conclusions unchanged).
> * Each `350`-clip FLEURS ZH/JA/EN test subset contains `251 / 240 / 264` unique reference texts (some prompts are read by multiple speakers). Prompt-clustered resampling confirms `exp5b → exp5c` ZH CER `-14.97 pp` (95% CI `[-17.09, -13.03]`) and JA CER `-5.11 pp` (95% CI `[-9.97, -2.23]`), though this does not substitute for independent multi-speaker validation.
> * The 32 historical archived prediction JSONLs predate per-recording `sample_id` emission (`recording_ids_present: false` in `audit_summary.json`); `--verify-public` explicitly reports which headline metrics are verified from anonymous counts vs. which secondary diagnostics require private JSONLs.

---

## 2. Auto-Generated Audit Tables (Rendered Directly from `docs/audit_summary.json`)

<!-- AUTO-GENERATED-AUDIT-TABLES:START -->
### Auto-Generated Table A — Fixed-Reference FLEURS Forensics

| Model | `FLEURS-ZH` Spaced | `U+FFFD` | `ZH` CER (`raw` / `old`) ↓ | `ZH` MER (`raw`) ↓ | `JA` CER (`raw` / `old`) ↓ | `EN` WER (`raw` / `old`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp0_whisper` | 0.3% | 0 | 8.45% / 8.56% | 6.06% | 6.09% / 6.09% | 4.88% / 4.76% |
| `exp0_qwen` | 0.0% | 0 | 7.42% / 7.55% | 4.84% | 8.99% / 8.99% | 4.90% / 4.77% |
| `exp1_attn` | 0.0% | 0 | 11.65% / 11.53% | 9.13% | 5.40% / 5.40% | 7.38% / 7.30% |
| `exp2_all` | 100.0% | 0 | 10.34% / 10.17% | 7.77% | 4.63% / 4.63% | 4.87% / 4.74% |
| `exp3_dora` | 97.4% | 0 | 10.09% / 9.93% | 7.64% | 4.68% / 4.68% | 5.13% / 5.00% |
| `exp5_qwen` | 98.3% | 3 | 16.86% / 16.72% | 14.44% | 11.63% / 11.63% | 5.22% / 5.09% |
| `exp5b_reg` | 98.6% | 8 | 21.24% / 21.12% | 19.00% | 13.15% / 13.15% | 5.18% / 5.08% |
| `exp5c_raw` | 0.0% | 0 | 6.28% / 6.40% | 3.48% | 8.04% / 8.04% | 4.47% / 4.37% |

### Auto-Generated Table B — Script-Stratified ASCEND Breakdown

| Model | All (`1,197`) MER ↓ | CJK-Only (`591`) ↓ | True CS (`373`) MER ↓ | CS CJK ↓ | CS Emb. EN ↓ | EN-Only (`233`) WER ↓ | Switch `3+` (`97`) ↓ | Boundary Err ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp0_whisper` | 20.07% | 18.84% | 19.63% | 18.13% | 43.70% | 26.66% | 19.39% | 411 |
| `exp0_qwen` | 11.34% | 7.34% | 12.47% | 11.24% | 32.17% | 20.59% | 12.19% | 352 |
| `exp1_attn` | 13.08% | 14.33% | 10.54% | 8.60% | 24.97% | 18.79% | 11.11% | 243 |
| `exp2_all` | 10.97% | 9.56% | 10.05% | 8.54% | 22.75% | 19.28% | 10.40% | 244 |
| `exp3_dora` | 11.02% | 9.33% | 10.42% | 8.71% | 23.49% | 19.20% | 10.73% | 243 |
| `exp5_qwen` | 10.01% | 7.98% | 9.73% | 7.55% | 25.40% | 18.87% | 10.02% | 242 |
| `exp5b_reg` | 9.83% | 7.29% | 9.82% | 7.55% | 26.56% | 19.11% | 10.07% | 251 |
| `exp5c_raw` | 9.75% | 6.89% | 9.85% | 7.70% | 26.46% | 19.85% | 9.98% | 241 |

### Auto-Generated Table C — Key Paired Bootstraps (`B = 5,000`, `seed = 42`)

| Comparison | Suite / Metric | A → B | Diff (pp) | 95% CI (pp) | Crossings / p |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Whisper base → exp1 | ASCEND All MER | 20.07% → 13.08% | -6.99 | [-9.92, -2.30] | p=0.0064 |
| Whisper base → exp1 | ASCEND CS-373 MER | 19.63% → 10.54% | -9.09 | [-11.31, -7.10] | 0/5,000 (MC95<0.0012) |
| Whisper base → exp2 | ASCEND All MER | 20.07% → 10.97% | -9.10 | [-10.39, -7.90] | 0/5,000 (MC95<0.0012) |
| Whisper base → exp2 | ASCEND CS-373 MER | 19.63% → 10.05% | -9.58 | [-11.76, -7.56] | 0/5,000 (MC95<0.0012) |
| exp1 → exp2 | ASCEND All MER | 13.08% → 10.97% | -2.11 | [-6.36, +0.15] | p=0.1616 |
| exp1 → exp2 | ASCEND CS-373 MER | 10.54% → 10.05% | -0.49 | [-1.15, +0.19] | p=0.1648 |
| exp2 → exp3 (DoRA) | ASCEND All MER | 10.97% → 11.02% | +0.05 | [-0.29, +0.39] | p=0.7832 |
| exp2 → exp3 (DoRA) | ASCEND CS-373 MER | 10.05% → 10.42% | +0.36 | [-0.22, +0.92] | p=0.2204 |
| Qwen base → exp2 | ASCEND All MER | 11.34% → 10.97% | -0.37 | [-1.08, +0.33] | p=0.3080 |
| Qwen base → exp2 | ASCEND CS-373 MER | 12.47% → 10.05% | -2.42 | [-3.61, -1.27] | 0/5,000 (MC95<0.0012) |
| Qwen base → exp5c | ASCEND All MER | 11.34% → 9.75% | -1.59 | [-2.16, -1.02] | 0/5,000 (MC95<0.0012) |
| Qwen base → exp5c | ASCEND CS-373 MER | 12.47% → 9.85% | -2.62 | [-3.62, -1.69] | 0/5,000 (MC95<0.0012) |
| exp5b → exp5c | ASCEND All MER | 9.83% → 9.75% | -0.08 | [-0.36, +0.21] | p=0.5944 |
| exp5b → exp5c | ASCEND CS-373 MER | 9.82% → 9.85% | +0.04 | [-0.42, +0.52] | p=0.9152 |
| exp2 → exp5c | ASCEND All MER | 10.97% → 9.75% | -1.22 | [-1.77, -0.67] | 0/5,000 (MC95<0.0012) |
| exp2 → exp5c | ASCEND CS-373 MER | 10.05% → 9.85% | -0.20 | [-1.08, +0.65] | p=0.6632 |
| exp1 → exp2 | FLEURS-ZH CER (old ref) | 11.53% → 10.17% | -1.35 | [-2.13, -0.60] | 0/5,000 (MC95<0.0012) |
| exp1 → exp2 | FLEURS-ZH CER (raw ref) | 11.65% → 10.34% | -1.31 | [-2.09, -0.56] | 0/5,000 (MC95<0.0012) |
| exp5b → exp5c | FLEURS-ZH CER (old ref) | 21.12% → 6.40% | -14.72 | [-16.66, -13.00] | 0/5,000 (MC95<0.0012) |
| exp5b → exp5c | FLEURS-ZH CER (raw ref) | 21.24% → 6.28% | -14.97 | [-16.92, -13.25] | 0/5,000 (MC95<0.0012) |
| Qwen base → exp5c | FLEURS-ZH CER (old ref) | 7.55% → 6.40% | -1.15 | [-1.71, -0.60] | 0/5,000 (MC95<0.0012) |
| Qwen base → exp5c | FLEURS-ZH CER (raw ref) | 7.42% → 6.28% | -1.15 | [-1.71, -0.60] | 0/5,000 (MC95<0.0012) |
| exp1 → exp2 | FLEURS-JA CER (old ref) | 5.40% → 4.63% | -0.77 | [-1.17, -0.39] | 0/5,000 (MC95<0.0012) |
| exp1 → exp2 | FLEURS-JA CER (raw ref) | 5.40% → 4.63% | -0.77 | [-1.17, -0.39] | 0/5,000 (MC95<0.0012) |
| exp5b → exp5c | FLEURS-JA CER (old ref) | 13.15% → 8.04% | -5.11 | [-9.99, -2.29] | 0/5,000 (MC95<0.0012) |
| exp5b → exp5c | FLEURS-JA CER (raw ref) | 13.15% → 8.04% | -5.11 | [-9.99, -2.29] | 0/5,000 (MC95<0.0012) |
| Qwen base → exp5c | FLEURS-JA CER (old ref) | 8.99% → 8.04% | -0.95 | [-1.63, -0.27] | p=0.0060 |
| Qwen base → exp5c | FLEURS-JA CER (raw ref) | 8.99% → 8.04% | -0.95 | [-1.63, -0.27] | p=0.0060 |
| exp1 → exp2 | FLEURS-EN WER (old ref) | 7.30% → 4.74% | -2.56 | [-3.54, -1.69] | 0/5,000 (MC95<0.0012) |
| exp1 → exp2 | FLEURS-EN WER (raw ref) | 7.38% → 4.87% | -2.51 | [-3.49, -1.64] | 0/5,000 (MC95<0.0012) |
| exp5b → exp5c | FLEURS-EN WER (old ref) | 5.08% → 4.37% | -0.71 | [-1.20, -0.18] | p=0.0120 |
| exp5b → exp5c | FLEURS-EN WER (raw ref) | 5.18% → 4.47% | -0.71 | [-1.20, -0.18] | p=0.0120 |
| Qwen base → exp5c | FLEURS-EN WER (old ref) | 4.77% → 4.37% | -0.40 | [-0.83, +0.05] | p=0.0888 |
| Qwen base → exp5c | FLEURS-EN WER (raw ref) | 4.90% → 4.47% | -0.43 | [-0.86, +0.04] | p=0.0684 |
<!-- AUTO-GENERATED-AUDIT-TABLES:END -->

---

## 3. Verified Findings, Outlier Forensics & Explicit Boundaries

1. **Fixed-reference turnaround (`exp5b → exp5c`) cannot be explained by reference-column switching**:
   * Under both fixed references, `exp5c` reduced `FLEURS-ZH` CER by **`-14.72 pp`** (`old` ref, CI `[-16.66, -13.00]`, `0/5,000`) and **`-14.97 pp`** (`raw` ref, CI `[-16.92, -13.25]`, `0/5,000`), while reducing `FLEURS-JA` CER by **`-5.11 pp`** (`0/5,000`) and `FLEURS-EN` WER by **`-0.71 pp`** (`p=0.0120`).
   * Relative to zero-shot `Qwen3-ASR-0.6B`, `exp5c` improved `FLEURS-ZH` CER by `-1.15 pp` (`0/5,000`) and `FLEURS-JA` CER by `-0.95 pp` (`p=0.0060`), while `FLEURS-EN` WER (`-0.43 pp`, CI `[-0.86, +0.04]`, `p=0.0684` raw) showed no statistically significant regression.
   * **Spacing & tokenizer evidence**: Both Whisper (`exp2`: `100.0%`, `exp3`: `97.4%`) and Qwen3-ASR (`exp5`: `98.3%`, `exp5b`: `98.6%`) learned inter-character Chinese spacing from `fleurs_zh` `transcription` replay, eliminated (`0.0%`, `0` `U+FFFD`) in `exp5c`. Independent tokenizer inspection on the 3,246 `FLEURS-ZH` train texts shows inter-character spaces inflate token count **`3.03×`** on Qwen vs. **`1.69×`** on Whisper—supporting BPE fragmentation as a plausible mechanism, though full single-variable causal isolation (whitespace-only ablation + fixed checkpoint selection) remains future work.
   * **Architecture & training caveats**: PEFT `target_modules` on `Qwen3-ASR-0.6B` `.thinker` matches both LLM projections and 54 `q/k/v` layers in the 18-layer audio tower (`1.55M / 11.64M` trainable params), so the audio encoder is *not* adapter-free. Additionally, historical `exp5/5b/5c` tagged pure-English ASCEND train rows (~`23.77%`) with `language Chinese`; `format_qwen3_target` now routes pure-Latin code-switching rows to `language English` for future runs.
   * **FLEURS-ZH parenthetical ASCII glosses**: `43/350` Chinese `raw_transcription` refs contain `46` parenthetical ASCII spans; removing all of them shifts `exp5c` CER from `6.28%` to `3.57%` (`-2.70 pp`), though some spans (e.g., `FBI`, `safari`) are spoken in audio, so exact attribution requires manual listening.
   * **Japanese outlier sensitivity (`exp5b` `idx=115`)**: One repetition-heavy utterance dropped from `371 → 10` CER errors (`39.67%` of JA net gain); excluding `idx=115` (`n=349`), `exp5b → exp5c` JA CER still drops **`11.11% → 8.02%`** (`-3.09 pp`, CI `[-4.37, -2.06]`, `0/5,000`).

2. **True Code-Switching (`CS-373`) & Speaker Generalization Boundary**:
   * Restricting strictly to the **373 mixed-script utterances** (excluding 233 pure-English utterances that account for 56.33% of all ASCEND Latin tokens), Whisper `exp2` nearly halved embedded English WER (**`43.70% → 22.75%`**, **-47.94% rel**) and beat zero-shot `Qwen3-ASR-0.6B` (`12.47% → 10.05%`, `-2.42 pp`, `0/5,000`) even though overall ASCEND (`10.97%` vs. `11.34%`, `p=0.3080`) was not significant.
   * Between final champions (`exp2` vs. `exp5c`), `exp5c` won overall (`9.75%` vs. `10.97%`, `0/5,000`), with `89.93%` (`125/139`) of net error reduction coming from `CJK-only`. On `CS-373`, no significant overall MER difference was detected (`9.85%` vs. `10.05%`, `p=0.6632`; `exp2` led on embedded EN `22.75%` vs. `26.46%`).
   * **Speaker boundary**: All `1,197` ASCEND test clips come from **2 speakers / 4 sessions** (223 and 150 CS clips respectively). `exp2` beat zero-shot Qwen on both speakers (`-1.63 pp` / `-3.85 pp`), whereas `exp5c` vs. `exp2` reversed sign across speakers (`-0.62 pp` vs. `+0.56 pp`), limiting out-of-speaker generalization claims.

3. **`exp1` vs. `exp2` Outlier Forensics & DoRA Negative Result**:
   * On overall ASCEND (`13.08% → 10.97%`, `p=0.1616`), a single 224-`"公"` repetition loop in `exp1` (`idx=949`, `1,707.69%` MER) accounted for **`1.94 pp`** (`221/241 = 91.70%` of net error diff; excluding `idx=949`, `n=1,196` gives `11.15% → 10.97%`, `p=0.4244`). By contrast, `exp2` outperformed `exp1` (`0/5,000`) across all three FLEURS monolingual sets (`ZH -1.35 pp`, `JA -0.77 pp`, `EN -2.56 pp`), noting both target scope and replay changed together.
   * `exp3` (DoRA, `lr=8e-5`) vs. `exp2` (LoRA, `lr=1e-4`) showed no statistically significant MER difference (`+0.05 pp`, `p=0.7832`) at much higher training cost (>29 s/step on L4 with `gradient_checkpointing=True` + `grad_acc=8`; `4.79 s/step` on A100 `8×4` without checkpointing).

---

## 4. Local Edge Deployment Benchmark (Post-Merge `exp2_whisper_lora_all`)

Measured locally on **Apple M1** (`polyglot-asr benchmark-edge`, isolated per-engine processes, `temperature=0`, `repeats=1`, `output_consistent=True`) over 30 real `CAiRE/ASCEND` test utterances (`83.42s` audio, mean `2.78s`/clip: 16 CJK-only, 10 CS, 4 EN-only):

| Export Format | Hardware & Decoding | Precision | Disk Size (MB) | Cold Load (s) | Peak RSS (MB) | ASCEND-30 MER ↓ | Excl. `idx=5` (`n=29`) | CJK / Latin ↓ | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `faster-whisper` (CT2) | Colab CUDA (`n=1,197`, `beam=5`) | `int8` | 819.06 (-49.55% vs HF) | — | — | **10.84%** *(full test)* | — | — | — |
| `faster-whisper` (CT2) | Apple M1 CPU (`beam=5`) | `int8` | 819.06 | **0.49** | 1,454.6 | **10.89%** | 10.93% | **8.47% / 25.45%** | 2.6362 |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `float16` | 1,613.98 | 1.98 | 1,238.9 | 13.20% | 11.26% | 10.89% / 27.27% | **1.0007** |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `4-bit` | **463.46** (-71.28%) | 1.18 | **704.6** (-43.12%) | 13.53% | 11.59% | 10.48% / 30.91% | 1.0668 |

* **Paired Bootstrap (`ASCEND-30`)**: `MLX 4-bit` vs. `MLX FP16` = `+0.33 pp` (`p=0.796` at `B=1,000`; `p=0.798` at `B=5,000`, 95% CI `[-0.73, +1.42]`, no statistically significant difference detected, with `+6.60%` warm-time overhead); `MLX FP16` vs. `CT2 INT8` = `+2.31 pp` (`p=0.290` at `B=1,000`; `p=0.294` at `B=5,000`, CI `[-0.58, +8.20]`, reflecting `beam=5` vs. `greedy` plus one `0.91s` repetition outlier `idx=5` `"哦" → "哦哦哦哦哦哦哦"` accounting for 6 of the 7 extra edit errors).
* **Measurement boundaries**: Single timed repeat (`repeats=1`); `Peak RSS` is process-level CPU/unified high-water mark and does not capture all Metal GPU allocations; RTF characterizes this short-utterance (`~2.78s`) 30s-padded workload and is not extrapolated to long continuous streams.
