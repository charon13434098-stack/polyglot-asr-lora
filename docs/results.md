# Evaluation Results

Scores, comparisons and provenance of the eight archived models: two zero-shot baselines and six fine-tuned recipes. The [README](../README.md) has the short version.

1. [Scores at a glance](#1-scores-at-a-glance)
2. [Generated tables](#2-generated-tables)
3. [What the comparisons show](#3-what-the-comparisons-show)
4. [How the scores are computed](#4-how-the-scores-are-computed)
5. [Provenance of every experiment](#5-provenance-of-every-experiment)
6. [Local inference on an Apple M1](#6-local-inference-on-an-apple-m1)
7. [Limits](#7-limits)
8. [Published scores for orientation](#8-published-scores-for-orientation)

**What can be checked.** This command needs no model, audio or GPU:

```bash
python scripts/verify_archived_results.py --verify-public
```

It recomputes the accuracy scores and the paired bootstrap intervals of the 8 archived models from [per-utterance error counts](public_utterance_counts.json.gz) and compares them with [audit_summary.json](audit_summary.json). It also checks that tables A to G below match that file. It does not cover the CTranslate2 score on the full test set (10.84% MER), real-time factors, or the M1 latency table. The transcripts are not published, so only the author can repeat the step from transcript to error count.

---

## 1. Scores at a glance

| Model | Recipe | ASCEND, all 1,197: MER | ASCEND, 373 code-switched: MER | Same 373, English words: WER | FLEURS Chinese: CER | FLEURS Japanese: CER | FLEURS English: WER |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper zero-shot | no fine-tuning | 20.07 | 19.63 | 43.70 | 8.45 | 6.09 | 4.88 |
| `exp1` | LoRA on `q`, `v`; no replay | 13.08 | 10.54 | 24.97 | 11.65 | 5.40 | 7.38 |
| `exp2` | LoRA on all linear layers; 15% replay | 10.97 | 10.05 | **22.75** | 10.34 | **4.63** | 4.87 |
| `exp3` | DoRA on all linear layers; 15% replay | 11.02 | 10.42 | 23.49 | 10.09 | 4.68 | 5.13 |
| Qwen3-ASR zero-shot | no fine-tuning | 11.34 | 12.47 | 32.17 | 7.42 | 8.99 | 4.90 |
| `exp5` | LoRA, rank 32; 20% replay | 10.01 | **9.73** | 25.40 | 16.86 | 11.63 | 5.22 |
| `exp5b` | LoRA, rank 16, lower learning rate; 25% replay | 9.83 | 9.82 | 26.56 | 21.24 | 13.15 | 5.18 |
| `exp5c` | as `exp5b`, replay text without spaces | **9.75** | 9.85 | 26.46 | **6.28** | 8.04 | **4.47** |

Main scores in percent; lower is better. Every FLEURS score uses the `raw_transcription` reference, whichever column the run was first scored against. Bold marks the lowest value in a column, which is not always significantly lower than the next one.

- **Data.** ASCEND test has 1,315 utterances. 1,197 remain after dropping those without text, shorter than 0.5 s or longer than 30 s. They come from 2 speakers in 4 sessions. FLEURS test contributes 350 utterances per language.
- **The CTranslate2 INT8 export of `exp2`** scored 10.84% MER on the 1,197 utterances. That run used beam search (beam = 5) and the default temperature fallback of faster-whisper, so it may not repeat exactly. Its transcripts are not archived.
- **These are comparisons of recipes.** Each recipe changes several settings at once and was trained once. The table does not show what a single setting does.

---

## 2. Generated tables

`scripts/verify_archived_results.py` writes this section from `docs/audit_summary.json`. "Strict" is the main score and "format-neutral" is the second score; [section 4](#4-how-the-scores-are-computed) describes both.

<!-- AUTO-GENERATED-AUDIT-TABLES:START -->
### Table A — FLEURS scores in both scoring views

All models are scored against the same references. Strict cells show `raw_transcription` / `transcription`.

| Model | ZH CER strict ↓ | ZH CER format-neutral ↓ | JA CER strict ↓ | JA CER format-neutral ↓ | EN WER strict ↓ | EN WER format-neutral ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Whisper zero-shot | 8.45% / 8.56% | 5.55% | 6.09% / 6.09% | 6.01% | 4.88% / 4.76% | 4.40% |
| Qwen zero-shot | 7.42% / 7.55% | 3.03% | 8.99% / 8.99% | 8.79% | 4.90% / 4.77% | 4.29% |
| exp1 | 11.65% / 11.53% | 6.79% | 5.40% / 5.40% | 5.31% | 7.38% / 7.30% | 5.49% |
| exp2 | 10.34% / 10.17% | 7.39% | 4.63% / 4.63% | 4.76% | 4.87% / 4.74% | 4.37% |
| exp3 | 10.09% / 9.93% | 7.40% | 4.68% / 4.68% | 4.80% | 5.13% / 5.00% | 4.52% |
| exp5 | 16.86% / 16.72% | 14.40% | 11.63% / 11.63% | 11.76% | 5.22% / 5.09% | 4.64% |
| exp5b | 21.24% / 21.12% | 18.79% | 13.15% / 13.15% | 13.15% | 5.18% / 5.08% | 4.61% |
| exp5c | 6.28% / 6.40% | 2.92% | 8.04% / 8.04% | 7.83% | 4.47% / 4.37% | 3.90% |

### Table B — What the strict FLEURS-ZH errors consist of

| Model | Sub / Del / Ins ↓ | Spaced output | `U+FFFD` | MER ↓ | CER without Latin glosses ↓ | CER, refs without digits (272) ↓ | CER, refs with digits (78) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Whisper zero-shot | 551 / 500 / 81 | 0.3% | 0 | 6.06% | 5.84% | 7.41% | 11.25% |
| Qwen zero-shot | 356 / 507 / 132 | 0.0% | 0 | 4.84% | 4.65% | 4.87% | 14.35% |
| exp1 | 855 / 521 / 185 | 0.0% | 0 | 9.13% | 9.10% | 8.22% | 20.95% |
| exp2 | 755 / 542 / 88 | 100.0% | 0 | 7.77% | 7.66% | 9.33% | 13.05% |
| exp3 | 729 / 533 / 90 | 97.4% | 0 | 7.64% | 7.58% | 9.16% | 12.61% |
| exp5 | 1,435 / 589 / 235 | 98.3% | 3 | 14.44% | 14.59% | 15.84% | 19.62% |
| exp5b | 1,786 / 744 / 317 | 98.6% | 8 | 19.00% | 19.26% | 19.92% | 24.83% |
| exp5c | 208 / 497 / 136 | 0.0% | 0 | 3.48% | 3.57% | 5.08% | 9.53% |

### Table C — ASCEND by script content of the reference

| Model | All (1,197) MER ↓ | All, format-neutral MER ↓ | CJK-only (591) MER ↓ | Code-switched (373) MER ↓ | CS embedded CJK CER ↓ | CS embedded EN WER ↓ | EN-only (233) WER ↓ | 3+ switches (97) MER ↓ | Boundary errors ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Whisper zero-shot | 20.07% | 19.73% | 18.84% | 19.63% | 18.13% | 43.70% | 26.66% | 19.39% | 411 |
| Qwen zero-shot | 11.34% | 11.30% | 7.34% | 12.47% | 11.24% | 32.17% | 20.59% | 12.19% | 352 |
| exp1 | 13.08% | 13.12% | 14.33% | 10.54% | 8.60% | 24.97% | 18.79% | 11.11% | 243 |
| exp2 | 10.97% | 10.99% | 9.56% | 10.05% | 8.54% | 22.75% | 19.28% | 10.40% | 244 |
| exp3 | 11.02% | 11.04% | 9.33% | 10.42% | 8.71% | 23.49% | 19.20% | 10.73% | 243 |
| exp5 | 10.01% | 10.04% | 7.98% | 9.73% | 7.55% | 25.40% | 18.87% | 10.02% | 242 |
| exp5b | 9.83% | 9.82% | 7.29% | 9.82% | 7.55% | 26.56% | 19.11% | 10.07% | 251 |
| exp5c | 9.75% | 9.74% | 6.89% | 9.85% | 7.70% | 26.46% | 19.85% | 9.98% | 241 |

### Table D — ASCEND output failures that the headline MER does not show

| Model | Utterances with `[UNK]` (markers) | MER if each `[UNK]` is an error ↓ | No CJK in output, CJK-only refs (591) | No CJK in output, code-switched refs (373) | No scorable output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Whisper zero-shot | 0 (0) | 20.07% | 124 | 61 | 9 |
| Qwen zero-shot | 0 (0) | 11.34% | 10 | 32 | 7 |
| exp1 | 0 (0) | 13.08% | 3 | 15 | 0 |
| exp2 | 0 (0) | 10.97% | 0 | 16 | 0 |
| exp3 | 0 (0) | 11.02% | 0 | 10 | 0 |
| exp5 | 65 (68) | 10.20% | 2 | 13 | 3 |
| exp5b | 17 (18) | 9.89% | 3 | 16 | 0 |
| exp5c | 7 (7) | 9.77% | 1 | 14 | 0 |

### Paired bootstrap tables (B = 5,000, seed 42)

Cells are candidate minus baseline in percentage points with a 95% interval; negative is better. A cell without a p-value had no resample across zero, which is p = 0.0004 under the two-sided rule `2 * (k + 1) / (B + 1)`. `n.s.` marks p ≥ 0.05. There is no correction for multiple comparisons.

### Table E — ASCEND comparisons

| Baseline → candidate | All MER | All MER, format-neutral | Code-switched MER | CS embedded EN WER | CJK-only MER | EN-only WER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Whisper zero-shot → exp1 | -6.99 [-9.92, -2.30], p=0.007 | -6.61 [-9.53, -1.90], p=0.010 | -9.09 [-11.31, -7.10] | -18.73 [-24.68, -13.34] | -4.51 [-10.51, +5.85], p=0.394 (n.s.) | -7.88 [-10.53, -5.29] |
| Whisper zero-shot → exp2 | -9.10 [-10.39, -7.90] | -8.74 [-10.01, -7.58] | -9.58 [-11.76, -7.56] | -20.95 [-27.26, -14.97] | -9.28 [-10.93, -7.68] | -7.38 [-9.77, -5.00] |
| Whisper zero-shot → exp3 | -9.05 [-10.32, -7.88] | -8.69 [-9.94, -7.53] | -9.22 [-11.45, -7.27] | -20.21 [-26.30, -14.50] | -9.52 [-11.18, -7.93] | -7.47 [-9.87, -5.05] |
| exp1 → exp2 | -2.11 [-6.36, +0.15], p=0.162 (n.s.) | -2.14 [-6.38, +0.13], p=0.145 (n.s.) | -0.49 [-1.15, +0.19], p=0.165 (n.s.) | -2.22 [-4.96, +0.64], p=0.140 (n.s.) | -4.77 [-14.85, +0.37], p=0.340 (n.s.) | +0.49 [-0.95, +2.00], p=0.553 (n.s.) |
| exp2 → exp3 | +0.05 [-0.29, +0.39], p=0.783 (n.s.) | +0.05 [-0.29, +0.39], p=0.783 (n.s.) | +0.36 [-0.22, +0.92], p=0.221 (n.s.) | +0.74 [-1.62, +2.98], p=0.568 (n.s.) | -0.24 [-0.65, +0.16], p=0.258 (n.s.) | -0.08 [-1.34, +1.22], p=0.934 (n.s.) |
| Qwen zero-shot → exp2 | -0.37 [-1.08, +0.33], p=0.308 (n.s.) | -0.32 [-1.03, +0.39], p=0.383 (n.s.) | -2.42 [-3.61, -1.27] | -9.42 [-13.57, -5.37] | +2.22 [+1.48, +3.00] | -1.31 [-3.71, +0.97], p=0.273 (n.s.) |
| Qwen zero-shot → exp5 | -1.33 [-1.99, -0.68] | -1.27 [-1.93, -0.61] | -2.74 [-3.89, -1.73] | -6.77 [-10.94, -2.99], p=0.001 | +0.64 [-0.04, +1.34], p=0.073 (n.s.) | -1.72 [-3.97, +0.50], p=0.151 (n.s.) |
| Qwen zero-shot → exp5b | -1.51 [-2.11, -0.92] | -1.49 [-2.10, -0.90] | -2.65 [-3.69, -1.69] | -5.61 [-9.01, -2.49], p=0.001 | -0.04 [-0.50, +0.43], p=0.897 (n.s.) | -1.48 [-3.60, +0.59], p=0.180 (n.s.) |
| Qwen zero-shot → exp5c | -1.59 [-2.16, -1.02] | -1.56 [-2.14, -0.98] | -2.62 [-3.62, -1.69] | -5.71 [-9.45, -2.31], p=0.001 | -0.45 [-0.95, +0.06], p=0.092 (n.s.) | -0.74 [-3.00, +1.42], p=0.545 (n.s.) |
| exp5 → exp5b | -0.18 [-0.63, +0.27], p=0.440 (n.s.) | -0.22 [-0.67, +0.24], p=0.364 (n.s.) | +0.09 [-0.62, +0.85], p=0.825 (n.s.) | +1.16 [-1.72, +4.23], p=0.440 (n.s.) | -0.68 [-1.31, -0.09], p=0.028 | +0.25 [-1.30, +1.73], p=0.807 (n.s.) |
| exp5b → exp5c | -0.08 [-0.36, +0.21], p=0.595 (n.s.) | -0.08 [-0.36, +0.21], p=0.595 (n.s.) | +0.04 [-0.42, +0.52], p=0.915 (n.s.) | -0.11 [-1.57, +1.26], p=0.932 (n.s.) | -0.41 [-0.74, -0.13], p=0.005 | +0.74 [-0.16, +1.72], p=0.126 (n.s.) |
| exp2 → exp5c | -1.22 [-1.77, -0.67] | -1.25 [-1.80, -0.69] | -0.20 [-1.08, +0.65], p=0.663 (n.s.) | +3.70 [+0.31, +7.23], p=0.036 | -2.67 [-3.49, -1.87] | +0.57 [-1.06, +2.25], p=0.533 (n.s.) |

### Table F — FLEURS comparisons (`raw_transcription` references)

| Suite, baseline → candidate | Strict | Strict, resampling unique texts | Strict, refs without digits | Format-neutral |
| :--- | :---: | :---: | :---: | :---: |
| ZH CER: Whisper zero-shot → exp1 | +3.20 [+2.49, +3.95] | +3.20 [+2.42, +4.06] | +0.81 [+0.44, +1.21] | +1.24 [+0.84, +1.65] |
| ZH CER: Whisper zero-shot → exp2 | +1.89 [+1.32, +2.46] | +1.89 [+1.28, +2.51] | +1.92 [+1.41, +2.44] | +1.84 [+1.32, +2.41] |
| ZH CER: Whisper zero-shot → exp3 | +1.64 [+1.13, +2.18] | +1.64 [+1.07, +2.22] | +1.75 [+1.25, +2.29] | +1.85 [+1.37, +2.39] |
| ZH CER: exp1 → exp2 | -1.31 [-2.09, -0.56] | -1.31 [-2.23, -0.46], p=0.005 | +1.11 [+0.60, +1.64] | +0.60 [+0.12, +1.10], p=0.014 |
| ZH CER: Qwen zero-shot → exp5 | +9.43 [+8.30, +10.63] | +9.43 [+8.05, +10.86] | +10.97 [+9.72, +12.25] | +11.37 [+10.27, +12.52] |
| ZH CER: Qwen zero-shot → exp5b | +13.82 [+12.04, +15.87] | +13.82 [+11.76, +16.06] | +15.05 [+13.23, +17.13] | +15.75 [+13.86, +17.95] |
| ZH CER: Qwen zero-shot → exp5c | -1.15 [-1.71, -0.60] | -1.15 [-1.85, -0.52] | +0.20 [-0.17, +0.68], p=0.355 (n.s.) | -0.12 [-0.41, +0.18], p=0.453 (n.s.) |
| ZH CER: exp5b → exp5c | -14.97 [-16.92, -13.25] | -14.97 [-17.09, -13.03] | -14.85 [-16.85, -13.01] | -15.87 [-18.06, -13.94] |
| JA CER: Whisper zero-shot → exp1 | -0.69 [-3.13, +0.73], p=0.730 (n.s.) | -0.69 [-3.17, +0.75], p=0.717 (n.s.) | -1.52 [-5.42, +0.58], p=0.680 (n.s.) | -0.70 [-3.16, +0.72], p=0.728 (n.s.) |
| JA CER: Whisper zero-shot → exp2 | -1.46 [-3.89, -0.07], p=0.020 | -1.46 [-3.94, -0.05], p=0.028 | -1.98 [-5.90, +0.11], p=0.130 (n.s.) | -1.25 [-3.71, +0.14], p=0.188 (n.s.) |
| JA CER: Whisper zero-shot → exp3 | -1.41 [-3.86, -0.03], p=0.035 | -1.41 [-3.88, -0.01], p=0.046 | -1.96 [-5.90, +0.11], p=0.144 (n.s.) | -1.21 [-3.68, +0.18], p=0.253 (n.s.) |
| JA CER: exp1 → exp2 | -0.77 [-1.17, -0.39] | -0.77 [-1.19, -0.34] | -0.46 [-0.95, -0.02], p=0.043 | -0.55 [-0.94, -0.17], p=0.007 |
| JA CER: Qwen zero-shot → exp5 | +2.64 [+1.75, +3.52] | +2.64 [+1.59, +3.71] | +2.95 [+2.01, +3.90] | +2.98 [+2.10, +3.84] |
| JA CER: Qwen zero-shot → exp5b | +4.16 [+1.25, +9.15] | +4.16 [+1.10, +9.07], p=0.001 | +2.29 [+1.34, +3.23] | +4.36 [+1.46, +9.35] |
| JA CER: Qwen zero-shot → exp5c | -0.95 [-1.63, -0.27], p=0.006 | -0.95 [-1.70, -0.19], p=0.014 | -0.48 [-1.22, +0.33], p=0.228 (n.s.) | -0.96 [-1.59, -0.32], p=0.002 |
| JA CER: exp5b → exp5c | -5.11 [-9.99, -2.29] | -5.11 [-9.97, -2.23] | -2.76 [-3.59, -1.94] | -5.32 [-10.21, -2.52] |
| EN WER: Whisper zero-shot → exp1 | +2.49 [+1.69, +3.45] | +2.49 [+1.63, +3.48] | +0.75 [+0.32, +1.19], p=0.001 | +1.08 [+0.66, +1.54] |
| EN WER: Whisper zero-shot → exp2 | -0.01 [-0.41, +0.38], p=0.986 (n.s.) | -0.01 [-0.44, +0.40], p=0.982 (n.s.) | +0.06 [-0.30, +0.43], p=0.763 (n.s.) | -0.04 [-0.39, +0.32], p=0.865 (n.s.) |
| EN WER: Whisper zero-shot → exp3 | +0.25 [-0.16, +0.66], p=0.257 (n.s.) | +0.25 [-0.20, +0.69], p=0.278 (n.s.) | +0.18 [-0.19, +0.56], p=0.368 (n.s.) | +0.12 [-0.24, +0.48], p=0.551 (n.s.) |
| EN WER: exp1 → exp2 | -2.51 [-3.49, -1.64] | -2.51 [-3.55, -1.59] | -0.68 [-1.17, -0.22], p=0.004 | -1.12 [-1.64, -0.63] |
| EN WER: Qwen zero-shot → exp5 | +0.32 [-0.17, +0.83], p=0.197 (n.s.) | +0.32 [-0.23, +0.87], p=0.260 (n.s.) | +0.37 [-0.10, +0.86], p=0.139 (n.s.) | +0.35 [-0.09, +0.83], p=0.128 (n.s.) |
| EN WER: Qwen zero-shot → exp5b | +0.28 [-0.18, +0.76], p=0.232 (n.s.) | +0.28 [-0.24, +0.82], p=0.292 (n.s.) | +0.41 [-0.08, +0.89], p=0.108 (n.s.) | +0.32 [-0.10, +0.76], p=0.135 (n.s.) |
| EN WER: Qwen zero-shot → exp5c | -0.43 [-0.86, +0.04], p=0.069 (n.s.) | -0.43 [-0.87, +0.01], p=0.062 (n.s.) | -0.37 [-0.80, +0.10], p=0.121 (n.s.) | -0.39 [-0.80, +0.05], p=0.086 (n.s.) |
| EN WER: exp5b → exp5c | -0.71 [-1.20, -0.18], p=0.012 | -0.71 [-1.28, -0.14], p=0.018 | -0.78 [-1.27, -0.21], p=0.012 | -0.71 [-1.17, -0.22], p=0.006 |

### Table G — Whisper zero-shot → exp2, with and without wrong-language outputs

Zero-shot Whisper returned no CJK for 124 CJK-only and 61 code-switched utterances. They hold 24.7% of its ASCEND errors. Of the 198 embedded-English errors that exp2 removes, 101 are in those code-switched utterances.

| Metric | Utterances | Zero-shot | exp2 | Difference (pp) |
| :--- | :---: | :---: | :---: | :---: |
| ASCEND MER | 1,197 | 20.07% | 10.97% | -9.10 [-10.39, -7.90] |
| ASCEND MER, excluding them | 1,012 | 16.10% | 10.43% | -5.67 [-6.56, -4.81] |
| CS embedded EN WER | 373 | 43.70% | 22.75% | -20.95 [-27.26, -14.97] |
| CS embedded EN WER, excluding them | 312 | 35.67% | 22.05% | -13.62 [-18.37, -9.06] |
<!-- AUTO-GENERATED-AUDIT-TABLES:END -->

---

## 3. What the comparisons show

Differences are candidate minus baseline in percentage points (pp), computed before rounding and followed by the 95% interval. "Significant" means that the interval excludes zero.

### Code-switched speech

- **The gain is large.** From zero-shot Whisper to `exp2`, MER on the 373 code-switched utterances falls by 9.58 pp [−11.76, −7.56]. WER on their English words falls by 20.95 pp [−27.26, −14.97], which is 48% of the baseline value. CER on their Chinese characters falls from 18.13% to 8.54%.
- **About half of the English-word gain comes from whole utterances in the wrong language.** Zero-shot Whisper wrote no Chinese characters for 61 code-switched and 124 Chinese-only utterances. In 176 of these 185 cases it wrote Latin letters, mostly English; the other 9 were in Korean or Cyrillic script. The 185 utterances hold 24.7% of its ASCEND errors, and the 61 code-switched ones hold 101 of the 198 English-word errors that `exp2` removes. Without them, WER on English words still falls from 35.67% to 22.05% (table G).
- **Part of the Chinese-only gain is a writing convention.** 73 of the 124 Chinese-only cases are filler sounds such as `嗯`, which Whisper writes as `Mm-hmm`. Without the 76 references that hold only fillers, Chinese-only MER falls by 7.24 pp (16.75% to 9.51%) instead of 9.28 pp. [diagnostics.json](diagnostics.json) has these values for every model.
- **The Whisper baseline chooses the language by itself.** No run with a fixed language was made, so part of this gap may be closed without training.
- **`exp2` is better than zero-shot Qwen3-ASR on code-switched speech and worse on Chinese-only speech.** The differences are −2.42 pp [−3.61, −1.27] and +2.22 pp [+1.48, +3.00]. Over all of ASCEND they cancel out: −0.37 pp [−1.08, +0.33].
- **`exp5c` has the lowest overall MER, but not because of code-switching.** Against `exp2` it gains 1.22 pp overall [−1.77, −0.67], mostly on Chinese-only utterances (−2.67 pp). Code-switched MER does not differ significantly (−0.20 pp, p = 0.663). On English words `exp2` is better by 3.70 pp [+0.31, +7.23].

### Chinese: two conclusions depend on number formats

- **`exp5c` returns to the zero-shot level; it does not beat it.** The main score improves by 1.15 pp [−1.71, −0.60]. With formats unified the difference is −0.12 pp [−0.41, +0.18]. On the 272 references without digits it is +0.20 pp [−0.17, +0.68].
- **`exp2` is not better than `exp1`.** The main score favours `exp2` by 1.31 pp. With formats unified it is worse by 0.60 pp [+0.12, +1.10], and on references without digits by 1.11 pp [+0.60, +1.64].
- **All three Whisper recipes lose accuracy in Chinese under both scores.** The increase is 1.64 to 3.20 pp on the main score and 1.24 to 1.85 pp on the format-neutral score.

### Chinese: collapse and recovery of the Qwen3-ASR recipes

- **The errors are wrong characters.** Substitutions rise from 356 (zero-shot) to 1,435 (`exp5`) and 1,786 (`exp5b`), then fall to 208 (`exp5c`). Scoring ignores spaces, so spacing alone cannot cause this.
- **The FLEURS text column is the only recorded difference between `exp5b` and `exp5c`.** `exp5b` used `transcription` for replay and validation. In the test split, 344 of 350 Chinese references in that column have spaces between characters. `exp5c` used `raw_transcription`, which has none.
- **Every recipe trained on the spaced column learned to write spaces.** They appear in 97.4% to 100% of the Chinese outputs of `exp2`, `exp3`, `exp5` and `exp5b`, and in at most 0.3% for the other models.
- **A possible mechanism is token fragmentation.** The spaces raise the token count of these 350 references by a factor of 3.02 with the Qwen tokenizer and 1.69 with the Whisper tokenizer. A model trained on them has to write Chinese in much smaller pieces. This was not isolated: the two columns also differ in punctuation and capital letters, and the validation text that selects the checkpoint changed with them.
- **`exp2` and `exp3` were trained on the spaced column too.** No Whisper recipe has been retrained on the other column, so its share of their Chinese loss is unknown.

### Japanese and English

- **The Japanese gain of `exp2` is uncertain.** It is −1.46 pp [−3.89, −0.07] on the main score and −1.25 pp [−3.71, +0.14] on the format-neutral score. `exp3` behaves the same way.
- **`exp5` and `exp5b` also damage Japanese**, by 2.64 pp and 4.16 pp. `exp5c` is better than the zero-shot model by 0.95 pp [−1.63, −0.27]. On the 233 references without digits the difference is not significant (−0.48 pp, p = 0.228).
- **Only `exp1` raises the English error rate significantly**: +2.49 pp [+1.69, +3.45]. More than half of that comes from the way numbers and abbreviations are written: the format-neutral increase is 1.08 pp [+0.66, +1.54].

### Single utterances that move an average

- **`exp1`, ASCEND utterance 949.** On a 3.3 s clip the model wrote `公` 224 times: 222 errors for 13 reference tokens. Without this clip, `exp1` scores 11.15% and `exp2` 10.97% (−0.18 pp, p = 0.425).
- **`exp5b`, FLEURS Japanese utterance 115.** A repetition loop caused 371 errors for 63 characters. Without it, the change from `exp5b` to `exp5c` is −3.09 pp [−4.37, −2.06] instead of −5.11 pp.

### DoRA and LoRA

`exp3` (DoRA) and `exp2` (LoRA) do not differ significantly on ASCEND: +0.05 pp [−0.29, +0.39]. Their learning rates differ as well (8e-5 and 1e-4). This result does not show that the methods are equal.

---

## 4. How the scores are computed

### Main score (strict)

Reference and output go through the same steps: remove tags in angle or square brackets, apply Unicode NFKC, convert Traditional to Simplified Chinese (OpenCC `t2s`), lowercase, and replace punctuation with spaces.

- **MER** counts each Chinese or Japanese character and each Latin word or number as one token. **CER** counts characters without spaces. **WER** counts words. All are total errors divided by total reference length.
- **Numbers are not unified.** `二十` and `20` count as different.
- **Other scripts are not tokens.** MER ignores Korean, Cyrillic or Thai text, so such an output counts as missing words only. The last column of table D counts the outputs without any scorable token.
- **A curly apostrophe splits a word.** `don’t` becomes two words and `don't` stays one. The published scores were computed this way, so the rule is kept.
- **Script conversion matters for zero-shot Whisper**, which often writes Traditional Chinese. Without conversion its ASCEND MER is 24.59% instead of 20.07%. Every other model changes by 0.03 pp or less. Scoring stops with an error when OpenCC is missing. The conversion also changes characters in 318 of the 350 Japanese references, on both sides of the comparison. Without it the Japanese CER of `exp5c` changes by 0.006 pp.

### Format-neutral score

The second score adds rules for written form. They apply to reference and output separately, so neither side is fitted to the other:

- Chinese and Japanese numerals, years, dates, times, percentages, fractions, decimals and thousands separators
- English number words, ordinals, decades and a few abbreviations (`doctor` and `dr`, `okay` and `ok`)
- Parentheses that contain Latin letters are removed from Chinese and Japanese text. 43 of the 350 Chinese references have them, mostly the original spelling of a name.

Known properties:

- Numbers are compared by value, so `three`, `3` and `三` are equal. On code-switched speech this can hide a number written in the wrong language.
- Currency symbols and measurement units are not unified.
- It is not always lower than the main score. It keeps decimal points and percent signs, which the main score removes, so losing one counts as an error. The Japanese scores of `exp2`, `exp3` and `exp5` are slightly higher for this reason.
- A few parentheses may have been read aloud (`FBI`, `safari`), and the rule removes those too.

### Two FLEURS reference columns

FLEURS offers each text as `transcription` and as `raw_transcription`. Normalization removes almost all differences: scoring one column against the other gives 0.18% CER in Chinese, 0.00% CER in Japanese and 0.13% WER in English. Table A shows both. All comparisons use `raw_transcription`.

### Paired bootstrap

- Utterances are resampled 5,000 times with seed 42, with the same draw for both models. Intervals are the 2.5th and 97.5th percentiles.
- `p = min(1, 2 × (k + 1) / (B + 1))`, where `k` counts the resamples on the other side of zero and `B` is 5,000. The smallest possible value is 0.0004.
- ASCEND comparisons use MER, Chinese and Japanese use CER, and English uses WER.
- Some FLEURS texts are read by several speakers: the 350 clips contain 251 (Chinese), 240 (Japanese) and 264 (English) different texts. Table F therefore repeats the test with whole texts resampled. No conclusion changes.
- There is no correction for multiple comparisons. A difference that is not significant is not proof that two models are equal.

### `[UNK]` markers

36 ASCEND references contain 38 literal `[UNK]` markers. Scoring removes them like any other tag. The training text contains them too, and the Qwen3-ASR recipes learned to write them: in 65 outputs of `exp5`, 17 of `exp5b` and 7 of `exp5c`. Counting each one as an error raises MER by at most 0.19 pp (table D). New training runs remove them from the labels unless `strip_unk_labels: false` is set.

---

## 5. Provenance of every experiment

For each of the 8 archived models the archive holds four prediction files, one per test set. The files are private. [audit_summary.json](audit_summary.json) lists the start of each file's SHA-256 hash, and the error counts are public.

### Recipes

| Experiment | Adapter | Rank / alpha | Learning rate | Batch × accumulation | Epochs | Replay: clips (audio) | Checkpoint kept |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| `exp1` | LoRA on `q`, `v` | 32 / 64 | 1e-4 | 8 × 4 † | 3 | none | lowest ASCEND validation MER |
| `exp2` | LoRA on all linear layers | 32 / 64 | 1e-4 | 8 × 4 † | 3 | 15% (43%) | lowest ASCEND validation MER |
| `exp3` | DoRA on all linear layers | 32 / 64 | 8e-5 | 8 × 4 | 3 | 15% (43%) | lowest ASCEND validation MER |
| `exp4` | PiSSA on all linear layers | 32 / 32 | 8e-5 | 8 × 4 | 3 | 15% (43%) | not trained |
| `exp5` | LoRA on attention and MLP layers | 32 / 64 | 1e-4 | 4 × 8 | 3 | 20% (52%) | the last one |
| `exp5b` | LoRA on attention and MLP layers | 16 / 32 | 2e-5 | 4 × 8 | 2 | 25% (59%) | lowest joint validation loss |
| `exp5c` | LoRA on attention and MLP layers | 16 / 32 | 2e-5 | 4 × 8 | 2 | 25% (59%) | lowest joint validation loss |

- Replay is a share of the training clips. The share of audio in brackets is an estimate. It uses the mean clip lengths of the test splits (ASCEND 2.72 s; FLEURS Chinese 11.77 s, Japanese 13.12 s, English 9.84 s), because the training clip lengths were not archived.
- Joint validation loss covers ASCEND plus 100 validation clips per FLEURS language.
- † The configured batch of `exp1` and `exp2` changed from 16 × 2 to 8 × 4 in `3634745`, the evening before their results were recorded. Which one ran is not recorded. The effective batch is 32 in both cases.

### Runs

| Experiment | Configuration | FLEURS text column | Seed | Hardware | Code | Recorded in | Weights and training log |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `exp0`, both zero-shot models | [exp0_baseline.yaml](../configs/exp0_baseline.yaml) | not trained | not trained | Colab L4 | `473a563` | `60d8146` | public base models |
| `exp1` | [exp1_whisper_lora_attn.yaml](../configs/exp1_whisper_lora_attn.yaml) | no FLEURS in training | 42 | not recorded | `6727aad` or earlier | `d76f8b8` | not archived |
| `exp2` | [exp2_whisper_lora_all.yaml](../configs/exp2_whisper_lora_all.yaml) | `transcription` | 42 | not recorded | `6727aad` or earlier | `d76f8b8` | merged model and exports on the author's computer; log not archived |
| `exp3` | [exp3_whisper_dora_replay.yaml](../configs/exp3_whisper_dora_replay.yaml) | `transcription` | 42 | Colab A100 | `1dcae47` or earlier | `4dc4045` | not archived |
| `exp4` | [exp4_whisper_pissa_replay.yaml](../configs/exp4_whisper_pissa_replay.yaml) | – | – | – | – | – | never trained |
| `exp5` | [exp5_qwen3_asr_lora.yaml](../configs/exp5_qwen3_asr_lora.yaml) | `transcription` | 42 | not recorded | `6727aad` to `1dcae47` | `437466d` | not archived |
| `exp5b` | [exp5b_qwen3_asr_lora_reg.yaml](../configs/exp5b_qwen3_asr_lora_reg.yaml) | `transcription`, also for validation | 42 | not recorded | `0b23194` | `280bc7f` | not archived |
| `exp5c` | [exp5c_qwen3_asr_lora_raw.yaml](../configs/exp5c_qwen3_asr_lora_raw.yaml) | `raw_transcription`, also for validation | 42 | not recorded | `5403d14` | `b131eef` | adapter and log on the author's private Google Drive; [summary](provenance/exp5c_training_record.json) |

- **Code is inferred.** No run stored its commit. The column gives the last code change before the result was recorded.
- **Hardware** comes from the notes in the commit that recorded the result.
- **Seed 42 did not cover the adapters.** It fixed the data mix and the order of the training batches. Every adapter was created before a seed was set, so its starting weights cannot be reproduced. The training code now sets the seed first.
- **New runs record more.** `train_summary.json` now stores the seed, the clip count and text column of every source, and the code commit.

### The training record of `exp5c`

[exp5c_training_record.json](provenance/exp5c_training_record.json) holds values read from the training log, the adapter configuration and the trainer state, together with the SHA-256 hashes of those files.

- **Start.** The run used the `exp5b` file with a different `output_dir`, right after the FLEURS entries moved to `raw_transcription`. The separate `exp5c` file was written later.
- **Training data.** 12,713 clips: 9,538 from ASCEND and 1,058 Chinese, 1,060 Japanese and 1,057 English clips from FLEURS. Replay is 24.97%. SwitchLingua was skipped because access to it is restricted.
- **Validation data.** 385 ASCEND clips and 100 per FLEURS language.
- **Trained parameters.** 11,640,832 of 794,066,944 (1.466%). Of these, 1,548,288 are in the audio encoder, because the target names also match 54 of its layers.
- **One interruption.** The first process last reported step 661 of 796. A second process continued from step 600, which is also the checkpoint that was kept (validation loss 0.3279).
- **`train_loss` = 0.4696 is not the average loss.** After a restart the Trainer divides the loss of the resumed part by all 796 steps. The logged losses of the whole run average 2.46.
- **Not in the log:** GPU model, commit, seed, weight decay, text column and dataset revisions. The text column follows from the code at `5403d14` and from the references saved with the predictions.

### Differences between the configuration files and the archived runs

A rerun gives a new model, not a copy of the archived one. Known differences:

- **`exp3`** ran with batch 8, accumulation 4 and no gradient checkpointing. Its file uses 4 × 8 with checkpointing, which fits an L4.
- **Language label of the Qwen3-ASR targets.** All ASCEND training clips were labelled `language Chinese`, including those in English only. The code now labels the latter `language English`.
- **Whisper label prefix.** The training labels had no language or task token, but decoding added both. The files of `exp1` to `exp3` keep this with `decoder_prefix: "sot_notimestamps"`. The default for new runs is `language_task`. The effect was not measured.
- **Dataset and model revisions** were not pinned.

### Values without a surviving record

These values were written down during the project. The logs or predictions behind them were not kept, so they cannot be checked.

| Value | As noted | First noted in |
| :--- | :--- | :--- |
| CTranslate2 INT8 export of `exp2`, ASCEND | MER 10.84% | `280bc7f` |
| Same export, FLEURS scored against `transcription` | Chinese CER 10.05%, Japanese CER 4.52%, English WER 4.65% | `280bc7f` |
| Mean real-time factor of the zero-shot models | Whisper 0.0273, Qwen3-ASR 0.0381 | `60d8146` |
| `exp3` training on the A100 | 1,053 steps, 4.79 s per step, training loss 0.3045 | `4dc4045` |
| `exp5` training | training loss 0.2482 | `437466d` |
| `exp5b` checkpoint kept | step 700 of 796 | `280bc7f` |
| Code-switched MER by speaker (223 and 150 utterances) | `exp2` minus zero-shot Qwen3-ASR: −1.63 and −3.85 pp; `exp5c` minus `exp2`: −0.62 and +0.56 pp | `602dce9` |

### Exports of `exp2`

The weights are not published. These hashes identify the files used in section 6.

| Export | Folder size (bytes) | Weight file | SHA-256 |
| :--- | ---: | :--- | :--- |
| Merged model, FP16 | 1,623,462,596 | `model.safetensors` | `987b57b5400523b3e04a9bb3664d683a342be9a3bb153c16aac39a5cfb89cb65` |
| CTranslate2 INT8 | 819,055,973 | `model.bin` | `1e0572404cb58766058d147f9815d76753cdeea529ed9d96e6fe1c9a669ae1bc` |
| MLX FP16 | 1,613,978,492 | `weights.safetensors` | `868820bb681c1b3a53ac85de9653ce3199851ea8d1c4f87d15967fb7a2f9a481` |
| MLX 4-bit | 463,464,397 | `weights.safetensors` | `b00f3559e024f3679029a77e47611a8dd40435dcb8fdd2c5d8df38234d6c76f3` |

---

## 6. Local inference on an Apple M1

`polyglot-asr benchmark-edge` ran three exports of `exp2` on the same 30 ASCEND test clips: 83.4 s of audio, 303 reference tokens, one timed pass each. 16 clips are Chinese only, 10 are code-switched and 4 are English only. [diagnostics.json](diagnostics.json) holds the values below.

| | CTranslate2 INT8 | MLX FP16 | MLX 4-bit |
| :--- | ---: | ---: | ---: |
| Processor | CPU | GPU | GPU |
| Decoding | beam search (beam = 5) | greedy | greedy |
| Disk (MB) | 819.1 | 1,614.0 | 463.5 |
| Peak memory (MB) | 1,454.6 | 1,238.9 | 704.6 |
| Cold load (s) | 0.49 | 1.98 | 1.18 |
| Inference time (s) | 219.9 | 83.5 | 89.0 |
| Real-time factor | 2.636 | 1.001 | 1.067 |
| MER (%) | 10.89 | 13.20 | 13.53 |
| Substitutions / deletions / insertions | 22 / 4 / 7 | 21 / 6 / 13 | 23 / 6 / 12 |
| MER without clip 5 (%) | 10.93 | 11.26 | 11.59 |

| MER difference (candidate − baseline) | All 30 clips (pp) | p | Without clip 5 (pp) | p |
| :--- | ---: | ---: | ---: | ---: |
| MLX FP16 − CTranslate2 INT8 | +2.31 [−0.53, +8.13] | 0.294 | +0.33 [−0.72, +1.61] | 0.758 |
| MLX 4-bit − CTranslate2 INT8 | +2.64 [−0.58, +8.40] | 0.199 | +0.66 [−0.82, +2.27] | 0.511 |
| MLX 4-bit − MLX FP16 | +0.33 [−0.79, +1.48] | 0.798 | +0.33 [−0.74, +1.42] | 0.797 |

- **No export ran faster than real time.** Whisper pads every clip to 30 s, so short clips are the slow case and these factors do not apply to long recordings.
- **The table does not rank the engines.** CTranslate2 ran on the CPU with beam search, MLX on the GPU with greedy decoding.
- **No accuracy difference is significant, and 30 clips are too few to show that the exports are equal.** Most of the gap to CTranslate2 comes from clip 5 (counting from 0), where both MLX exports repeat `哦`. It is 0.9 s long and has one reference token.
- **Peak memory** is the resident memory of the process. It may not include all GPU allocations.

---

## 7. Limits

- **One training run per recipe.** The intervals cover the choice of test utterances, not the variation between training runs.
- **Two speakers in ASCEND test.** Results may differ for other speakers, accents and topics.
- **Replay and regression test share a source.** Both come from FLEURS, in different splits. No single-language test from another domain was run, so losses outside FLEURS are unknown.
- **Later recipes were designed with test results in view.** The replay share of `exp5` was raised after zero-shot Qwen3-ASR scored 9.0% CER on FLEURS Japanese. `exp5b` and `exp5c` followed the test results of the run before them. Their scores may therefore be optimistic.
- **No Japanese-English code-switching.** SwitchLingua was planned, but access is restricted and every run skipped it.

---

## 8. Published scores for orientation

Model versions, test subsets and text normalization differ, so only rough comparisons are possible. This repository tests Whisper-large-v3-turbo and uses 350 FLEURS utterances per language. The Qwen3-ASR report does not say how it treats numbers.

| Source | Model | Test set | Published (%) | Zero-shot here, strict (%) | Zero-shot here, format-neutral (%) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| [Qwen3-ASR Technical Report](https://arxiv.org/abs/2601.21337), Table 3 | Qwen3-ASR-0.6B | FLEURS Chinese, CER | 2.88 | 7.42 | 3.03 |
| | Qwen3-ASR-0.6B | FLEURS English, WER | 4.39 | 4.90 | 4.29 |
| | Whisper-large-v3 | FLEURS Chinese, CER | 4.09 | 8.45 (turbo) | 5.55 (turbo) |
| | Whisper-large-v3 | FLEURS English, WER | 4.08 | 4.88 (turbo) | 4.40 (turbo) |
| [Peng et al.](https://arxiv.org/abs/2305.11095), Table 4 | Whisper Large, default prompt | ASCEND test, MER | 22.8 | 20.07 (turbo) | 19.73 (turbo) |
| | Whisper Large, Mandarin and English tokens combined | ASCEND test, MER | 20.9 | not run | not run |
