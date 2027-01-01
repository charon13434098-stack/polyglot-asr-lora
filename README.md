<div align="center">

# Polyglot ASR LoRA

**Fine-tuning speech recognition for Mandarin-English code-switching, and measuring what it costs in other languages**

[![CI](https://github.com/charon13434098-stack/polyglot-asr-lora/actions/workflows/ci.yml/badge.svg)](https://github.com/charon13434098-stack/polyglot-asr-lora/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Edge Backends](https://img.shields.io/badge/edge-Apple%20MLX%20%7C%20CTranslate2-000000)](#5-export-and-local-benchmark)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

<p>
  <a href="#results">Results</a> ·
  <a href="#local-inference-on-an-apple-m1">Apple M1</a> ·
  <a href="#limits">Limits</a> ·
  <a href="#experimental-design">Design</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/results.md">Full results</a>
</p>

</div>

This project fine-tunes two open speech recognizers, Whisper-large-v3-turbo and Qwen3-ASR-0.6B, for conversations that switch between Mandarin and English. It then measures what the training costs in ordinary Chinese, Japanese and English speech. The repository holds the training and evaluation code, the per-utterance error counts behind the published scores, and tools for running the merged model on a Mac.

Japanese-English mixing is planned but not covered yet. The corpus for it, SwitchLingua, needs access approval and was skipped in every run.

---

## Results

<p align="center">
  <img src="docs/assets/ablation_overview.png" alt="Error rates of eight models on Mandarin-English conversation, and the change each fine-tuning recipe causes on Chinese, Japanese and English FLEURS speech with 95% confidence intervals" width="100%" />
</p>

- **Code-switched speech improves clearly.** On the 373 test utterances that mix Chinese and English, the Whisper recipe `exp2` lowers the mixed error rate (MER) from 19.63% to 10.05%. Word error rate (WER) on their English words falls from 43.70% to 22.75%. That is 20.95 percentage points (pp), with a 95% confidence interval (CI) of 14.97 to 27.26.
- **`exp2` pays for this in Chinese.** On FLEURS, its Chinese character error rate (CER) rises by 1.89 pp, from 8.45% to 10.34%. English stays level (−0.01 pp) and Japanese improves from 6.09% to 4.63%.
- **Only `exp5c` has no significant increase in any of the three languages.** This Qwen3-ASR recipe also has the lowest MER on the whole ASCEND test set: 9.75%, against 11.34% before fine-tuning.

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

Values are percentages, and lower is better. Differences are computed before rounding. MER counts each Chinese or Japanese character and each English word or number as one token. Replay is the share of training clips taken from FLEURS, split evenly between the three languages, to limit forgetting. Each FLEURS score covers 350 utterances and uses the `raw_transcription` reference for every model.

Each recipe changes several settings at once and was trained once. The table compares recipes. It does not show the effect of a single setting.

### Trade-offs between the models

No model is best everywhere. These comparisons count against the two models highlighted above, or show no difference:

| Comparison | Measure | Difference (pp) | 95% CI |
| :--- | :--- | ---: | :---: |
| `exp2` against zero-shot Qwen3-ASR | MER, 591 Chinese-only ASCEND utterances | +2.22 | [+1.48, +3.00] |
| `exp5c` against `exp2` | WER on English words in code-switched speech | +3.70 | [+0.31, +7.23] |
| `exp2` against zero-shot Qwen3-ASR | MER, all ASCEND utterances | −0.37 | [−1.08, +0.33], not significant |
| `exp3` (DoRA) against `exp2` (LoRA) | MER, all ASCEND utterances | +0.05 | [−0.29, +0.39], not significant |

### Where the Whisper gain comes from

Zero-shot Whisper wrote no Chinese characters at all for 61 of the 373 code-switched utterances. For 60 of them it wrote Latin letters, mostly English. Repairing these accounts for 101 of the 198 English-word errors that `exp2` removes (51%). Without those 61 utterances, WER on English words still falls from 35.67% to 22.05% (−13.62 pp, 95% CI −18.37 to −9.06).

### Number formats change two conclusions about Chinese

The same number can be written as `二十` or `20`, and the Chinese FLEURS references also contain English names in parentheses. The main score counts such differences as errors. A second, format-neutral score first rewrites numbers, dates, percentages and common abbreviations into one form on both sides, and removes those parentheses.

| FLEURS Chinese CER | Main score | Format-neutral score |
| :--- | :--- | :--- |
| Zero-shot Qwen3-ASR → `exp5c` | 7.42 → 6.28: −1.15 [−1.71, −0.60] | 3.03 → 2.92: −0.12 [−0.41, +0.18], not significant |
| `exp1` → `exp2` | 11.65 → 10.34: −1.31 [−2.09, −0.56] | 6.79 → 7.39: +0.60 [+0.12, +1.10], reversed |
| `exp5b` → `exp5c` | 21.24 → 6.28: −14.97 [−16.92, −13.25] | 18.79 → 2.92: −15.87 [−18.06, −13.94] |

- **`exp5c` brings Chinese back to the zero-shot level. It does not beat it.** With formats unified, the zero-shot model scores 3.03%. That is close to the 2.88% in the [Qwen3-ASR report](https://arxiv.org/abs/2601.21337) (Table 3), which uses the full test set and does not describe its number handling.
- **The recovery from `exp5b` to `exp5c` is real recognition, not formatting.** Wrong characters (substitutions) fall from 1,786 to 208. The only recorded difference between the two runs is the FLEURS text column: one has spaces between Chinese characters and the other does not. [docs/results.md](docs/results.md) describes the likely mechanism, which has not been isolated.
- **The Japanese gain of `exp2` is less certain.** It is −1.46 pp on the main score (p = 0.020) and −1.25 pp on the format-neutral score (95% CI −3.71 to +0.14, not significant).

---

## Local Inference on an Apple M1

<p align="center">
  <img src="docs/assets/edge_m1_benchmark.png" alt="Disk size, peak memory, real-time factor and mixed error rate of three exports of exp2 on an Apple M1" width="100%" />
</p>

`exp2` with its adapter merged, measured with `polyglot-asr benchmark-edge` on 30 ASCEND test clips (83.4 s of audio, 303 reference tokens, one timed pass):

| Export | Processor and decoding | Disk (MB) | Peak memory (MB) | Cold load (s) | Real-time factor | MER (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| CTranslate2 INT8 | CPU, beam search (beam = 5) | 819.1 | 1,454.6 | 0.49 | 2.636 | 10.89 |
| MLX FP16 | GPU, greedy | 1,614.0 | 1,238.9 | 1.98 | 1.001 | 13.20 |
| MLX 4-bit | GPU, greedy | 463.5 | 704.6 | 1.18 | 1.067 | 13.53 |

- **None of the three runs faster than real time** on these short clips. Whisper pads each clip to 30 s, so long recordings would behave differently.
- **MLX FP16 was 2.6 times as fast as CTranslate2.** The comparison mixes processor, precision and decoding method, so it does not rank the engines.
- **4-bit needs 71% less disk space and 43% less memory than FP16.** Its MER is 0.33 pp higher (95% CI −0.79 to +1.48).
- **The accuracy differences are not significant, and the sample is too small to show that the formats are equal.** Against CTranslate2, FP16 is +2.31 pp (95% CI −0.53 to +8.13) and 4-bit is +2.64 pp (95% CI −0.58 to +8.40). Six of the seven extra errors of FP16 come from one 0.9 s clip with a repetition loop.

---

## What You Can Verify

```bash
python scripts/verify_archived_results.py --verify-public
```

This command recomputes the accuracy scores and the paired bootstrap intervals of the 8 archived models from [per-utterance error counts](docs/public_utterance_counts.json.gz), then compares them with [docs/audit_summary.json](docs/audit_summary.json). It needs no model, audio or GPU, and CI runs it on every push.

It does not cover the CTranslate2 score on the full test set (10.84% MER), real-time factors, or the M1 latency table. Their per-utterance records are not archived. The transcripts themselves are not published, so the step from transcript to error count can only be repeated by the author.

## Limits

- **One training run per recipe.** The intervals cover the choice of test utterances, not differences between training seeds.
- **A narrow test set.** The ASCEND test split has 2 speakers in 4 sessions.
- **Same source for replay and regression test.** Both come from FLEURS, in different splits. There is no single-language test from another domain, so costs outside FLEURS are unknown.
- **Later recipes were designed with test results in view.** The replay share of `exp5` was raised after zero-shot Qwen3-ASR scored 9.0% CER on the Japanese FLEURS test. `exp5b` and `exp5c` followed the test results of the run before them.
- **Replay is a larger share of the audio than of the clips.** FLEURS clips are longer, so 15%, 20% and 25% of clips are an estimated 43%, 52% and 59% of the training audio.
- **Script conversion matters for zero-shot Whisper.** Converting Traditional to Simplified Chinese before scoring lowers its ASCEND MER by 4.52 pp. Every other model changes by 0.03 pp or less.

---

## Why This Exists

1. **Switching inside a sentence is hard.** In `"我刚才做了个 refactor，然后跑了 unit test"`, a recognizer that settles on one language translates or drops the other.
2. **Fine-tuning can damage other languages.** `exp1`, trained without replay, raised FLEURS errors by 3.20 pp in Chinese and 2.49 pp in English (1.24 and 1.08 pp with number formats unified).
3. **Short clips can trigger repetition loops.** On one 3.3 s clip, `exp1` wrote the same character 224 times.
4. **An adapter is not yet usable software.** This repository also merges, quantizes, benchmarks and serves the model locally.

## Pipeline

```mermaid
flowchart LR
    DATA["Training data<br/>ASCEND (Mandarin-English)<br/>+ 0% to 25% FLEURS replay"] --> TRAIN["Fine-tuning<br/>Whisper: LoRA, DoRA<br/>Qwen3-ASR: LoRA"]
    TRAIN --> EVAL["Evaluation<br/>MER, CER, WER<br/>paired bootstrap"]
    EVAL --> DIAG["Error analysis<br/>analyze, dashboard"]
    TRAIN --> EXP["Export<br/>merge, CTranslate2, MLX"]
    EXP --> BENCH["Local use<br/>benchmark-edge, live demo"]
```

---

## Experimental Design

### Models
- [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) (809M parameters): LoRA on attention layers, LoRA on all linear layers, and DoRA. PiSSA is implemented and tested in code, but no PiSSA model was trained.
- [`Qwen/Qwen3-ASR-0.6B`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B): LoRA on the `thinker` module. The target names also match 54 layers in the audio encoder, so `exp5c` trains 11.64M parameters, of which 1.55M are in the encoder.

### Datasets

| Role | Dataset | Status |
| :--- | :--- | :--- |
| Mandarin-English code-switching | [`CAiRE/ASCEND`](https://huggingface.co/datasets/CAiRE/ASCEND) | Training and test. 1,197 of the 1,315 test clips are between 0.5 s and 30 s long and have text. |
| Single-language regression test | [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) | Test split, 350 utterances each in Chinese, Japanese and English |
| Replay against forgetting | `google/fleurs` train split | 15% to 25% of training clips, depending on the recipe |
| Japanese-English code-switching | [`Shelton1013/SwitchLingua_audio`](https://huggingface.co/datasets/Shelton1013/SwitchLingua_audio) | **Planned. Gated, and skipped in every run.** |

### Metrics
- **MER, CER and WER** are computed over the whole test set after Unicode normalization, Traditional-to-Simplified conversion, lowercasing and punctuation removal. The code also reports separate scores for code-switched, Chinese-only and English-only utterances.
- **Significance** comes from a paired bootstrap over utterances with 5,000 resamples, using MER for ASCEND, CER for Chinese and Japanese, and WER for English. A difference is called significant when its 95% interval excludes zero.
- **Reliability and speed**: a rule-based detector for repetition loops and overlong output, real-time factor, and peak memory of an isolated process.

[docs/results.md](docs/results.md) has the full tables, a provenance record for every experiment, and the sensitivity checks.

---

## Quick Start

### 1. Local Installation
```bash
git clone https://github.com/charon13434098-stack/polyglot-asr-lora.git
cd polyglot-asr-lora

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q && ruff check .
python scripts/verify_archived_results.py --verify-public
```

Tests that need PyTorch are skipped when it is not installed. CI installs the CPU build and runs all of them.

Optional extras:
```bash
pip install -e ".[export]"    # faster-whisper / CTranslate2 (cross-platform)
pip install -e ".[mlx]"       # mlx-whisper (Apple Silicon Macs)
pip install -e ".[figures]"   # matplotlib, for scripts/generate_figures.py
```

### 2. Training and Export on Google Colab
The notebooks in `notebooks/` mount Google Drive for checkpoints and call the files in `scripts/`:

| Notebook | Colab | Stage and planned budget | Purpose |
| :--- | :---: | :--- | :--- |
| [`01_eval_baseline.ipynb`](notebooks/01_eval_baseline.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/charon13434098-stack/polyglot-asr-lora/blob/main/notebooks/01_eval_baseline.ipynb) | Stage 0–1 (L4, ~3 CU) | Check the datasets and score the zero-shot models (`exp0`) |
| [`02_train_ablation.ipynb`](notebooks/02_train_ablation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/charon13434098-stack/polyglot-asr-lora/blob/main/notebooks/02_train_ablation.ipynb) | Stage 2–4 (L4 / A100) | Train and score the recipes `exp1` to `exp5c`, resuming after an interruption |
| [`03_export_and_report.ipynb`](notebooks/03_export_and_report.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/charon13434098-stack/polyglot-asr-lora/blob/main/notebooks/03_export_and_report.ipynb) | Stage 5 (L4, ~2 CU) | Merge the adapter, export it, and prepare the local benchmark |

See [`docs/experiment_plan.md`](docs/experiment_plan.md) for the budget and checklist.

### 3. Command Line
```bash
# Offline transcription (auto-selects MLX on Apple Silicon, else faster-whisper)
polyglot-asr transcribe sample.wav --model exports/whisper-turbo-cs-mlx --timestamps

# MER, CER of CJK characters, WER of Latin words, and suspected hallucinations
polyglot-asr score --ref refs.txt --hyp hyps.txt

# Paired bootstrap test, 5,000 resamples by default. Use cer for Chinese or Japanese, wer for English.
polyglot-asr compare --pred-a outputs/base.jsonl --pred-b outputs/lora.jsonl --metric cer

# The same comparison with number, date and abbreviation formats unified
polyglot-asr compare --pred-a outputs/base.jsonl --pred-b outputs/lora.jsonl --metric cer --format-neutral

# Combine several eval_summary.json files into one Markdown table
polyglot-asr merge-reports outputs/*/eval_summary.json -o outputs/merged_results.md
```

### 4. Error Analysis and Dashboard
Analyze one run, or compare two JSONL prediction files (`reference`, `hypothesis`, optional `id`, `index`, `duration`):

```bash
A=outputs/exp0_baseline/predictions/whisper-large-v3-turbo-zero-shot__ascend_test.jsonl
B=outputs/exp2_whisper_lora_all/eval/predictions/exp2_whisper_lora_all__ascend_test.jsonl

# Error report as Markdown and JSON
polyglot-asr analyze --predictions "$A" -o outputs/baseline-analysis

# Paired report plus a standalone interactive HTML dashboard
polyglot-asr dashboard --pred-a "$A" --pred-b "$B" --top-k 10 --seed 42 -o outputs/analysis
```

- **Standalone `dashboard.html`**: Open directly in any browser (no server or CDN required) to search transcripts, inspect inline token diffs, and filter by error tag, reference code-switch bucket (`0`, `1–2`, `3+`), or MER delta.
- **Attribution Taxonomy**: Tags **code-switch boundary edits**, **embedded English errors** (including Latin → Han/Kana phonetic transliteration heuristics), **CJK edits**, and **hallucination / repetition loops / dropped outputs**. Boundary and script tags can co-occur symmetrically while each edit contributes once to MER.
- **Normalization**: `score`, `compare`, `analyze` and `dashboard` accept `--no-t2s`, `--keep-case`, `--keep-punct` and `--format-neutral`. Scoring stops with an error if the OpenCC package needed for Traditional-to-Simplified conversion is missing.

### 5. Export and Local Benchmark
Run an offline synthetic smoke test with zero model downloads:
```bash
polyglot-asr benchmark-edge --mock -o outputs/edge-smoke
```

Validate export dependencies/artifacts and benchmark real quantized local models:
```bash
# Pre-flight dependency check & structural artifact verification
python scripts/run_export.py --dry-run --ct2-dir exports/ct2-int8
python scripts/run_export.py --verify-only --ct2-dir exports/ct2-int8 --mlx-dir exports/mlx-fp16 --mlx-precision float16

# Multi-backend hardware benchmark + optional JSONL export for `dashboard`
polyglot-asr benchmark-edge \
  --config faster-whisper:int8:exports/ct2-int8 \
  --config mlx-whisper:float16:exports/mlx-fp16 \
  --device cpu --hardware "Apple Silicon Mac" \
  --audio data/01.wav data/02.wav --ref data/refs.txt \
  --dataset-label ASCEND --repeats 3 --write-predictions -o outputs/edge
```

- **Export Safety Guards**: Rejects nested/overlapping paths across adapter, merged, CT2, and MLX directories; refuses non-empty output directories unless `--force`/`--overwrite` is passed; explicitly saves Whisper `feature_extractor` + `tokenizer` for Transformers 5.x compatibility; protects PiSSA checkpoints from residual drift by saving initial factors (`pissa_initial`) and converting to standard LoRA.
- **Measurement Rigor**: Each `--config` runs in an isolated worker process measuring cold load, deterministic `temperature=0` scoring pass (separated from repeated warm latency timing), `output_consistent` stability, RTF, disk MB, and Peak RSS MB. For MLX conversion (`float16` / `4-bit`), pass `--mlx-converter` pointing to [`mlx-examples/whisper/convert.py`](https://raw.githubusercontent.com/ml-explore/mlx-examples/main/whisper/convert.py).

### 6. Live Microphone and A/B Demo
```bash
# Instant offline preview (no model weights needed)
polyglot-asr live --mock --model-b B

# Real local side-by-side A/B comparison
polyglot-asr live --backend faster-whisper --model exports/base-ct2 --model-b exports/ct2-int8 --device cpu
polyglot-asr live --backend mlx-whisper --model exports/mlx-fp16 --model-b exports/mlx-4bit --precision-b 4-bit
```

- Record directly from the browser microphone or upload `.wav` / `.mp3` / `.m4a` / `.flac` clips (or POST raw bytes to `/api/transcribe`).
- Uses `ThreadingHTTPServer` with a 32 MiB / 10-minute / 30s upload guard, band-limited windowed-sinc anti-aliasing resampling, quiet-window audio chunking, and serialized backend execution—showing per-model latency, RTF, and highlighted CJK/Latin code-switch tokens side by side.

---

## Repository Layout

```text
polyglot-asr-lora/
├── .github/workflows/ci.yml     # Lint, unit tests, and the public score check
├── configs/                     # Datasets and one YAML file per experiment (exp0 to exp5c)
├── docs/
│   ├── results.md               # Full tables, provenance of every experiment, sensitivity checks
│   ├── experiment_plan.md       # Colab stages and compute budget
│   ├── audit_summary.json       # Scores and intervals of the 8 archived models
│   ├── public_utterance_counts.json.gz   # Per-utterance error counts behind them
│   ├── diagnostics.json         # Secondary checks: reference spacing, token counts, replay duration, M1
│   └── provenance/              # Training record of exp5c
├── notebooks/                   # Colab runners (01 baseline, 02 training, 03 export)
├── scripts/
│   ├── run_eval.py, run_train_whisper.py, run_train_qwen3.py, run_export.py, run_benchmark_edge.py
│   ├── verify_archived_results.py        # Audit of the archived predictions; --verify-public
│   ├── run_diagnostics.py       # Writes docs/diagnostics.json
│   └── generate_figures.py      # Draws the two figures above
├── src/polyglot_asr/
│   ├── metrics/                 # Normalizers, MER/CER/WER, paired bootstrap, repetition detector
│   ├── data/                    # Hugging Face loaders, replay mixer, batch collator
│   ├── train/                   # Whisper PEFT (LoRA/DoRA/PiSSA) & Qwen3-ASR LoRA trainers
│   ├── eval/                    # Evaluation runner, Markdown report, error analysis, dashboard
│   ├── export/                  # Safe PEFT merge/CT2/MLX converter, edge runtime & isolated benchmarker
│   ├── demo/                    # Loopback microphone/upload A/B live transcription server
│   └── cli.py                   # `polyglot-asr` CLI entry point
└── tests/                       # Unit tests, plus checks that the published numbers and figures agree
```

---

## References

**Published scores, for orientation.** Test sets, filtering and text normalization differ from this repository, so the numbers are not directly comparable.
- Shi et al., *Qwen3-ASR Technical Report*, [arXiv:2601.21337](https://arxiv.org/abs/2601.21337). Table 3, FLEURS Chinese: 2.88% for Qwen3-ASR-0.6B and 4.09% for Whisper-large-v3.
- Peng et al., *Prompting the Hidden Talent of Web-Scale Speech Models for Zero-Shot Task Generalization*, [arXiv:2305.11095](https://arxiv.org/abs/2305.11095). Table 4, ASCEND test MER of Whisper Large: 22.8% with default prompting and 20.9% with the Mandarin and English language tokens combined.

**Models and data**
- Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper), [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
- Lovenia et al., *ASCEND: A Spontaneous Chinese-English Dataset for Code-switching in Multi-turn Conversation*, [arXiv:2112.06223](https://arxiv.org/abs/2112.06223)
- Conneau et al., *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*, [arXiv:2205.12446](https://arxiv.org/abs/2205.12446)

**Fine-tuning methods**
- Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation*, [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)
- Meng et al., *PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models*, [arXiv:2404.02948](https://arxiv.org/abs/2404.02948)
- Song et al., *LoRA-Whisper: Parameter-Efficient and Extensible Multilingual ASR*, [arXiv:2406.06619](https://arxiv.org/abs/2406.06619)
- Li et al., *Efficient Multilingual ASR Finetuning via LoRA Language Experts*, [arXiv:2506.21555](https://arxiv.org/abs/2506.21555)

## License
MIT License — see [`LICENSE`](LICENSE).
