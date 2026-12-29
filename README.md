<div align="center">

# Polyglot ASR LoRA

**Code-Switching Multilingual Speech Recognition (`ZH` · `JP` · `EN`) Optimization & Edge Deployment**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-101%20passed-brightgreen)](#quick-start)
[![Ruff](https://img.shields.io/badge/lint-ruff%20clean-261230)](#quick-start)
[![Edge Backends](https://img.shields.io/badge/edge-Apple%20MLX%20%7C%20CTranslate2-000000)](#5-export--local-edge-benchmark)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

<p>
  <a href="#verified-results-at-a-glance">Verified Results</a> ·
  <a href="#pipeline-overview">Pipeline</a> ·
  <a href="#experimental-design">Experimental Design</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#4-code-switching-error-analysis--dashboard">Error Dashboard</a> ·
  <a href="#5-export--local-edge-benchmark">Edge Benchmark</a> ·
  <a href="#6-live-microphone--ab-demo">Live Demo</a>
</p>

</div>

A reproducible research & engineering repository for optimizing **Chinese–English / Japanese–English code-switching ASR** without sacrificing monolingual accuracy—combining parameter-efficient fine-tuning (`LoRA`, `DoRA`, `PiSSA`), balanced monolingual anti-forgetting replay, cross-architecture comparison (`Whisper-large-v3-turbo` vs. `Qwen3-ASR-0.6B`), deep code-switching error diagnostics, and native local deployment (`Apple Silicon MLX` & `faster-whisper / CTranslate2`).

---

## Verified Results at a Glance

<p align="center">
  <img src="docs/assets/ablation_overview.png" alt="Cross-Architecture Ablation and FLEURS Root-Cause Forensics" width="100%" />
</p>

Evaluated on `CAiRE/ASCEND` test ($n = 1{,}315$) and `google/fleurs` ZH / JA / EN ($n = 350$ each) under unified NFKC + OpenCC `t2s` normalization ([`docs/results.md`](docs/results.md)):

| Model / Experiment | Method / Scope | Replay | ASCEND MER ↓ | ASCEND CJK / EN ↓ | FLEURS-ZH CER ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER ↓ | Bootstrap vs. Base |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `whisper-large-v3-turbo` | Zero-shot (809M) | — | 20.07% | 18.17% / 43.48% | 8.56% | 6.10% | 4.76% | baseline (`RTF 0.0273`) |
| `qwen3-asr-0.6b` | Zero-shot (600M) | — | 11.34% | 9.64% / 26.39% | 7.55% | 9.00% | 4.77% | baseline (`RTF 0.0381`) |
| `exp1_whisper_lora_attn` | Whisper LoRA (`q,v`) | 0% | 13.08% | 12.00% / 22.32% | 11.53% | 5.41% | 7.30% | **-34.81% rel** ($p = 0.006$) |
| `exp2_whisper_lora_all` | Whisper LoRA (`all-linear`) | 15% | 10.97% | 9.74% / **21.21%** | 10.17% | 4.64% | 4.74% | **-45.34% rel** ($p < 0.001$) |
| `exp2_whisper_lora_all-ct2-int8` | Merged `exp2` → CT2 `int8` (782 MB) | 15% | 10.84% | — | 10.05% | **4.52%** | 4.65% | **-0.13% vs. HF** (lossless INT8) |
| `exp3_whisper_dora_replay` | Whisper DoRA (`all-linear`) | 15% | 11.02% | 9.77% / 21.44% | 9.93% | 4.68% | 5.00% | **-45.08% rel** ($p < 0.001$); vs. `exp2` $p = 0.806$ (n.s.) |
| `exp5_qwen3_asr_lora` | Qwen3-ASR LoRA (`r=32`, `lr=1e-4`, `transcription`) | 20% | 10.01% | 8.12% / 22.32% | 16.72% | 11.62% | 5.09% | **-11.69% rel** ($p < 0.001$) |
| `exp5b_qwen3_asr_lora_reg` | Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `transcription`) | 25% | 9.83% | 7.85% / 22.92% | 21.12% | 13.16% | 5.08% | **-13.31% rel** ($p < 0.001$); vs. `exp5` $p = 0.42$ (n.s.) |
| **`exp5c_qwen3_asr_lora_raw`** | **Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `raw_transcription`)** | **25%** | **9.75%** | **7.71%** / 23.24% | **6.28%** | 8.05% | **4.47%** | **-14.01% rel** ($p < 0.001$); vs. `exp5b` $p = 0.608$ (n.s.) |

### Key Verified Findings
1. **Embedded English rescued on Whisper (-51.2% relative)**: All-linear LoRA + 15% replay (`exp2`) slashed Whisper's embedded English bottleneck from **43.48% → 21.21%** and overall `ASCEND MER` from **20.07% → 10.97%** (**-45.34% rel**, $p < 0.001$), surpassing zero-shot `Qwen3-ASR-0.6B` (`11.34%`) while improving Japanese (`4.64%`) and holding English (`4.74%`). Exporting to **CTranslate2 `int8` (`782 MB`, >50% smaller than 1.6 GB HF FP16)** proved completely lossless, reaching **10.84% ASCEND MER** and `10.05% / 4.52% / 4.65%` on FLEURS ZH/JA/EN.
2. **DoRA adds training cost without significant accuracy gain (`exp3` vs. `exp2`)**: Under identical all-linear scope and 15% replay, DoRA (`11.02%`) showed no statistically significant difference from standard LoRA (`10.97%`, +0.05%, paired bootstrap $p = 0.806$). Moreover, PEFT's `use_dora=True` recomputes column norms (`||W + BA||_2`) every micro-batch (16× overhead with `gradient_checkpointing=True` + `grad_acc=8`, >29 s/step on L4; disabling checkpointing on A100 `batch=8×4` restores `4.79 s/step`). Standard all-linear LoRA (`exp2`) is therefore the clear Whisper champion.
3. **Closed-loop root-cause fix on Qwen3-ASR (`exp5` → `exp5b` → `exp5c`)**: When `exp5b` (`lr=2e-5`, `r=16`, `25%` replay) broke 10% on code-switching (`9.83%`) yet regressed *further* on `FLEURS-ZH` (`16.72% → 21.12%`), prediction forensics pinpointed a concrete data-schema pitfall: `google/fleurs` (`cmn_hans_cn`) puts space-delimited single characters in `transcription` (**98.3%** of utterances), causing Qwen3-ASR's BPE LLM `thinker` to emit space-separated Chinese on **98.6%** of `fleurs_zh_test` outputs—shattering Chinese BPE tokens (`S = 1,738`) and triggering mid-UTF-8 truncation (`` on 8 clips). Switching *only* to `raw_transcription` (`exp5c`) produced a clean turnaround across all four suites: **9.75% ASCEND MER** (-14.01% rel vs. base, $p < 0.001$; vs. `exp5b` $p = 0.608$ n.s.), **6.28% FLEURS-ZH** (-14.84 pp), **8.05% FLEURS-JA** (-5.11 pp), and **4.47% FLEURS-EN**—beating the zero-shot baseline on every single benchmark.

### Apple M1 Local Edge Benchmark (Post-Merge `exp2_whisper_lora_all`)

<p align="center">
  <img src="docs/assets/edge_m1_benchmark.png" alt="Apple M1 Local Edge Deployment Benchmark" width="100%" />
</p>

Measured locally on **Apple M1** (`polyglot-asr benchmark-edge`, isolated per-engine processes, `n=30` real `CAiRE/ASCEND` test utterances, `83.4s` audio):

| Export Format | Hardware | Precision | Disk Size (MB) | Cold Load (s) | Peak RSS (MB) | ASCEND-30 MER ↓ | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `faster-whisper` (CT2) | Apple M1 CPU (`beam=5`) | `int8` | 819.1 | **0.49** | 1,454.6 | **10.89%** | 2.636 |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `float16` | 1,614.0 | 1.98 | 1,238.9 | 13.20% | **1.001** |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `4-bit` | **463.5** | 1.18 | **704.6** | 13.53% | 1.067 |

* `mlx-whisper` Metal runs **2.63× faster** than CT2 CPU on Apple M1; `mlx-whisper 4-bit` cuts disk by **71.3%** (`463.5 MB`) and Peak RSS by **43.1%** (`704.6 MB`) with **no significant MER loss** vs. MLX FP16 ($p = 0.796$). Full breakdown in [`docs/results.md`](docs/results.md).

---

## Why This Exists

Off-the-shelf ASR models perform well on clean monolingual speech, yet still fail in everyday multilingual workflows:
1. **Intra-sentential code-switching** (e.g., `"我刚才做了个 refactor，然后跑了 unit test"` or `"今日は remote work でとても convenient です"`), where forcing one language token causes phonetic transliteration or dropped words.
2. **Catastrophic forgetting**: naive fine-tuning on small code-switching corpora degrades clean monolingual ZH / JA / EN accuracy.
3. **Decoding hallucinations**: repetition loops at silence boundaries or language switches.
4. **Deployment gap**: most fine-tuning repos stop at a PyTorch adapter instead of merging, quantizing, diagnosing errors, and benchmarking real local RTF.

---

## Pipeline Overview

```mermaid
flowchart LR
    DATA["Datasets<br/>ASCEND · SwitchLingua<br/>+ 15% FLEURS Replay"] --> TRAIN["PEFT Training<br/>Whisper (LoRA / DoRA / PiSSA)<br/>Qwen3-ASR (Thinker LoRA)"]
    TRAIN --> EVAL["Unified Eval<br/>MER · CJK-CER · EN-WER<br/>Hallucination · Bootstrap CI"]
    EVAL --> DIAG["Diagnostics<br/>polyglot-asr analyze / dashboard<br/>Boundary & Transliteration Diffs"]
    TRAIN --> EXP["Safe Edge Export<br/>Merge -> CTranslate2 & MLX<br/>Path & PiSSA Safeguards"]
    EXP --> BENCH["Local Edge Suite<br/>benchmark-edge (RTF / Peak RSS)<br/>& live A/B Microphone Demo"]
```

---

## Experimental Design

### Models
- **Primary Backbone**: [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) (809M, 32-layer encoder + 4-layer decoder) — evaluated across `LoRA (attn-only)`, `LoRA (all-linear)`, `DoRA`, and `PiSSA`.
- **Cross-Architecture Comparison**: [`Qwen/Qwen3-ASR-0.6B`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) (`arXiv:2601.21337`, Apache 2.0) — multimodal audio-LLM trained and evaluated on the identical data mix and MER pipeline.

### Datasets & Anti-Forgetting Suite
| Role | Dataset | Coverage |
| :--- | :--- | :--- |
| **Core ZH–EN Code-Switching** | [`CAiRE/ASCEND`](https://huggingface.co/datasets/CAiRE/ASCEND) | ~10.6h spontaneous Chinese–English dialogue |
| **JA–EN / ZH–EN Code-Switching** | [`Shelton1013/SwitchLingua_audio`](https://huggingface.co/datasets/Shelton1013/SwitchLingua_audio) | Multi-language code-switching audio (`jpn` / `zho`, optional gated) |
| **Monolingual Regression Suite** | [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) | `cmn_hans_cn` (ZH), `ja_jp` (JA), `en_us` (EN) |
| **Replay Regularization (15%–20%)** | `google/fleurs` train slices | Balanced ZH / JA / EN replay mixed into CS batches |

### Unified Evaluation Metrics
- **MER (Mixed Error Rate)** + **Per-Script Breakdown (`CJK CER` / `Latin WER`)**: character-level for CJK (`Han` / `Hiragana` / `Katakana`) and word-level for Latin/English under a single Levenshtein alignment (`src/polyglot_asr/metrics/mer.py`), with NFKC + optional OpenCC `t2s` normalization.
- **Statistical Significance**: Paired Bootstrap resampling (`polyglot-asr compare`, 1,000 resamples, 95% CI & two-sided $p$-value, excluding zero-token draws) over saved `predictions/*.jsonl`.
- **Reliability & Efficiency**: Overlap-aware repetition-loop & length-blowup detector (`src/polyglot_asr/metrics/hallucination.py`), Real-Time Factor (`RTF`), and process Peak RSS.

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
```

Add edge inference backends as needed:
```bash
pip install -e ".[export]"   # faster-whisper / CTranslate2 (cross-platform)
pip install -e ".[mlx]"      # mlx-whisper (Apple Silicon Macs)
```

### 2. Google Colab Training & Export Workflow
Open the thin notebooks in `notebooks/` on Colab (each mounts Google Drive for checkpoint persistence and invokes `scripts/`):

| Notebook | Colab | Stage & Budget | Purpose |
| :--- | :---: | :--- | :--- |
| [`01_eval_baseline.ipynb`](notebooks/01_eval_baseline.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/charon13434098-stack/polyglot-asr-lora/blob/main/notebooks/01_eval_baseline.ipynb) | Stage 0–1 (L4, ~3 CU) | Verify datasets & record zero-shot baselines (`exp0`) |
| [`02_train_ablation.ipynb`](notebooks/02_train_ablation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/charon13434098-stack/polyglot-asr-lora/blob/main/notebooks/02_train_ablation.ipynb) | Stage 2–4 (L4 / A100) | Run `exp1` → `exp5` ablations with auto-resume |
| [`03_export_and_report.ipynb`](notebooks/03_export_and_report.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/charon13434098-stack/polyglot-asr-lora/blob/main/notebooks/03_export_and_report.ipynb) | Stage 5 (L4, ~2 CU) | Merge adapter, export CT2 / MLX & run local Mac benchmark |

See [`docs/experiment_plan.md`](docs/experiment_plan.md) for the full Compute Unit budget and checklist.

### 3. Core Local CLI Commands
```bash
# Offline transcription (auto-selects MLX on Apple Silicon, else faster-whisper)
polyglot-asr transcribe sample.wav --model exports/whisper-turbo-cs-mlx --timestamps

# Compute MER + CJK-CER / EN-WER + hallucination breakdown
polyglot-asr score --ref refs.txt --hyp hyps.txt

# Paired Bootstrap significance test (ID/index-aligned with reference validation)
polyglot-asr compare --pred-a outputs/base.jsonl --pred-b outputs/lora.jsonl

# Aggregate multiple eval_summary.json files into Markdown
polyglot-asr merge-reports outputs/*/eval_summary.json -o docs/results.md
```

### 4. Code-Switching Error Analysis & Dashboard
Diagnose single runs or compare baseline vs. fine-tuned JSONL predictions (`reference`, `hypothesis`, optional `id`/`index`/`duration`):

```bash
A=outputs/exp0_baseline/predictions/whisper-large-v3-turbo-zero-shot__ascend_test.jsonl
B=outputs/exp2_whisper_lora_all/eval/predictions/exp2_whisper_lora_all__ascend_test.jsonl

# Markdown + JSON error attribution
polyglot-asr analyze --predictions "$A" -o outputs/baseline-analysis

# Paired A vs. B attribution + standalone interactive HTML dashboard
polyglot-asr dashboard --pred-a "$A" --pred-b "$B" --top-k 10 --bootstrap 1000 --seed 42 -o outputs/analysis
```

- **Standalone `dashboard.html`**: Open directly in any browser (no server or CDN required) to search transcripts, inspect inline token diffs, and filter by error tag, reference code-switch bucket (`0`, `1–2`, `3+`), or MER delta.
- **Attribution Taxonomy**: Tags **code-switch boundary edits**, **embedded English errors** (including Latin → Han/Kana phonetic transliteration heuristics), **CJK edits**, and **hallucination / repetition loops / dropped outputs**. Boundary and script tags can co-occur symmetrically while each edit contributes once to MER.
- **Normalization Parity**: Supports `--no-t2s`, `--keep-case`, and `--keep-punct` across `score`, `compare`, `analyze`, and `dashboard` to match runner settings (`opencc-python-reimplemented` enables `t2s`).

### 5. Export & Local Edge Benchmark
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

### 6. Live Microphone & A/B Demo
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
├── configs/                     # Reproducible YAML specs for datasets & Exp 0–5
├── docs/
│   ├── experiment_plan.md       # Colab execution playbook & CU budget
│   └── results.md               # Verified Stage 1–5 ablation & Apple M1 edge benchmark tables
├── notebooks/                   # Colab runners (01 baseline, 02 train, 03 export)
├── scripts/                     # CLI wrappers (run_eval, run_train_*, run_export, run_benchmark_edge)
├── src/polyglot_asr/
│   ├── metrics/                 # NFKC/OpenCC normalizer, MER/CER/WER, overlap-aware hallucination detector
│   ├── data/                    # Zero-decode HF loaders, 15% replay mixer, Seq2Seq collator
│   ├── train/                   # Whisper PEFT (LoRA/DoRA/PiSSA) & Qwen3-ASR LoRA trainers
│   ├── eval/                    # Eval runner, Markdown report, error_analysis & interactive dashboard
│   ├── export/                  # Safe PEFT merge/CT2/MLX converter, edge runtime & isolated benchmarker
│   ├── demo/                    # Loopback microphone/upload A/B live transcription server
│   └── cli.py                   # `polyglot-asr` CLI entry point
└── tests/                       # 101 unit, spectral, concurrency & safety tests (pytest + ruff)
```

---

## References
- **LoRA-Whisper**: Song et al., *LoRA-Whisper: Parameter-Efficient and Extensible Multilingual ASR* (`arXiv:2406.06619`)
- **LoRA Language Experts**: *Efficient Multilingual ASR Finetuning via LoRA Language Experts* (`arXiv:2506.21555`)
- **Qwen3-ASR**: Qwen Team, *Qwen3-ASR Technical Report* (`arXiv:2601.21337`)
- **DoRA**: Liu et al., *Weight-Decomposed Low-Rank Adaptation* (`arXiv:2402.09353`)
- **PiSSA**: Meng et al., *Principal Singular Values and Singular Vectors Adaptation* (`arXiv:2404.02948`)
- **ASCEND**: Lovenia et al., *A Spontaneous Chinese–English Dataset for Code-Switching in Multi-Turn Conversation* (`arXiv:2112.06223`)

## License
MIT License — see [`LICENSE`](LICENSE).
