<div align="center">

# Polyglot ASR LoRA

**Code-Switching Multilingual Speech Recognition (`ZH` · `JP` · `EN`) Optimization & Edge Deployment**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-114%20passed-brightgreen)](#quick-start)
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

Evaluated across **all 32 archived prediction JSONLs** (`scripts/verify_archived_results.py` → [`docs/audit_summary.json`](docs/audit_summary.json), `B = 5,000` **metric-matched** paired bootstrap: `MER` on ASCEND, `CER` on FLEURS ZH/JA, `WER` on FLEURS EN) on identical `CAiRE/ASCEND` clips (`1,315` raw → **`1,197` filtered**, `2` speakers / `4` sessions, incl. **`373` true mixed-script utterances**) and `google/fleurs` ZH / JA / EN (`n = 350` each). Any clone can verify all headline scores and CIs offline via `python scripts/verify_archived_results.py --verify-public`:

| Model / Experiment | Method / Scope | Target Replay | ASCEND All (`1,197`) ↓ | True CS (`373`) MER ↓ | CS-373 Emb. EN ↓ | FLEURS-ZH CER (`raw`/`old`) ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER (`raw`/`old`) ↓ | Paired Bootstrap (`B=5,000`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `whisper-large-v3-turbo` | Zero-shot (809M) | — | 20.07% | 19.63% | 43.70% | 8.45% / 8.56% | 6.09% | 4.88% / 4.76% | baseline (`RTF 0.0273`) |
| `qwen3-asr-0.6b` | Zero-shot (600M) | — | 11.34% | 12.47% | 32.17% | 7.42% / 7.55% | 8.99% | 4.90% / 4.77% | baseline (`RTF 0.0381`) |
| `exp1_whisper_lora_attn` | Whisper LoRA (`q,v`) | 0% | 13.08% | 10.54% | 24.97% | 11.65% / 11.53% | 5.40% | 7.38% / 7.30% | -34.81% rel (`p=0.0064`) |
| `exp2_whisper_lora_all` | Whisper LoRA (`all-linear`) | 15% | 10.97% | 10.05% | **22.75%** | 10.34% / 10.17% | 4.63% | 4.87% / 4.74% | -45.34% rel (`0/5,000`); CS-373 vs Qwen base `0/5,000` |
| `exp2_whisper_lora_all-ct2-int8` | Merged `exp2` → CT2 `int8` (`819.1 MB`, `beam=5`) | 15% | 10.84% | — | — | — / 10.05% | **4.52%** | — / 4.65% | -0.13 pp vs. HF *(diff. decoder)* |
| `exp3_whisper_dora_replay` | Whisper DoRA (`all-linear`, `lr=8e-5`) | 15% | 11.02% | 10.42% | 23.49% | 10.09% / 9.93% | 4.68% | 5.13% / 5.00% | -45.08% rel; vs. `exp2` `p=0.7832` (n.s.) |
| `exp5_qwen3_asr_lora` | Qwen3-ASR LoRA (`r=32`, `lr=1e-4`, `transcription`) | 20% | 10.01% | **9.73%** | 25.40% | 16.86% / 16.72% | 11.63% | 5.22% / 5.09% | -11.69% rel (`0/5,000`) |
| `exp5b_qwen3_asr_lora_reg` | Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `transcription`) | 25% | 9.83% | 9.82% | 26.56% | 21.24% / 21.12% | 13.15% | 5.18% / 5.08% | -13.31% rel; vs. `exp5` `p=0.4400` (n.s.) |
| **`exp5c_qwen3_asr_lora_raw`** | **Qwen3-ASR LoRA (`r=16`, `lr=2e-5`, `raw_transcription`)** | **25%** | **9.75%** | 9.85% | 26.46% | **6.28% / 6.40%** | 8.04% | **4.47% / 4.37%** | -14.01% rel (`0/5,000`); vs. `exp5b` `p=0.5944` (n.s.) |

### Key Verified Findings & Boundaries
1. **True embedded English nearly halved on Whisper (`43.70% → 22.75%`, -47.94% rel)**: On the **373 true mixed-script utterances**, `exp2` reduced Whisper's CS-373 MER from `19.63% → 10.05%` (`0/5,000`, `MC95 < 0.0012`) and outperformed zero-shot `Qwen3-ASR-0.6B` (`12.47%`, `-2.42 pp`, `0/5,000`) even though overall ASCEND (`10.97%` vs. `11.34%`, `p=0.3080`) was not significant. Comparing `exp1 → exp2`, a single 224-`"公"` repetition loop (`idx=949`, `1,707.69%` MER) accounted for `1.94 pp` (`91.70%` of net error diff), whereas `exp2` outperformed `exp1` (`0/5,000`) across **all three FLEURS monolingual suites**.
2. **Fixed-reference 2×2 cross-rescoring confirms `exp5c` recovery**: Normalized `transcription` vs. `raw_transcription` differ by only `0.18%` CER on ZH, `0.00%` on JA, and `0.13%` WER on EN. Under **both** fixed references, `exp5b → exp5c` reduced `FLEURS-ZH` CER by **`-14.72 pp` (`old`: `21.12% → 6.40%`) / `-14.97 pp` (`raw`: `21.24% → 6.28%`)** (`0/5,000`), `FLEURS-JA` CER by **`-5.11 pp`** (`0/5,000`; excl. `idx=115` outlier still `-3.09 pp`), and `FLEURS-EN` WER by **`-0.71 pp`** (`p=0.0120`), dropping spaced Chinese outputs from `98.6% → 0.0%` and `U+FFFD` from `8 → 0`. Both Whisper (`exp2`: `100.0%`) and Qwen3-ASR (`exp5b`: `98.6%`) absorbed spacing from old `fleurs_zh` replay, consistent with `3.03×` (Qwen) vs. `1.69×` (Whisper) token inflation on `FLEURS-ZH` train text.
3. **DoRA negative result & speaker boundary**: DoRA (`exp3`, `lr=8e-5`) vs. LoRA (`exp2`, `lr=1e-4`) showed no statistically significant MER difference (`+0.05 pp`, `p=0.7832`) at far higher training cost. Between `exp2` and `exp5c`, `exp5c` won overall (`9.75%` vs. `10.97%`, `0/5,000`, `89.93%` from `CJK-only`), while `CS-373` showed no significant difference (`9.85%` vs. `10.05%`, `p=0.6632`) and reversed across the 2 test speakers (`-0.62 pp` vs. `+0.56 pp`). Full auto-generated tables, outlier sensitivity, and caveats in [`docs/results.md`](docs/results.md).

### Apple M1 Local Edge Benchmark (Post-Merge `exp2_whisper_lora_all`)

<p align="center">
  <img src="docs/assets/edge_m1_benchmark.png" alt="Apple M1 Local Edge Deployment Benchmark" width="100%" />
</p>

Measured locally on **Apple M1** (`polyglot-asr benchmark-edge`, isolated per-engine processes, `n=30` real `CAiRE/ASCEND` test utterances, `83.4s` audio, ~`2.78s`/clip):

| Export Format | Hardware & Decoding | Precision | Disk Size (MB) | Cold Load (s) | Peak RSS (MB) | ASCEND-30 MER ↓ | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `faster-whisper` (CT2) | Apple M1 CPU (`beam=5`) | `int8` | 819.1 | **0.49** | 1,454.6 | **10.89%** | 2.636 |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `float16` | 1,614.0 | 1.98 | 1,238.9 | 13.20% | **1.001** |
| `mlx-whisper` | Apple M1 Metal (`greedy`) | `4-bit` | **463.5** | 1.18 | **704.6** | 13.53% | 1.067 |

* `mlx-whisper` Metal ran **2.63× faster** than CT2 CPU on Apple M1; `mlx-whisper 4-bit` cut disk by **71.3%** (`463.5 MB`) and Peak RSS by **43.1%** (`704.6 MB`) with **no statistically significant MER difference** detected vs. MLX FP16 (+0.33 pp, $p = 0.796$). Note: 6 of the 7 extra edit errors between MLX FP16 and CT2 came from a single `0.91s` repetition outlier (`"哦" → "哦哦哦哦哦哦哦"`); full sensitivity breakdown in [`docs/results.md`](docs/results.md).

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
- **Primary Backbone**: [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) (809M, 32-layer encoder + 4-layer decoder) — evaluated across `LoRA (attn-only)`, `LoRA (all-linear)`, and `DoRA` (`PiSSA` training & safe conversion are supported in code/configs; not formally trained in the current results table).
- **Cross-Architecture Comparison**: [`Qwen/Qwen3-ASR-0.6B`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) (`arXiv:2601.21337`, Apache 2.0) — multimodal audio-LLM fine-tuned via `.thinker` LoRA (`q/k/v/o/gate/up/down`, which also adapts 54 `q/k/v` modules in the 18-layer audio tower) and scored on the unified MER/CER/WER pipeline.

### Datasets & Anti-Forgetting Suite
| Role | Dataset | Coverage |
| :--- | :--- | :--- |
| **Core ZH–EN Code-Switching** | [`CAiRE/ASCEND`](https://huggingface.co/datasets/CAiRE/ASCEND) | ~10.6h spontaneous Chinese–English dialogue (`1,197` filtered test clips from 2 speakers) |
| **JA–EN / ZH–EN Code-Switching** | [`Shelton1013/SwitchLingua_audio`](https://huggingface.co/datasets/Shelton1013/SwitchLingua_audio) | Optional gated corpus (skipped in current runs; deterministic 3-way partition supported) |
| **Monolingual Regression Suite** | [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) | `cmn_hans_cn` (ZH), `ja_jp` (JA), `en_us` (EN), `n = 350` each |
| **Replay Regularization (15%–25%)** | `google/fleurs` train slices | Balanced ZH / JA / EN target replay mixed into ASCEND training batches |

### Unified Evaluation Metrics
- **MER (Mixed Error Rate)** + **Script Breakdown & Strata**: MER computes corpus-level Levenshtein alignment with character-level CJK (`Han` / `Hiragana` / `Katakana` / `々`) and word-level Latin/numeric tokens; `compute_script_breakdown` reports per-script CJK CER and Latin/numeric WER, and `compute_script_strata` isolates true code-switched utterances from single-script utterances (`src/polyglot_asr/metrics/mer.py`), under NFKC + OpenCC `t2s` normalization.
- **Statistical Significance**: Metric-matched Paired Bootstrap resampling (`paired_bootstrap_metric_test`: `MER` for ASCEND, `CER` for FLEURS ZH/JA, `WER` for FLEURS EN; `B = 5,000` in `scripts/verify_archived_results.py`, reporting exact zero-crossing counts, MC 95% upper bound, and 95% CI).
- **Reliability & Efficiency**: Rule-based suspected hallucination trigger detector (overlap-aware repetition loops & length-blowup heuristic in `src/polyglot_asr/metrics/hallucination.py`), Real-Time Factor (`RTF`), and isolated-process Peak RSS.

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
polyglot-asr merge-reports outputs/*/eval_summary.json -o outputs/merged_results.md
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
└── tests/                       # 114 unit, integrity, spectral, concurrency & safety tests (pytest + ruff)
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
