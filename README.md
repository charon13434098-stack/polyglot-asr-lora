# Polyglot ASR LoRA

**Code-Switching Multilingual Speech Recognition (`ZH` · `JP` · `EN`) Optimization & Edge Deployment**

A reproducible research & engineering repository for optimizing multilingual code-switching ASR (`Chinese-English`, `Japanese-English`) without sacrificing monolingual accuracy—combining parameter-efficient fine-tuning (`LoRA`, `DoRA`, `PiSSA`), monolingual anti-forgetting replay, cross-architecture evaluation (`Whisper-large-v3-turbo` vs. `Qwen3-ASR-0.6B`), and native local deployment (`Apple Silicon MLX` & `faster-whisper / CTranslate2`).

---

## Why This Exists

Off-the-shelf ASR models perform well on clean monolingual speech, yet still struggle in real multilingual workflows:
1. **Intra-sentential code-switching** (e.g., `"我刚才做了个 refactor，然后跑了 unit test"` or `"今日は remote work でとても convenient です"`), where forcing a single language token causes phonetic transliteration errors or skipped words.
2. **Catastrophic forgetting**: naive fine-tuning on small code-switching corpora lowers CS error rates while degrading clean monolingual ZH/JA/EN performance.
3. **Decoding hallucinations**: repetition loops at silence boundaries or language switches.
4. **Deployment gap**: most fine-tuning tutorials stop at a PyTorch checkpoint instead of merging, quantizing, and benchmarking real local RTF.

---

## Experimental Design

### Models
* **Primary Backbone**: [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) (809M, 32-layer encoder + 4-layer decoder) — evaluated across `LoRA (attn-only)`, `LoRA (all-linear)`, `DoRA`, and `PiSSA`.
* **Cross-Architecture Comparison**: [`Qwen/Qwen3-ASR-0.6B`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) (`arXiv:2601.21337`, Apache 2.0) — multimodal audio-LLM architecture trained and evaluated on the identical data mix and MER pipeline.

### Datasets & Anti-Forgetting Suite
| Role | Dataset | Coverage |
| :--- | :--- | :--- |
| **Core ZH-EN Code-Switching** | [`CAiRE/ASCEND`](https://huggingface.co/datasets/CAiRE/ASCEND) | ~10.6h spontaneous Chinese-English dialogue |
| **JA-EN / ZH-EN Code-Switching** | [`Shelton1013/SwitchLingua_audio`](https://huggingface.co/datasets/Shelton1013/SwitchLingua_audio) | NeurIPS multi-language code-switching audio (`jpn` / `zho`, optional gated) |
| **Monolingual Anti-Forgetting Regression** | [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) | `cmn_hans_cn` (ZH), `ja_jp` (JA), `en_us` (EN) |
| **Replay Regularization (15%)** | `google/fleurs` train slices | Balanced ZH / JA / EN replay mixed into CS batches |

### Unified Evaluation Metrics
* **MER (Mixed Error Rate)** + **Per-Script Breakdown (`CJK CER` / `Latin WER`)**: character-level for CJK (`Han` / `Hiragana` / `Katakana`) and word-level for Latin/English under a single Levenshtein alignment (`src/polyglot_asr/metrics/mer.py`), paired with NFKC + optional OpenCC `t2s` normalization.
* **Statistical Significance**: Paired Bootstrap resampling (`polyglot-asr compare`, 1000 resamples, 95% CI & two-sided $p$-value) over saved `predictions/*.jsonl`.
* **Monolingual Regression**: `FLEURS-ZH CER`, `FLEURS-JA CER`, `FLEURS-EN WER`.
* **Reliability & Speed**: Hallucination / repetition-loop rate (`src/polyglot_asr/metrics/hallucination.py`) and Real-Time Factor (`RTF`).

---

## Quick Start

### 1. Local Installation (Evaluation & Edge CLI)
```bash
git clone https://github.com/charon13434098-stack/polyglot-asr-lora.git
cd polyglot-asr-lora
pip install -e ".[dev]"
pytest
```

For local Apple Silicon inference (`mlx-whisper`) or cross-platform quantized inference (`faster-whisper`):
```bash
pip install -e ".[export]"
# On Apple Silicon Macs:
pip install -e ".[mlx]"
```

### 2. Google Colab Execution (Recommended Workflow)
Open the thin notebooks in `notebooks/` directly on Google Colab (each notebook clones this repo, mounts Google Drive for checkpoint persistence, and calls `scripts/`):

1. [`notebooks/01_eval_baseline.ipynb`](notebooks/01_eval_baseline.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/charon13434098-stack/polyglot-asr-lora/blob/main/notebooks/01_eval_baseline.ipynb) — **Stage 0 & 1** (L4, ~3 CU): verify datasets & record zero-shot baselines (`exp0_baseline.yaml`).
2. [`notebooks/02_train_ablation.ipynb`](notebooks/02_train_ablation.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/charon13434098-stack/polyglot-asr-lora/blob/main/notebooks/02_train_ablation.ipynb) — **Stage 2–4** (L4 smoke test → A100 full runs): run `exp1` → `exp5` ablations with automatic Drive backup.
3. [`notebooks/03_export_and_report.ipynb`](notebooks/03_export_and_report.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/charon13434098-stack/polyglot-asr-lora/blob/main/notebooks/03_export_and_report.ipynb) — **Stage 5** (L4, ~2 CU): merge best PEFT adapter, export to CTranslate2 (`faster-whisper`) / MLX, and regenerate `docs/results.md`.

See [`docs/experiment_plan.md`](docs/experiment_plan.md) for the exact step-by-step Colab Compute Unit budget and checklist.

### 3. Local CLI Usage
```bash
# Transcribe a multilingual audio clip locally (auto-selects MLX on Apple Silicon, else faster-whisper)
polyglot-asr transcribe sample.wav --model exports/whisper-turbo-cs-mlx --timestamps

# Score predictions with CJK+EN Mixed Error Rate (MER) + per-script breakdown
polyglot-asr score --ref refs.txt --hyp hyps.txt

# Paired Bootstrap significance test (p-value & 95% CI) between two model runs
polyglot-asr compare --pred-a outputs/exp0_baseline/predictions/base.jsonl --pred-b outputs/exp2/predictions/lora.jsonl

# Aggregate multiple Colab evaluation summaries into docs/results.md
polyglot-asr merge-reports outputs/*/eval_summary.json -o docs/results.md
```

### 4. Inspect code-switch errors

Use the JSONL files written by the evaluation runner. Each line needs string fields `reference` and `hypothesis`. Optional fields are `id` or `index`, and `duration` in seconds.

```bash
A=outputs/exp0_baseline/predictions/whisper-large-v3-turbo-zero-shot__ascend_test.jsonl
B=outputs/exp2_whisper_lora_all/eval/predictions/exp2_whisper_lora_all__ascend_test.jsonl
polyglot-asr analyze --predictions "$A" -o outputs/baseline-analysis
polyglot-asr dashboard --pred-a "$A" --pred-b "$B" --top-k 10 --bootstrap 1000 --seed 42 -o outputs/analysis
```

Both commands write `error_analysis.md` and `error_analysis.json`. The second also writes `dashboard.html`. Open it directly to search raw text and filter normalized alignments by error tag, reference switch count, or change in MER. No server or external assets are needed. Either command accepts one or two runs. Two runs are matched by unique ID, then by index if IDs are absent, otherwise by row. References must match exactly after pairing.

- The aligner follows MER normalization and tokenization. Install `opencc-python-reimplemented` for Traditional-to-Simplified conversion or pass `--no-t2s` to disable it. Reports record whether OpenCC ran. Use `--keep-case` and `--keep-punct` on `score`, `compare`, `analyze` or `dashboard` to match the runner’s normalization settings. MER still counts CJK characters and Latin words or numbers. Punctuation is retained for CER and WER.
- A boundary edit touches either reference token beside a script change or inserts into the gap. English tags cover Latin words and numbers. A Latin-to-Han/Kana substitution is a possible transliteration, not proof of one. Tags may overlap. Each edit contributes once to MER. Edit rates divide by all reference tokens. Hallucination, repetition, length blowup and dropped-output rates divide by utterances.
- Buckets with 0, 1–2 and 3+ reference switches use corpus MER. Paired reports give the bootstrap interval and two-sided p-value. Draws without reference tokens are excluded from both estimates. JSON records `valid_bootstrap_draws`. Negative B − A means improvement. The Markdown ranks utterance changes with inline edits. JSON `improved` and `regressed` contain zero-based offsets into `utterances`, which holds both alignments.

### 5. Verify exports and benchmark local inference

Run a synthetic smoke test with the base install. It uses a built-in one-second fixture, fixed transcripts and synthetic timings. No model is loaded.

```bash
polyglot-asr benchmark-edge --mock -o outputs/edge-smoke
```

For real measurements use local Whisper exports. The merge step needs the training dependencies. For example, install `pip install -e ".[train,export]"` for CT2. The dry run lists missing dependencies and exits nonzero when any are missing. Verification checks nonempty artifacts and reports logical bytes.

```bash
python scripts/run_export.py --dry-run --ct2-dir exports/ct2-int8
python scripts/run_export.py --verify-only --ct2-dir exports/ct2-int8
polyglot-asr benchmark-edge --config faster-whisper:int8:exports/ct2-int8 \
  --device cpu --hardware "Local CPU" --audio data/01.wav data/02.wav --ref data/refs.txt --repeats 3
```

Use separate directories for the adapter, merged model and each export. Nested paths are rejected. Nonempty outputs require `--force` or `--overwrite`. CT2 deletes the entire selected output directory when forced. With `--verify-only`, add `--mlx-precision float16` or `--mlx-quantize` to check quantization metadata.

PiSSA training saves the initial factors in `pissa_initial` next to the checkpoints. Keep them for resume and conversion. Export the converted LoRA in `best_adapter`. Raw PiSSA checkpoints require the original factors and PEFT’s `path_initial_model_for_weight_conversion`.

Repeat `--config BACKEND:PRECISION:PATH` to compare configurations. Use a separate export directory per stored precision. CT2 accepts `int8`, `int8_float16` and `float16` as runtime compute types where supported by the device. MLX accepts `float16` and `4-bit`. For MLX export, install `.[train,mlx]` and supply `--mlx-dir` and `--mlx-converter` pointing to the local [mlx-examples Whisper converter](https://raw.githubusercontent.com/ml-explore/mlx-examples/main/whisper/convert.py). Add `--mlx-quantize` for 4-bit. The packaged inference library does not include that script.

```bash
python scripts/run_benchmark_edge.py --config mlx-whisper:float16:exports/mlx-fp16 \
  --config mlx-whisper:4-bit:exports/mlx-4bit --hardware "Apple Silicon Mac" \
  --audio data/01.wav data/02.wav --ref data/refs.txt -o outputs/edge
```

Each real configuration runs in a fresh process. Cold load includes backend import and model initialization. An untimed pass scores each clip at temperature zero before latency repeats begin. JSON records the decoding parameters and whether all repeats match those transcripts in `output_consistent`. Warm seconds sum the mean inference time for each clip, excluding file decoding. RTF divides that sum by total audio seconds. Peak RSS measures the whole worker on macOS/Linux and excludes separate device memory. Disk and memory use decimal MB.

The optional UTF-8 reference file has one line per clip in argument order. With `--ref`, add `--write-predictions` to save numbered JSONL files for `analyze` or `dashboard` (for example, `01-faster-whisper-int8.jsonl` and `02-mlx-whisper-float16.jsonl`). See [the export notebook](notebooks/03_export_and_report.ipynb) for the paired Mac workflow. Deltas use the first configuration as baseline and are in percentage points. `benchmark_edge.json` includes transcripts and exact sizes. `benchmark_edge.md` includes the Stage 5 table plus timing and accuracy details. Use `--dataset-label ASCEND` only for the corresponding test split. By default the column reads `MER ↓`. The command leaves the verified results file untouched.

### 6. Record or upload a clip

```bash
polyglot-asr live --mock --model-b B
# After stopping the preview, run either local backend
polyglot-asr live --backend faster-whisper --model exports/base-ct2 --model-b exports/ct2-int8 --device cpu
polyglot-asr live --backend mlx-whisper --model exports/mlx-fp16 --model-b exports/mlx-4bit --precision-b 4-bit
```

Open the loopback address printed by the command. Clients can also POST raw audio bytes to `/api/transcribe` (legacy alias `/transcribe`). Record, then stop to transcribe, or choose a WAV, MP3, M4A or FLAC file. Microphone clips and PCM16 WAV work with the base install. Compressed files require PyAV (`pip install av`, included with the edge backends). The server accepts up to 32 MiB and ten minutes of audio per request, with a 30-second read deadline. Uploads and health checks run concurrently while inference runs one request at a time. Audio stays in memory and is split near quiet windows for long clips. The page shows separate inference latency, RTF and highlighted tokens per model. Omit `--model-b` for a single run. Stop the server with Ctrl+C.

---

## Repository Layout

```text
polyglot-asr-lora/
├── configs/                     # Reproducible YAML specs for datasets & Exp 0–5
├── src/polyglot_asr/
│   ├── metrics/                 # NFKC/OpenCC normalizer, MER/CER/WER, hallucination detector
│   ├── data/                    # HF dataset loaders, 15% replay mixer, Seq2Seq collator
│   ├── train/                   # Whisper PEFT (LoRA/DoRA/PiSSA) & Qwen3-ASR LoRA trainers
│   ├── eval/                    # Unified evaluation runner & Markdown report generator
│   ├── demo/                    # Loopback microphone and upload demo
│   ├── export/                  # PEFT merge -> CTranslate2 & MLX converter + RTF benchmarker
│   └── cli.py                   # Local `polyglot-asr` CLI
├── scripts/                     # Thin CLI wrappers invoked from Colab or terminal
├── notebooks/                   # Colab runner notebooks (01 baseline, 02 train, 03 export)
├── docs/                        # Colab execution playbook & benchmark results table
└── tests/                       # Local unit tests for metrics, normalizer, mixer, reporting
```

---

## References
* **LoRA-Whisper**: Song et al., *LoRA-Whisper: Parameter-Efficient and Extensible Multilingual ASR* (`arXiv:2406.06619`)
* **LoRA Language Experts**: *Efficient Multilingual ASR Finetuning via LoRA Language Experts* (`arXiv:2506.21555`)
* **Qwen3-ASR**: Qwen Team, *Qwen3-ASR Technical Report* (`arXiv:2601.21337`)
* **DoRA**: Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation* (`arXiv:2402.09353`)
* **PiSSA**: Meng et al., *PiSSA: Principal Singular Values and Singular Vectors Adaptation* (`arXiv:2404.02948`)
* **ASCEND**: Lovenia et al., *ASCEND: A Spontaneous Chinese-English Dataset for Code-switching in Multi-turn Conversation* (`arXiv:2112.06223`)

## License
MIT License — see [`LICENSE`](LICENSE).
