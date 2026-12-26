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
