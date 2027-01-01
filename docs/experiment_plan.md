# Colab Execution Playbook & Compute Unit Budget

This guide tracks the staged Colab execution plan for `polyglot-asr-lora` (budgeted at **~55–75 CU** out of 475.43 CU, leaving ~400 CU for the follow-up Small Model RLVR/GRPO project). GPUs and budgets are planned values. The Status column says what was done, and [results.md](results.md#5-provenance-of-every-experiment) records what is known about every run.

## Pre-Flight Checklist (Before Connecting a Paid GPU)
1. Push this repository to GitHub (public or private with PAT).
2. Create a Hugging Face Read/Write token (`HF_TOKEN`) and store it in Colab **Secrets** (`HF_TOKEN`).
3. *(Optional, not used by any run so far)* Request access to [`Shelton1013/SwitchLingua_audio`](https://huggingface.co/datasets/Shelton1013/SwitchLingua_audio) for Japanese-English speech. The configurations mark it as `optional: true`. Without access, training skips it, records the skip in `train_summary.json`, and uses ASCEND and FLEURS only. Any other source that fails to load stops the run.
4. Keep Google Drive mounted at `/content/drive/MyDrive/polyglot-asr-lora` so every `best_adapter` and `eval_summary.json` persists if a Colab session disconnects.

---

## Staged Execution & CU Budget

| Stage | Notebook / Config | Planned GPU | Smoke Test First? | Planned Budget | Deliverable | Status |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **Stage 0** | `02_train_ablation.ipynb` (`--smoke-test`) | **L4** (~1.8 CU/hr) | Yes (10 steps, ~3 min) | ~1–2 CU | Verify loaders, GPU bf16, Drive sync | No record in this repository |
| **Stage 1** | `01_eval_baseline.ipynb` (`exp0_baseline.yaml`) | **L4** (~1.8 CU/hr) | `--max-samples 20` first | ~3–4 CU | Zero-shot baseline numbers for Whisper-turbo & Qwen3-ASR-0.6B | Done on an L4 |
| **Stage 2** | `exp1_whisper_lora_attn.yaml` vs `exp2_whisper_lora_all.yaml` | **A100** (~7 CU/hr) | Yes, on L4 | ~15–20 CU | Recipe comparison: attention-only LoRA against all-linear LoRA with 15% replay | Done. GPU not recorded |
| **Stage 3** | `exp3_whisper_dora_replay.yaml` & `exp4_whisper_pissa_replay.yaml` | **A100** (~7 CU/hr) | Yes, on L4 | ~20–26 CU | Recipe comparison: DoRA and PiSSA against LoRA | `exp3` done on an A100. **`exp4` was not trained** |
| **Stage 4** | `exp5_qwen3_asr_lora.yaml` | **A100** (~7 CU/hr) | Yes, on L4 | ~12–16 CU | Cross-architecture comparison (Qwen3-ASR-0.6B LoRA) | Done, followed by `exp5b` and `exp5c`. GPU not recorded |
| **Stage 5** | `03_export_and_report.ipynb` | **L4** + **Local Mac** | — | ~1–2 CU | Merged HF model, CTranslate2 INT8, Apple Silicon MLX, final `docs/results.md` | Done for `exp2` |

### Golden Rules to Avoid Wasting Compute Units
* **Disconnect runtime immediately** after copying/verifying outputs on Google Drive (`Runtime -> Disconnect and delete runtime`).
* Always run `--smoke-test` (or `--max-samples 20` for eval) on **L4** before launching a multi-hour **A100** job.
* Use `--override training.output_dir=/content/drive/MyDrive/polyglot-asr-lora/outputs/<exp>` so checkpoints land directly in Drive.
