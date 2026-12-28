# Polyglot ASR Evaluation Results

> Updated with verified **Stage 1 Zero-Shot Baselines**, **Stage 2 Whisper LoRA Ablations**, **Stage 3 Whisper DoRA Ablation**, and **Stage 4 Qwen3-ASR LoRA** (`CAiRE/ASCEND` test n=1,315 + `google/fleurs` ZH/JA/EN n=350 each).
> All metrics use unified NFKC + OpenCC `t2s` text normalization ([normalizer.py](../src/polyglot_asr/metrics/normalizer.py)).

## Main Ablation Table

| Model / Experiment | Method / Scope | Replay | ASCEND MER ↓ | ASCEND CJK / EN ↓ | FLEURS-ZH CER ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER ↓ | Bootstrap vs. Base (ASCEND) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `whisper-large-v3-turbo-zero-shot` | Zero-shot (809M) | — | 20.07% | 18.17% / 43.48% | **8.56%** | 6.10% | 4.76% | baseline (`RTF 0.0273`) |
| `qwen3-asr-0.6b-zero-shot` | Zero-shot (600M) | — | 11.34% | 9.64% / 26.39% | **7.55%** | 9.00% | 4.77% | baseline (`RTF 0.0381`) |
| `exp1_whisper_lora_attn` | Whisper LoRA (`q,v`) | 0% | 13.08% | 12.00% / 22.32% | 11.53% | 5.41% | 7.30% | **-34.81% rel** ($p = 0.006$) |
| `exp2_whisper_lora_all` | Whisper LoRA (`all-linear`) | 15% | 10.97% | 9.74% / **21.21%** | 10.17% | **4.64%** | **4.74%** | **-45.34% rel** ($p < 0.001$) |
| `exp3_whisper_dora_replay` | Whisper DoRA (`all-linear`) | 15% | 11.02% | 9.77% / 21.44% | 9.93% | 4.68% | 5.00% | **-45.08% rel** ($p < 0.001$); vs. `exp2`: +0.05% ($p = 0.806$, n.s.) |
| `exp4_whisper_pissa_replay` | Whisper PiSSA (`all-linear`) | 15% | *Optional / Pending* | *—* | *—* | *—* | *—* | *—* |
| `exp5_qwen3_asr_lora` | Qwen3-ASR LoRA (`thinker`) | 20% | **10.01%** | **8.12%** / 22.32% | 16.72% | 11.62% | 5.09% | **-11.69% rel**, CI `[-1.98, -0.66]` ($p < 0.001$) |

### Verified Key Findings
1. **Embedded English rescued on Whisper (-51.2% relative)**: Whisper-turbo's code-switching bottleneck was embedded English (`43.48% EN WER`). All-linear LoRA + 15% replay (`exp2`) slashed `EN WER` from **43.48% → 21.21%** and overall `ASCEND MER` from **20.07% → 10.97%** (**-45.34% relative**, $p < 0.001$), **surpassing zero-shot `Qwen3-ASR-0.6B` (`11.34%`)** while preserving Japanese (`6.10% → 4.64%`) and English (`4.76% → 4.74%`).
2. **DoRA yields no statistically significant gain over all-linear LoRA (`exp3` vs. `exp2`)**: Under identical 15% replay and all-linear targets (`train_loss=0.3045`, 1,053 steps on A100 at `4.79 s/step` with `batch=8×4` and `gradient_checkpointing=False`), DoRA reached `11.02%` ASCEND MER vs. LoRA's `10.97%` (**+0.05% diff, paired bootstrap $p = 0.806$, not significant**), with virtually identical monolingual preservation (`ZH 9.93% / JA 4.68% / EN 5.00%`). Combined with DoRA's severe micro-batch overhead when `gradient_checkpointing=True` (16× column-norm recomputation per step, >29 s/step on L4 vs. 4.4 s/step for LoRA), **standard all-linear LoRA (`exp2`) is the clear Whisper winner** for this data regime.
3. **Stark cross-architecture divergence in replay resistance (`exp2` vs. `exp5`)**:
   * `exp5_qwen3_asr_lora` achieved the **lowest overall code-switching MER (`10.01%`, -11.69% relative vs. Qwen baseline, $p < 0.001$)**.
   * However, even with **20% monolingual replay**, fine-tuning only the generative LLM `thinker` at `lr=1e-4` for 3 epochs (`train_loss=0.2482`, no early stopping) caused severe monolingual regression on `FLEURS-ZH` (`7.55% → 16.72%`) and `FLEURS-JA` (`9.00% → 11.62%`), while `FLEURS-EN` remained stable (`4.77% → 5.09%`). In contrast, Whisper's encoder-decoder `exp2` with only **15% replay** fully protected JA and EN and limited ZH domain shift to `10.17%`.

## Local Edge Deployment Benchmark (Post-Merge)

| Export Format | Hardware | Precision | Disk Size (MB) | ASCEND MER ↓ | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `faster-whisper` (CTranslate2) | Colab L4 / Local CPU | `int8_float16` / `int8` | *Stage 5* | *Stage 5* | *Stage 5* |
| `mlx-whisper` | Apple Silicon Mac | `float16` / `4-bit` | *Stage 5* | *Stage 5* | *Stage 5* |
