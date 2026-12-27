# Polyglot ASR Evaluation Results

> Updated with verified **Stage 1 Zero-Shot Baselines** and **Stage 2 Whisper LoRA Ablations** (`CAiRE/ASCEND` test n=1,315 + `google/fleurs` ZH/JA/EN n=350 each).
> All metrics use unified NFKC + OpenCC `t2s` text normalization ([normalizer.py](../src/polyglot_asr/metrics/normalizer.py)).

## Main Ablation Table

| Model / Experiment | Method / Scope | Replay | ASCEND MER ↓ | ASCEND CJK / EN ↓ | FLEURS-ZH CER ↓ | FLEURS-JA CER ↓ | FLEURS-EN WER ↓ | Bootstrap vs. Base (ASCEND) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `whisper-large-v3-turbo-zero-shot` | Zero-shot (809M) | — | 20.07% | 18.17% / 43.48% | **8.56%** | 6.10% | 4.76% | baseline (`RTF 0.0273`) |
| `qwen3-asr-0.6b-zero-shot` | Zero-shot (600M) | — | 11.34% | 9.64% / 26.39% | **7.55%** | 9.00% | 4.77% | baseline (`RTF 0.0381`) |
| `exp1_whisper_lora_attn` | Whisper LoRA (`q,v`) | 0% | 13.08% | 12.00% / 22.32% | 11.53% | 5.41% | 7.30% | **-34.81% rel** ($p = 0.006$) |
| `exp2_whisper_lora_all` | Whisper LoRA (`all-linear`) | 15% | **10.97%** | **9.74% / 21.21%** | 10.17% | **4.64%** | **4.74%** | **-45.34% rel** ($p < 0.001$) |
| `exp3_whisper_dora_replay` | Whisper DoRA (`all-linear`) | 15% | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* |
| `exp4_whisper_pissa_replay` | Whisper PiSSA (`all-linear`) | 15% | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* | *Stage 3* |
| `exp5_qwen3_asr_lora` | Qwen3-ASR LoRA (`thinker`) | 20% | *Stage 4* | *Stage 4* | *Stage 4* | *Stage 4* | *Stage 4* | *Stage 4* |

### Verified Key Findings (Stage 1 + Stage 2)
1. **Embedded English rescued (-51.2% relative)**: Whisper-turbo's code-switching bottleneck was embedded English (`43.48% EN WER`). All-linear LoRA + 15% replay (`exp2`) slashed `EN WER` from **43.48% → 21.21%** and overall `ASCEND MER` from **20.07% → 10.97%** (**-45.34% relative**, Paired Bootstrap $p < 0.001$), **surpassing zero-shot `Qwen3-ASR-0.6B` (`11.34%`)** while retaining Whisper-turbo's edge deployment ecosystem.
2. **All-linear LoRA + 15% Replay beats Attention-only LoRA on every single dataset**:
   * Code-switching: `exp2` improves an extra **-2.11 MER points** over `exp1` (`13.08% → 10.97%`), empirically validating *LoRA Without Regret* on Whisper.
   * Anti-forgetting: `exp1` (0% replay) degraded `FLEURS-EN` (`4.76% → 7.30%`, +2.54%) and `FLEURS-ZH` (`8.56% → 11.53%`, +2.97%). Adding 15% balanced ZH/JA/EN replay in `exp2` **completely eliminated English forgetting (`4.74%`, -0.02%)**, **improved Japanese beyond baseline (`6.10% → 4.64%`, -1.46%)**, and recovered 1.36 points on `FLEURS-ZH` (`11.53% → 10.17%`).
3. **Why `FLEURS-ZH` still shows mild domain shift (`8.56% → 10.17%`)**: `ASCEND` consists of spontaneous Hong Kong conversational Mandarin (85% of training data), whereas `FLEURS-ZH` is formal read-aloud Mainland Mandarin (`cmn_hans_cn`), with only 5% (`15% / 3`) Chinese replay share.

## Local Edge Deployment Benchmark (Post-Merge)

| Export Format | Hardware | Precision | Disk Size (MB) | ASCEND MER ↓ | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `faster-whisper` (CTranslate2) | Colab L4 / Local CPU | `int8_float16` / `int8` | *Stage 5* | *Stage 5* | *Stage 5* |
| `mlx-whisper` | Apple Silicon Mac | `float16` / `4-bit` | *Stage 5* | *Stage 5* | *Stage 5* |
