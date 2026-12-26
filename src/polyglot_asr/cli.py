"""Local CLI (`polyglot-asr`) for offline transcription, MER scoring, and report aggregation."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from polyglot_asr.eval.report import merge_eval_summaries
from polyglot_asr.metrics.mer import evaluate_predictions, paired_bootstrap_mer_test
from polyglot_asr.metrics.normalizer import TextNormalizer


def _default_backend() -> str:
    if sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        try:
            import mlx_whisper  # noqa: F401

            return "mlx"
        except ImportError:
            pass
    return "faster-whisper"


def _cmd_transcribe(args: argparse.Namespace) -> None:
    backend = args.backend if args.backend != "auto" else _default_backend()
    audio_path = Path(args.audio)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if backend == "mlx":
        import mlx_whisper

        res = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=args.model,
            language=args.language,
        )
        text = str(res.get("text", "")).strip()
        segments = res.get("segments", [])
    elif backend == "faster-whisper":
        from faster_whisper import WhisperModel

        model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
        raw_segs, _ = model.transcribe(
            str(audio_path),
            beam_size=args.beam_size,
            language=args.language,
            vad_filter=args.vad,
        )
        segments = [
            {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
            for s in raw_segs
        ]
        text = " ".join(s["text"] for s in segments).strip()
    else:
        raise ValueError(f"Unsupported backend: {backend!r}")

    if args.json:
        print(json.dumps({"backend": backend, "model": args.model, "text": text, "segments": segments}, ensure_ascii=False, indent=2))
    elif args.timestamps and segments:
        for seg in segments:
            print(f"[{seg.get('start', 0.0):6.2f}s -> {seg.get('end', 0.0):6.2f}s] {seg.get('text', '')}")
    else:
        print(text)


def _cmd_score(args: argparse.Namespace) -> None:
    refs = Path(args.ref).read_text(encoding="utf-8").splitlines()
    hyps = Path(args.hyp).read_text(encoding="utf-8").splitlines()
    norm = TextNormalizer(
        convert_t2s=not args.no_t2s,
        lowercase=True,
        strip_punctuation=True,
    )
    metrics = evaluate_predictions(refs, hyps, normalizer=norm)
    print(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2))


def _cmd_compare(args: argparse.Namespace) -> None:
    if args.pred_a and args.pred_b:
        rows_a = [json.loads(line) for line in Path(args.pred_a).read_text(encoding="utf-8").splitlines() if line.strip()]
        rows_b = [json.loads(line) for line in Path(args.pred_b).read_text(encoding="utf-8").splitlines() if line.strip()]
        refs = [r["reference"] for r in rows_a]
        hyps_a = [r["hypothesis"] for r in rows_a]
        hyps_b = [r["hypothesis"] for r in rows_b]
    elif args.ref and args.hyp_a and args.hyp_b:
        refs = Path(args.ref).read_text(encoding="utf-8").splitlines()
        hyps_a = Path(args.hyp_a).read_text(encoding="utf-8").splitlines()
        hyps_b = Path(args.hyp_b).read_text(encoding="utf-8").splitlines()
    else:
        raise ValueError("Provide either (--pred-a and --pred-b) JSONL files or (--ref, --hyp-a, --hyp-b) text files.")

    norm = TextNormalizer(convert_t2s=not args.no_t2s, lowercase=True, strip_punctuation=True)
    res = paired_bootstrap_mer_test(
        references=refs,
        hypotheses_a=hyps_a,
        hypotheses_b=hyps_b,
        num_bootstrap=args.bootstrap,
        seed=args.seed,
        normalizer=norm,
    )
    print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))


def _cmd_merge_reports(args: argparse.Namespace) -> None:
    out = merge_eval_summaries(args.inputs, args.output)
    print(f"Merged {len(args.inputs)} report(s) into {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polyglot-asr",
        description="Code-switching multilingual ASR (ZH/JP/EN) local transcription & scoring CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("transcribe", help="Transcribe a local audio file via MLX or faster-whisper.")
    p_tr.add_argument("audio", help="Path to audio file (.wav, .mp3, .m4a, .flac).")
    p_tr.add_argument("--model", required=True, help="Local exported model dir or Hugging Face repo ID.")
    p_tr.add_argument("--backend", choices=["auto", "mlx", "faster-whisper"], default="auto")
    p_tr.add_argument("--language", default=None, help="Optional language code (omit for code-switching auto-detect).")
    p_tr.add_argument("--device", default="auto", help="faster-whisper device (auto/cpu/cuda).")
    p_tr.add_argument("--compute-type", default="int8", help="faster-whisper compute type (int8/float16/int8_float16).")
    p_tr.add_argument("--beam-size", type=int, default=5)
    p_tr.add_argument("--vad", action="store_true", help="Enable Silero VAD filter (faster-whisper).")
    p_tr.add_argument("--timestamps", action="store_true", help="Print segment timestamps.")
    p_tr.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_tr.set_defaults(func=_cmd_transcribe)

    p_sc = sub.add_parser("score", help="Compute MER/CJK-CER/EN-WER/hallucination rate from ref & hyp text files.")
    p_sc.add_argument("--ref", required=True, help="Reference transcripts (one per line).")
    p_sc.add_argument("--hyp", required=True, help="Hypothesis transcripts (one per line).")
    p_sc.add_argument("--no-t2s", action="store_true", help="Disable Traditional-to-Simplified normalization.")
    p_sc.set_defaults(func=_cmd_score)

    p_cmp = sub.add_parser("compare", help="Run Paired Bootstrap significance test between baseline (A) and candidate (B).")
    p_cmp.add_argument("--pred-a", default=None, help="Baseline predictions JSONL from scripts/run_eval.py.")
    p_cmp.add_argument("--pred-b", default=None, help="Candidate predictions JSONL from scripts/run_eval.py.")
    p_cmp.add_argument("--ref", default=None, help="Reference text file (if not using JSONL).")
    p_cmp.add_argument("--hyp-a", default=None, help="Baseline hypothesis text file.")
    p_cmp.add_argument("--hyp-b", default=None, help="Candidate hypothesis text file.")
    p_cmp.add_argument("--bootstrap", type=int, default=1000, help="Number of bootstrap resamples.")
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--no-t2s", action="store_true")
    p_cmp.set_defaults(func=_cmd_compare)

    p_mr = sub.add_parser("merge-reports", help="Merge multiple eval_summary.json files into one Markdown table.")
    p_mr.add_argument("inputs", nargs="+", help="Paths to eval_summary.json files.")
    p_mr.add_argument("-o", "--output", default="docs/results.md", help="Output Markdown file path.")
    p_mr.set_defaults(func=_cmd_merge_reports)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
