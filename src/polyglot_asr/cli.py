"""Local CLI (`polyglot-asr`) for offline transcription, MER scoring, and report aggregation."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from polyglot_asr.eval.report import merge_eval_summaries
from polyglot_asr.metrics.mer import (
    DEFAULT_NUM_BOOTSTRAP,
    evaluate_predictions,
    paired_bootstrap_metric_test,
)
from polyglot_asr.metrics.normalizer import FormatNeutralNormalizer, TextNormalizer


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

    # Pass the same PCM to both backends. Their path loaders depend on
    # external ffmpeg (MLX) or PyAV's removed metadata_errors option.
    from polyglot_asr.export.runtime import decode_audio

    # Preserve support for long local recordings. Live uploads stay bounded.
    samples = decode_audio(audio_path.read_bytes(), max_seconds=float("inf"))
    if backend in {"mlx", "mlx-whisper"}:
        import mlx_whisper

        res = mlx_whisper.transcribe(
            samples,
            path_or_hf_repo=args.model,
            language=args.language,
        )
        text = str(res.get("text", "")).strip()
        segments = res.get("segments", [])
    elif backend == "faster-whisper":
        from faster_whisper import WhisperModel

        model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
        raw_segs, _ = model.transcribe(
            samples,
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


def _normalizer(args: argparse.Namespace) -> TextNormalizer:
    view = FormatNeutralNormalizer if args.format_neutral else TextNormalizer
    return view(
        convert_t2s=not args.no_t2s,
        lowercase=not args.keep_case,
        strip_punctuation=not args.keep_punct,
    )


def _cmd_score(args: argparse.Namespace) -> None:
    refs = Path(args.ref).read_text(encoding="utf-8").splitlines()
    hyps = Path(args.hyp).read_text(encoding="utf-8").splitlines()
    norm = _normalizer(args)
    metrics = evaluate_predictions(refs, hyps, normalizer=norm)
    print(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2))


def _cmd_compare(args: argparse.Namespace) -> None:
    if args.pred_a and args.pred_b:
        from polyglot_asr.eval.error_analysis import load_predictions, pair_predictions

        rows_a = load_predictions(args.pred_a)
        rows_b = pair_predictions(rows_a, load_predictions(args.pred_b))
        refs = [r["reference"] for r in rows_a]
        hyps_a = [r["hypothesis"] for r in rows_a]
        hyps_b = [r["hypothesis"] for r in rows_b]
    elif args.ref and args.hyp_a and args.hyp_b:
        refs = Path(args.ref).read_text(encoding="utf-8").splitlines()
        hyps_a = Path(args.hyp_a).read_text(encoding="utf-8").splitlines()
        hyps_b = Path(args.hyp_b).read_text(encoding="utf-8").splitlines()
    else:
        raise ValueError("Provide either (--pred-a and --pred-b) JSONL files or (--ref, --hyp-a, --hyp-b) text files.")

    norm = _normalizer(args)
    res = paired_bootstrap_metric_test(
        references=refs,
        hypotheses_a=hyps_a,
        hypotheses_b=hyps_b,
        metric=args.metric,
        num_bootstrap=args.bootstrap,
        seed=args.seed,
        normalizer=norm,
    )
    print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))


def _cmd_merge_reports(args: argparse.Namespace) -> None:
    out = merge_eval_summaries(args.inputs, args.output)
    print(f"Merged {len(args.inputs)} report(s) into {out}")


def _cmd_diagnostics(args):
    from polyglot_asr.eval.dashboard import render_dashboard
    from polyglot_asr.eval.error_analysis import (
        analyze_predictions,
        load_predictions,
        write_reports,
    )

    report = analyze_predictions(
        load_predictions(args.pred_a),
        load_predictions(args.pred_b) if args.pred_b else None,
        top_k=args.top_k, bootstrap=args.bootstrap, seed=args.seed,
        normalizer=_normalizer(args),
    )
    report["sources"] = {"A": Path(args.pred_a).name}
    if args.pred_b:
        report["sources"]["B"] = Path(args.pred_b).name
    output = Path(args.output)
    write_reports(report, output)
    if args.command == "dashboard":
        (output / "dashboard.html").write_text(render_dashboard(report), encoding="utf-8")
    print(f"Wrote {args.command} reports to {output}")


def _cmd_benchmark(args):
    from polyglot_asr.export.benchmark import run_cli

    run_cli(args)


def _cmd_live(args):
    from polyglot_asr.demo.live_transcribe import run_cli

    run_cli(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polyglot-asr",
        description="Code-switching multilingual ASR (ZH/JP/EN) local transcription & scoring CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("transcribe", help="Transcribe a local audio file via MLX or faster-whisper.")
    p_tr.add_argument("audio", help="Path to audio file (.wav, .mp3, .m4a, .flac).")
    p_tr.add_argument("--model", required=True, help="Local exported model dir or Hugging Face repo ID.")
    p_tr.add_argument("--backend", choices=["auto", "mlx", "mlx-whisper", "faster-whisper"], default="auto")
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
    p_sc.set_defaults(func=_cmd_score)

    p_cmp = sub.add_parser("compare", help="Run Paired Bootstrap significance test between baseline (A) and candidate (B).")
    p_cmp.add_argument("--pred-a", default=None, help="Baseline predictions JSONL from scripts/run_eval.py.")
    p_cmp.add_argument("--pred-b", default=None, help="Candidate predictions JSONL from scripts/run_eval.py.")
    p_cmp.add_argument("--ref", default=None, help="Reference text file (if not using JSONL).")
    p_cmp.add_argument("--hyp-a", default=None, help="Baseline hypothesis text file.")
    p_cmp.add_argument("--hyp-b", default=None, help="Candidate hypothesis text file.")
    p_cmp.add_argument("--metric", choices=["mer", "cer", "wer"], default="mer",
                       help="MER for code-switched speech, CER for Chinese or Japanese, WER for English.")
    p_cmp.add_argument("--bootstrap", type=int, default=DEFAULT_NUM_BOOTSTRAP, help="Number of bootstrap resamples.")
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.set_defaults(func=_cmd_compare)

    p_mr = sub.add_parser("merge-reports", help="Merge multiple eval_summary.json files into one Markdown table.")
    p_mr.add_argument("inputs", nargs="+", help="Paths to eval_summary.json files.")
    p_mr.add_argument("-o", "--output", default="outputs/merged_results.md", help="Output Markdown file path.")
    p_mr.set_defaults(func=_cmd_merge_reports)

    scoring_commands = [p_sc, p_cmp]
    for name, description in (
        ("analyze", "Write token error diagnostics as JSON and Markdown."),
        ("dashboard", "Write diagnostics plus a standalone interactive dashboard."),
    ):
        diag = sub.add_parser(name, help=description)
        diag.add_argument("--pred-a", "--predictions", required=True, help="Predictions JSONL.")
        diag.add_argument("--pred-b", help="Optional paired candidate JSONL.")
        diag.add_argument("--top-k", type=int, default=10)
        diag.add_argument("--bootstrap", type=int, default=DEFAULT_NUM_BOOTSTRAP)
        diag.add_argument("--seed", type=int, default=42)
        scoring_commands.append(diag)
        diag.add_argument("-o", "--output", "--output-dir", default="outputs/analysis")
        diag.set_defaults(func=_cmd_diagnostics)

    for command in scoring_commands:
        command.add_argument("--no-t2s", action="store_true", help="Disable Traditional-to-Simplified normalization.")
        command.add_argument("--keep-case", action="store_true", help="Preserve letter case.")
        command.add_argument("--keep-punct", action="store_true", help="Preserve punctuation during normalization.")
        command.add_argument("--format-neutral", action="store_true",
                             help="Also unify written numbers, dates, percentages, and abbreviations.")

    edge = sub.add_parser("benchmark-edge", help="Benchmark local exported Whisper models.")
    edge.add_argument("--config", action="append", default=[], metavar="BACKEND:PRECISION:PATH",
                      help="Repeat for each local export. First is the accuracy baseline.")
    edge.add_argument("--audio", nargs="+", default=[], help="Audio clips in reference order.")
    edge.add_argument("--ref", help="UTF-8 transcripts, one line per clip.")
    edge.add_argument("--write-predictions", action="store_true",
                      help="Write paired JSONL for analyze/dashboard (requires --ref).")
    edge.add_argument("--dataset-label", help="Dataset name for the MER column.")
    edge.add_argument("--hardware", help="Hardware label for the results table.")
    edge.add_argument("--repeats", type=int, default=1)
    edge.add_argument("-o", "--output", "--output-dir", default="outputs/edge")
    edge.set_defaults(func=_cmd_benchmark)

    live = sub.add_parser("live", help="Serve local microphone and file transcription.")
    live.add_argument("--port", type=int, default=8765)
    live.add_argument("--backend", choices=["faster-whisper", "mlx-whisper"], default="faster-whisper")
    live.add_argument("--model", help="Local model directory.")
    live.add_argument("--model-b", help="Second directory for A/B comparison.")
    live.add_argument("--precision", "--compute-type", help="Default int8 for CT2, float16 for MLX.")
    live.add_argument("--precision-b", help="Defaults to the first model's precision.")
    live.set_defaults(func=_cmd_live)
    for command in (edge, live):
        command.add_argument("--mock", action="store_true", help="Use synthetic predictions offline.")
        command.add_argument("--device", default="auto", help="CT2 device (auto/cpu/cuda).")
        command.add_argument("--language", help="Optional Whisper language hint.")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {"transcribe", "analyze", "dashboard", "compare", "score", "live", "benchmark-edge"}:
        try:
            args.func(args)
        except (ValueError, OSError, ImportError) as exc:
            parser.error(str(exc))
    else:
        args.func(args)


if __name__ == "__main__":
    main()
