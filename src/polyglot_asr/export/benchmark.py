"""Post-export benchmarking with one fresh process per real configuration."""

from __future__ import annotations

import json
import multiprocessing
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from polyglot_asr.export.runtime import (
    RATE,
    EdgeModel,
    decode_audio,
    decoding_parameters,
    load_transcriber,
)
from polyglot_asr.metrics.mer import compute_mer, compute_script_breakdown
from polyglot_asr.metrics.normalizer import TextNormalizer


def _peak_rss_mb():
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss * (1 if sys.platform == "darwin" else 1024) / 1e6


def _measure(model: EdgeModel, files, device, language, repeats):
    size = model.verify()
    mock = model.backend == "mock"
    start = perf_counter()
    predict = load_transcriber(model, device, language)
    load = perf_counter() - start

    def read_clip(path):
        return (
            decode_audio(Path(path).read_bytes())
            if path
            else np.zeros(RATE, dtype=np.float32)
        )

    # Score once before timing so repeat count cannot affect later clips.
    predictions = [predict(read_clip(path)) for path in files]
    consistent = True
    elapsed = 0.0
    durations = []
    for path, expected in zip(files, predictions, strict=True):
        samples = read_clip(path)
        durations.append(len(samples) / RATE)
        start = perf_counter()
        outputs = [predict(samples) for _ in range(repeats)]
        elapsed += (perf_counter() - start) / repeats
        if any(text != expected for text in outputs):
            consistent = False
    audio = sum(durations)
    # Fixtures are intentionally synthetic and never presented as hardware timings.
    if mock:
        load, elapsed = 0.0, 0.01 * audio
    return {
        **asdict(model),
        "synthetic": mock,
        "disk_bytes": size,
        "disk_mb": size / 1e6,
        "cold_load_s": load,
        "warm_inference_s": elapsed,
        "rtf": elapsed / audio,
        "audio_s": audio,
        "durations_s": durations,
        "peak_rss_mb": None if mock else _peak_rss_mb(),
        "transcripts": predictions,
        "decoding_parameters": decoding_parameters(model.backend, language),
        "output_consistent": consistent,
    }


def benchmark_edge(
    models,
    audio_files=(),
    references=None,
    *,
    device="auto",
    language=None,
    hardware=None,
    repeats=1,
    dataset_label=None,
):
    files = list(audio_files)
    if not models or repeats < 1:
        raise ValueError("Specify models and at least one repeat")
    if not files:
        if any(m.backend != "mock" for m in models):
            raise ValueError("Real benchmarks require --audio")
        files = [None]
    if references is not None and len(references) != len(files):
        raise ValueError("Provide one reference per audio file")
    if any(m.backend == "mock" for m in models) and any(
        m.backend != "mock" for m in models
    ):
        raise ValueError("Do not mix mock and measured configurations")
    norm = TextNormalizer()
    results = []
    for model in models:
        if model.backend == "mock":
            row = _measure(model, files, device, language, repeats)
        else:
            # ru_maxrss is a process lifetime high-water mark.
            with ProcessPoolExecutor(
                1, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                row = pool.submit(
                    _measure, model, files, device, language, repeats
                ).result()
        if references is not None:
            hyps = row["transcripts"]
            scores = compute_script_breakdown(references, hyps, norm)
            row.update(
                mer=compute_mer(references, hyps, norm),
                cjk_cer=scores["cjk_cer"],
                en_wer=scores["latin_wer"],
            )
            base = results[0] if results else row
            row["delta_pp"] = {
                key: (row[key] - base[key]) * 100 if row[key] is not None else None
                for key in ("mer", "cjk_cer", "en_wer")
            }
        results.append(row)
    return {
        "hardware": "Synthetic"
        if results[0]["synthetic"]
        else hardware or f"{platform.system()} {platform.machine()} / {device}",
        "repeats": repeats,
        "dataset_label": dataset_label,
        "device": device,
        "language": language,
        "files": [str(f) if f else "fixture" for f in files],
        "opencc_active": norm.opencc_active,
        "results": results,
    }


def _fmt(number, spec=".3f"):
    return "—" if number is None else format(number, spec)


def benchmark_markdown(report):
    hardware = report["hardware"].replace("|", r"\|").replace("\n", " ")
    label = (
        (report.get("dataset_label") or "")
        .replace("|", r"\|")
        .replace("\n", " ")
        .strip()
    )
    metric = f"{label} MER ↓" if label else "MER ↓"
    lines = ["## Local Edge Deployment Benchmark", ""]
    if report["results"][0]["synthetic"]:
        lines += ["> Synthetic mock data. No hardware measurements.", ""]
    lines += [
        f"| Export Format | Hardware | Precision | Disk Size (MB) | {metric} | RTF ↓ |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    details = [
        "",
        "Mean warm pass over all clips. Deltas are percentage points vs row 1.",
        "",
        "| Row | Cold load (s) | Warm (s) | Peak RSS (MB) | CJK CER | EN WER | Δ MER | Δ CJK | Δ EN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, row in enumerate(report["results"], 1):
        lines.append(
            f"| `{row['backend']}` | {hardware} | `{row['precision']}` | {row['disk_mb']:.2f} | "
            f"{_fmt(row.get('mer'), '.2%')} | {row['rtf']:.4f} |"
        )
        cells = [
            str(i),
            _fmt(row["cold_load_s"]),
            _fmt(row["warm_inference_s"]),
            _fmt(row["peak_rss_mb"], ".1f"),
            _fmt(row.get("cjk_cer"), ".2%"),
            _fmt(row.get("en_wer"), ".2%"),
        ]
        cells.extend(
            _fmt(row.get("delta_pp", {}).get(k), "+.2f")
            for k in ("mer", "cjk_cer", "en_wer")
        )
        details.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines + details) + "\n"


def run_cli(args):
    models = []
    for spec in args.config:
        parts = spec.split(":", 2)
        if len(parts) != 3:
            raise ValueError("Expected --config BACKEND:PRECISION:PATH")
        models.append(EdgeModel(*parts))
    if args.mock:
        models.append(EdgeModel("mock", "mock"))
    refs = Path(args.ref).read_text(encoding="utf-8").splitlines() if args.ref else None
    if args.write_predictions and refs is None:
        raise ValueError("--write-predictions requires --ref")
    report = benchmark_edge(
        models,
        args.audio,
        refs,
        device=args.device,
        language=args.language,
        hardware=args.hardware,
        repeats=args.repeats,
        dataset_label=args.dataset_label,
    )
    path = Path(args.output)
    path.mkdir(parents=True, exist_ok=True)
    md = benchmark_markdown(report)
    (path / "benchmark_edge.md").write_text(md, encoding="utf-8")
    (path / "benchmark_edge.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.write_predictions:
        for i, row in enumerate(report["results"], 1):
            name = f"{i:02d}-{row['backend']}-{row['precision']}.jsonl"
            with (path / name).open("w", encoding="utf-8") as out:
                for index, (ref, hyp, duration) in enumerate(
                    zip(refs, row["transcripts"], row["durations_s"], strict=True)
                ):
                    record = {
                        "index": index,
                        "audio": report["files"][index],
                        "reference": ref,
                        "hypothesis": hyp,
                        "duration": duration,
                    }
                    print(json.dumps(record, ensure_ascii=False), file=out)
    print(md)
