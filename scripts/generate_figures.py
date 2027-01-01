#!/usr/bin/env python
"""Draw the two README figures from docs/audit_summary.json and docs/diagnostics.json.

Needs matplotlib: ``pip install -e ".[figures]"``. Each PNG carries a digest of the numbers it was
drawn from. tests/test_figures.py compares it with the current files, so a stale figure fails CI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
AUDIT_JSON = "docs/audit_summary.json"
DIAGNOSTICS_JSON = "docs/diagnostics.json"
OVERVIEW_PNG = "docs/assets/ablation_overview.png"
EDGE_PNG = "docs/assets/edge_m1_benchmark.png"
DIGEST_KEY = "Data-SHA256"

BASELINES = {"exp0_whisper": "Whisper-large-v3-turbo", "exp0_qwen": "Qwen3-ASR-0.6B"}
# Archived model -> (zero-shot baseline, row label, recipe).
ROWS = {
    "exp0_whisper": ("exp0_whisper", "Whisper zero-shot", "no fine-tuning"),
    "exp1_attn": ("exp0_whisper", "exp1", "LoRA on q and v, no replay"),
    "exp2_all": ("exp0_whisper", "exp2", "LoRA on all linear layers, 15% spaced replay"),
    "exp3_dora": ("exp0_whisper", "exp3", "DoRA on all linear layers, 15% spaced replay"),
    "exp0_qwen": ("exp0_qwen", "Qwen zero-shot", "no fine-tuning"),
    "exp5_qwen": ("exp0_qwen", "exp5", "LoRA r = 32, 20% spaced replay"),
    "exp5b_reg": ("exp0_qwen", "exp5b", "LoRA r = 16, 25% spaced replay"),
    "exp5c_raw": ("exp0_qwen", "exp5c", "LoRA r = 16, 25% unspaced replay"),
}
RECIPES = tuple(model for model in ROWS if model not in BASELINES)
# Suite -> (panel title, x range in percentage points). Every panel uses the same scale.
LANGUAGES = {
    "fleurs_zh_test": ("Chinese, character error rate", (-3.0, 21.5)),
    "fleurs_ja_test": ("Japanese, character error rate", (-4.5, 12.7)),
    "fleurs_en_test": ("English, WER", (-1.7, 6.3)),
}
M1_ROWS = {
    "ct2_int8": ("CTranslate2 INT8", "CPU, beam search (beam = 5)"),
    "mlx_fp16": ("MLX FP16", "GPU, greedy decoding"),
    "mlx_4bit": ("MLX 4-bit", "GPU, greedy decoding"),
}

SURFACE, INK, INK_SECONDARY, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
CONTEXT = "#b3b3b3"
COLORS = {"exp0_whisper": "#257de0", "exp0_qwen": "#f47230"}
# The first installed family is used. matplotlib ships DejaVu Sans.
FONTS = ("Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans")
PIXEL_RATIO = 2


def overview_data(audit: dict[str, Any]) -> dict[str, Any]:
    """Collect the plotted numbers: ASCEND error rates and FLEURS changes as [value, low, high]."""
    ascend = {}
    for model in ROWS:
        scores = audit["ascend_strata"][model]
        mixed = scores["strata"]["code_switched"]
        ascend[model] = [scores["all_mer_pct"], mixed["latin_wer_pct"]]
        utterances = [scores["num_samples"], mixed["num_samples"]]
    fleurs = {}
    for suite in LANGUAGES:
        fleurs[suite] = {}
        for model in RECIPES:
            scopes = audit["bootstrap_fleurs"][suite][f"{ROWS[model][0]}__vs__{model}"]
            fleurs[suite][model] = [
                [scopes[scope]["diff_b_minus_a_pct"], *scopes[scope]["ci95_diff_pct"]]
                for scope in ("fixed_raw_ref", "format_neutral")
            ]
    without_loss = [
        ROWS[model][1]
        for model in RECIPES
        if all(low <= 0 for suite in LANGUAGES for _, low, _ in fleurs[suite][model])
    ]
    return {
        "ascend": ascend,
        "ascend_utterances": utterances,
        "fleurs": fleurs,
        "recipes_without_significant_loss": without_loss,
        "num_bootstrap": audit["num_bootstrap"],
    }


def edge_data(diagnostics: dict[str, Any]) -> dict[str, Any]:
    """Collect the plotted numbers of the Apple M1 benchmark."""
    edge = diagnostics["m1_edge"]
    return {
        "rows": {
            name: [
                edge["backends"][name]["disk_mb"],
                edge["backends"][name]["peak_rss_mb"],
                edge["backends"][name]["rtf"],
                edge["mer_pct"][name],
            ]
            for name in M1_ROWS
        },
        "utterances": edge["utterances"],
        "audio_s": edge["audio_s"],
        "ref_tokens": edge["ref_tokens"],
        "smallest_p_value": min(test["p_value"] for test in edge["paired_bootstrap"].values()),
    }


def digest(data: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def embedded_digest(path: Path) -> str | None:
    """Read the digest from a PNG text chunk without an imaging library."""
    content, position = path.read_bytes(), 8
    while position < len(content):
        length, kind = struct.unpack(">I4s", content[position : position + 8])
        body = content[position + 8 : position + 8 + length]
        if kind == b"tEXt" and body.startswith(DIGEST_KEY.encode() + b"\0"):
            return body.split(b"\0", 1)[1].decode()
        position += length + 12
    return None


class Canvas:
    """A matplotlib figure addressed in CSS pixels from the top-left corner."""

    def __init__(self, width: int, height: int) -> None:
        import matplotlib
        from matplotlib import font_manager, pyplot

        matplotlib.use("Agg")
        installed = {font.name for font in font_manager.fontManager.ttflist}
        matplotlib.rcParams["font.family"] = next(name for name in FONTS if name in installed)
        self.figure = pyplot.figure(figsize=(width / 100, height / 100), dpi=100 * PIXEL_RATIO, facecolor=SURFACE)
        self.axes = self.figure.add_axes((0, 0, 1, 1))
        self.axes.set_xlim(0, width)
        self.axes.set_ylim(height, 0)
        self.axes.axis("off")

    def text(self, x: float, y: float, content: str, size: float = 13, **style: Any) -> None:
        style = {"color": INK, "ha": "left", "va": "baseline", **style}
        self.axes.text(x, y, content, fontsize=size * 0.72, **style)

    def line(self, x: tuple[float, float], y: tuple[float, float], color: str, width: float, **style: Any) -> None:
        self.axes.plot(x, y, color=color, linewidth=width * 0.72, **style)

    def dot(self, x: float, y: float, color: str, *, filled: bool) -> None:
        style = {"markerfacecolor": color if filled else SURFACE, "markeredgecolor": color, "zorder": 4}
        self.axes.plot(x, y, "o", markersize=8 * 0.72, markeredgewidth=1.6 * 0.72, **style)

    def swatch(self, x: float, y: float, color: str) -> None:
        from matplotlib.patches import Rectangle

        self.axes.add_patch(Rectangle((x, y), 12, 12, facecolor=color, linewidth=0))

    def bar(self, x: float, y: float, length: float, color: str, thickness: float = 18, radius: float = 4) -> None:
        """Draw a horizontal bar centred on y with a square baseline and a rounded data end."""
        from matplotlib.patches import PathPatch
        from matplotlib.path import Path as Outline

        top, bottom, end = y - thickness / 2, y + thickness / 2, x + length
        vertices = [
            (x, top), (end - radius, top), (end, top), (end, top + radius),
            (end, bottom - radius), (end, bottom), (end - radius, bottom), (x, bottom), (x, top),
        ]  # fmt: skip
        codes = [Outline.MOVETO, Outline.LINETO, Outline.CURVE3, Outline.CURVE3]
        codes += [Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO, Outline.CLOSEPOLY]
        self.axes.add_patch(PathPatch(Outline(vertices, codes), facecolor=color, linewidth=0))

    def save(self, path: Path, data: dict[str, Any]) -> None:
        from matplotlib import pyplot

        self.figure.savefig(path, metadata={DIGEST_KEY: digest(data), "Software": None})
        pyplot.close(self.figure)


def _signed(value: float) -> str:
    return f"{value:+.2f}".replace("-", "\N{MINUS SIGN}")


def _row_label(canvas: Canvas, x: float, y: float, name: str, detail: str) -> None:
    canvas.text(x, y - 2, name, 14.5, weight="bold")
    canvas.text(x, y + 14, detail, 12.5, color=INK_SECONDARY)


def draw_overview(data: dict[str, Any], path: Path) -> None:
    width, height, left, plot_left, plot_right = 1200, 1004, 40, 342, 1160
    canvas = Canvas(width, height)
    canvas.text(left, 52, "Fine-tuning recipes: code-switching gains and single-language costs", 24, weight="bold")
    canvas.text(
        left,
        80,
        f"All {len(RECIPES)} recipes lower the error rate on Mandarin-English conversation. Only "
        f"{' and '.join(data['recipes_without_significant_loss'])} shows no significant increase in Chinese, "
        "Japanese or English.",
        15,
        color=INK_SECONDARY,
    )
    x = left
    for color, label in (*((COLORS[key], f"{name}, fine-tuned") for key, name in BASELINES.items()),
                         (CONTEXT, "zero-shot baseline")):  # fmt: skip
        canvas.swatch(x, 103, color)
        canvas.text(x + 19, 114, label)
        x += 265

    # ASCEND: two measures of the same eight models.
    canvas.text(left, 166, "Mandarin-English conversation (ASCEND test set), lower is better", 17, weight="bold")
    panel_width = (plot_right - plot_left - 40) / 2
    everything, mixed = data["ascend_utterances"]
    panels = (
        (plot_left, 22.5, f"Mixed error rate, all {everything:,} utterances (%)"),
        (plot_left + panel_width + 40, 49.0, f"WER on English words, {mixed} code-switched utterances (%)"),
    )
    top = 226
    for index, (panel_x, maximum, title) in enumerate(panels):
        canvas.text(panel_x, 196, title, 14)
        y = top
        for model, scores in data["ascend"].items():
            base, name, recipe = ROWS[model]
            y += 12 if model == "exp0_qwen" else 0
            if index == 0:
                _row_label(canvas, left, y, name, recipe)
            length = scores[index] / maximum * panel_width
            canvas.bar(panel_x, y, length, CONTEXT if model in BASELINES else COLORS[base])
            canvas.text(panel_x + length + 7, y + 5, f"{scores[index]:.2f}", 13.5)
            y += 37
        canvas.line((panel_x, panel_x), (top - 15, y - 22), CONTEXT, 1)

    # FLEURS: change from each model's own baseline, all three languages on one scale.
    canvas.text(left, 584, "Single-language speech (FLEURS test set), change from the model's own zero-shot score", 17,
                weight="bold")  # fmt: skip
    canvas.text(left, 607, "Percentage points with 95% confidence intervals. Right of zero is worse.", color=INK_SECONDARY)
    for x, filled, label in ((620, True, "main score"), (735, False, "format-neutral score (number formats unified)")):
        canvas.dot(x, 603, INK_SECONDARY, filled=filled)
        canvas.text(x + 11, 607, label)
    gap = 26
    scale = (plot_right - plot_left - 2 * gap) / sum(high - low for _, (low, high) in LANGUAGES.values())
    panel_x, top = plot_left, 672
    for suite, (title, (low, high)) in LANGUAGES.items():
        zero = panel_x - low * scale
        canvas.text(panel_x, 641, title, 14)
        bottom = top + 37 * len(RECIPES) - 8
        for tick in range(0, int(high) + 1, 5):
            at = zero + tick * scale
            canvas.line((at, at), (top - 20, bottom), INK_SECONDARY if tick == 0 else GRID, 1, zorder=1)
            canvas.text(at, bottom + 18, f"+{tick}" if tick else "0", 12.5, color=INK_SECONDARY, ha="center")
        y = top
        for model in RECIPES:
            base, name, recipe = ROWS[model]
            y += 12 if model == "exp5_qwen" else 0
            if suite == "fleurs_zh_test":
                _row_label(canvas, left, y, name, recipe)
            for (value, start, end), offset in zip(data["fleurs"][suite][model], (-5, 7), strict=True):
                ends = (zero + start * scale, zero + end * scale)
                canvas.line(ends, (y + offset, y + offset), COLORS[base], 2, zorder=3, solid_capstyle="round")
                canvas.dot(zero + value * scale, y + offset, COLORS[base], filled=offset < 0)
            main, neutral = data["fleurs"][suite][model]
            label_x = zero + max(main[2], neutral[2], 0) * scale + 10
            canvas.text(label_x, y + 5, _signed(main[0]), bbox={"facecolor": SURFACE, "linewidth": 0, "pad": 1})
            y += 37
        panel_x += (high - low) * scale + gap

    notes = (
        "Labels give the main score. Recipes differ in several settings, so a gap between two rows has no single cause.",
        "Spaced replay: FLEURS text with spaces between Chinese characters. Unspaced replay: the raw transcription column.",
        f"Intervals: paired bootstrap over utterances, B = {data['num_bootstrap']:,}. Data: {AUDIT_JSON}.",
    )
    for line, note in enumerate(notes):
        canvas.text(left, 948 + 19 * line, note, 12.5, color=INK_SECONDARY)
    canvas.save(path, data)


def draw_edge(data: dict[str, Any], path: Path) -> None:
    width, height, left, plot_left, plot_right, gap = 1200, 392, 40, 262, 1160, 30
    canvas = Canvas(width, height)
    canvas.text(left, 52, "Local inference on an Apple M1: size, memory, speed and error rate", 24, weight="bold")
    canvas.text(
        left,
        80,
        f"Whisper exp2 with the adapter merged. {data['utterances']} ASCEND test clips, {data['audio_s']} s of audio, "
        "one timed pass. Lower is better.",
        15,
        color=INK_SECONDARY,
    )
    panels = (
        ("Disk size (MB)", 2150.0, ",.1f"),
        ("Peak process memory (MB)", 1950.0, ",.1f"),
        ("Real-time factor", 3.4, ".2f"),
        ("Mixed error rate (%)", 17.5, ".2f"),
    )
    panel_width, top = (plot_right - plot_left - 3 * gap) / 4, 166
    for index, (title, maximum, number) in enumerate(panels):
        panel_x = plot_left + index * (panel_width + gap)
        canvas.text(panel_x, 128, title, 14)
        for row, (name, values) in enumerate(data["rows"].items()):
            y = top + 44 * row
            if index == 0:
                _row_label(canvas, left, y, *M1_ROWS[name])
            length = values[index] / maximum * panel_width
            canvas.bar(panel_x, y, length, COLORS["exp0_whisper"])
            canvas.text(panel_x + length + 7, y + 5, format(values[index], number), 13.5)
        bottom = top + 44 * len(data["rows"]) - 22
        canvas.line((panel_x, panel_x), (top - 17, bottom), CONTEXT, 1)
        if title == "Real-time factor":
            at = panel_x + panel_width / maximum
            canvas.line((at, at), (top - 17, bottom + 4), INK_SECONDARY, 1.5, linestyle=(0, (4, 2.7)))
            canvas.text(at, bottom + 19, "1.0 = real time", 12.5, color=INK_SECONDARY, ha="center")
    sample = (
        f"Error rates cover {data['ref_tokens']} reference tokens. No paired difference is significant, and a sample this "
        f"small cannot show equivalence (smallest p = {data['smallest_p_value']:.2f})."
    )
    notes = (
        "No configuration is faster than real time. Whisper pads each clip to 30 s, so long recordings would differ.",
        sample,
        f"The engines decode differently, so precision and hardware are not isolated. Data: {DIAGNOSTICS_JSON}.",
    )
    for line, note in enumerate(notes):
        canvas.text(left, 334 + 19 * line, note, 12.5, color=INK_SECONDARY)
    canvas.save(path, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root.resolve()
    audit = json.loads((root / AUDIT_JSON).read_text(encoding="utf-8"))
    diagnostics = json.loads((root / DIAGNOSTICS_JSON).read_text(encoding="utf-8"))
    draw_overview(overview_data(audit), root / OVERVIEW_PNG)
    draw_edge(edge_data(diagnostics), root / EDGE_PNG)
    print(f"Saved {OVERVIEW_PNG} and {EDGE_PNG}")


if __name__ == "__main__":
    main()
