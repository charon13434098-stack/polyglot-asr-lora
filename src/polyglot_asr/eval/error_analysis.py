"""Normalized MER edit paths, overlapping diagnostic tags and paired reports."""

from __future__ import annotations

import json
import math
from collections import Counter
from html import escape
from pathlib import Path

import jiwer

from polyglot_asr.metrics.hallucination import detect_hallucination
from polyglot_asr.metrics.mer import (
    DEFAULT_NUM_BOOTSTRAP,
    paired_bootstrap_mer_test,
    tokenize_mixed,
)
from polyglot_asr.metrics.normalizer import TextNormalizer

BUCKETS = ("0", "1–2", "3+")
EDIT_TAGS = (
    "boundary",
    "english_missing",
    "english_to_cjk",
    "english_substitution",
    "english_insertion",
    "cjk",
    "cjk_substitution",
    "cjk_to_english",
    "other",
)
FLAGS = ("hallucination", "repetition_loop", "length_blowup", "dropped_output")


def load_predictions(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as source:
        for i, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not all(
                isinstance(row.get(k), str) for k in ("reference", "hypothesis")
            ):
                raise ValueError(f"{path}:{i} requires string reference and hypothesis")
            duration = row.get("duration")
            if duration is not None and (
                not isinstance(duration, (int, float))
                or not math.isfinite(duration)
                or duration < 0
            ):
                raise ValueError(f"{path}:{i} requires nonnegative duration in seconds")
            rows.append(row)
    if not rows:
        raise ValueError(f"No predictions in {path}")
    return rows


def pair_predictions(a: list[dict], b: list[dict]) -> list[dict]:
    """Validate both files and return B in A's order, preferring sample_id > id > index."""
    if len(a) != len(b):
        raise ValueError("Prediction counts differ")
    for key in ("sample_id", "id", "index"):
        if any(key in row for row in a + b):
            if any(type(row.get(key)) not in (str, int) for row in a + b):
                raise ValueError(f"Missing or invalid {key} in paired predictions")
            left = [row[key] for row in a]
            right = {row[key]: row for row in b}
            if (
                len(set(left)) != len(a)
                or len(right) != len(b)
                or set(left) != set(right)
            ):
                raise ValueError(f"Duplicate or mismatched {key} in paired predictions")
            b = [right[k] for k in left]
            break
    if any(x["reference"] != y["reference"] for x, y in zip(a, b)):
        raise ValueError(
            "Reference mismatch in paired predictions: both files must use the same split and text column"
        )
    return b


def _rate(errors, tokens):
    return errors / tokens if tokens else float(bool(errors))


def _operations(ref, hyp):
    if not ref or not hyp:
        for token in ref or hyp:
            yield ("delete", token, "") if ref else ("insert", "", token)
        return
    alignment = jiwer.process_words(" ".join(ref), " ".join(hyp)).alignments[0]
    for span in alignment:
        left = ref[span.ref_start_idx : span.ref_end_idx]
        right = hyp[span.hyp_start_idx : span.hyp_end_idx]
        for a, b in zip(
            left or [""] * len(right), right or [""] * len(left), strict=True
        ):
            yield span.type, a, b


def _diagnose(ref, row, gaps, norm):
    hyp = tokenize_mixed(row["hypothesis"], norm)
    edits = []
    counts = Counter()
    pos = 0
    # tokenize_mixed only produces ASCII words/numbers or single CJK characters.
    for op, a, b in _operations(ref, hyp):
        tags = []
        if op != "equal":
            if pos in gaps or (a and pos + 1 in gaps):
                tags.append("boundary")
            if a and a.isascii():
                tags.append(
                    "english_missing"
                    if not b
                    else "english_substitution"
                    if b.isascii()
                    else "english_to_cjk"
                )
            elif b and b.isascii():
                tags.append("cjk_to_english" if a else "english_insertion")
            else:
                neighbors = ref[max(0, pos - 1) : pos + 1]
                if (
                    a
                    or pos in gaps
                    or (neighbors and all(not t.isascii() for t in neighbors))
                ):
                    tags.append("cjk")
                    if op == "substitute":
                        tags.append("cjk_substitution")
                else:
                    tags.append("other")
            counts.update(tags)
        edits.append({"op": op, "ref": a, "hyp": b, "tags": tags})
        pos += bool(a)
    h = detect_hallucination(hyp, ref, audio_duration_sec=row.get("duration"))
    flags = [
        name
        for name, hit in zip(
            FLAGS,
            (
                h.is_hallucination,
                h.has_repetition_loop,
                h.has_length_blowup,
                ref and not hyp,
            ),
        )
        if hit
    ]
    errors = sum(e["op"] != "equal" for e in edits)
    return {
        "hypothesis": row["hypothesis"],
        "alignment": edits,
        "errors": errors,
        "mer": _rate(errors, len(ref)),
        "counts": dict(counts),
        "flags": flags,
        "repeated_phrase": h.repeated_phrase,
        "length_ratio": h.length_ratio,
    }


def _summary(rows, label):
    def aggregate(group):
        n = sum(r["tokens"] for r in group)
        errors = sum(r[label]["errors"] for r in group)
        return {
            "samples": len(group),
            "tokens": n,
            "errors": errors,
            "mer": _rate(errors, n) if group else None,
        }

    total = aggregate(rows)
    counts = Counter()
    for row in rows:
        counts.update(row[label]["counts"])
        counts.update(row[label]["flags"])
    categories = {}
    for tag in EDIT_TAGS + FLAGS:
        denom = len(rows) if tag in FLAGS else total["tokens"]
        categories[tag] = {
            "count": counts[tag],
            "rate": counts[tag] / denom if denom else None,
        }
    buckets = {k: aggregate([r for r in rows if r["bucket"] == k]) for k in BUCKETS}
    return dict(**total, categories=categories, buckets=buckets)


def analyze_predictions(
    a: list[dict],
    b: list[dict] | None = None,
    *,
    top_k=10,
    bootstrap=DEFAULT_NUM_BOOTSTRAP,
    seed=42,
    normalizer=None,
) -> dict:
    if not a or top_k < 0 or bootstrap < 1:
        raise ValueError("Need nonempty predictions, top_k >= 0 and bootstrap >= 1")
    norm = normalizer or TextNormalizer()
    models = {"A": a}
    if b is not None:
        models["B"] = pair_predictions(a, b)
    rows = []
    for i, item in enumerate(a):
        ref = tokenize_mixed(item["reference"], norm)
        gaps = {
            j for j in range(1, len(ref)) if ref[j - 1].isascii() != ref[j].isascii()
        }
        row = {
            "id": item.get("id", item.get("index", i)),
            "reference": item["reference"],
            "switches": len(gaps),
            "bucket": BUCKETS[0 if not gaps else 1 if len(gaps) <= 2 else 2],
            "tokens": len(ref),
        }
        for label, predictions in models.items():
            row[label] = _diagnose(ref, predictions[i], gaps, norm)
        if b is not None:
            row["delta"] = row["B"]["mer"] - row["A"]["mer"]
        rows.append(row)
    report = {
        "models": {k: _summary(rows, k) for k in models},
        "utterances": rows,
        "opencc_active": norm.opencc_active,
    }
    if b is not None:
        report["bootstrap"] = (
            paired_bootstrap_mer_test(
                [r["reference"] for r in a],
                [r["hypothesis"] for r in a],
                [r["hypothesis"] for r in models["B"]],
                bootstrap,
                seed,
                norm,
            ).to_dict()
            if report["models"]["A"]["tokens"]
            else None
        )
        report["seed"] = seed
        for key, sign in (("improved", -1), ("regressed", 1)):
            selected = [i for i, row in enumerate(rows) if sign * row["delta"] > 0]
            report[key] = sorted(selected, key=lambda i: -sign * rows[i]["delta"])[
                :top_k
            ]
    return report


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def markdown(report):
    models = report["models"]
    sources = [
        f"- {label} · <code>{escape(source)}</code>"
        for label, source in report.get("sources", {}).items()
    ]
    lines = [
        "# Code-switch diagnostics",
        "",
        *sources,
        "",
        (
            f"OpenCC active = {report['opencc_active']}. Edit rates use reference tokens. "
            "Flags use utterances. Boundary and script tags can overlap."
        ),
        "",
        "| Measure | " + " | ".join(models) + " |",
        "|---|" + "---:|" * len(models),
    ]

    def add(name, cell):
        lines.append(
            f"| {name} | " + " | ".join(cell(m) for m in models.values()) + " |"
        )

    add("Corpus MER", lambda m: pct(m["mer"]))
    for k in BUCKETS:
        add(
            f"MER · {k} switches",
            lambda m, k=k: (
                f"{pct(m['buckets'][k]['mer'])} (n={m['buckets'][k]['samples']})"
            ),
        )
    for tag in EDIT_TAGS + FLAGS:
        add(
            tag,
            lambda m, tag=tag: (
                f"{m['categories'][tag]['count']} ({pct(m['categories'][tag]['rate'])})"
            ),
        )
    if "B" in models:
        stats = report["bootstrap"]
        lines += [
            "",
            f"Paired bootstrap ({stats['valid_bootstrap_draws']}/{stats['num_bootstrap']} "
            "valid resamples) · B − A "
            f"{stats['diff_b_minus_a_pct']:+.2f} pp · 95% CI {stats['ci95_diff_pct']} pp · "
            f"p = {stats['p_value']}"
            if stats
            else "Bootstrap unavailable without reference tokens.",
        ]
        for key in ("improved", "regressed"):
            lines += ["", f"## Top {key} utterances", ""]
            if not report[key]:
                lines.append("No examples selected.")
            for index in report[key]:
                row = report["utterances"][index]
                lines.append(f"- Row {index + 1} ({row['delta'] * 100:+.2f} pp)")
                for label in models:
                    tokens = []
                    for e in row[label]["alignment"]:
                        old, new = escape(e["ref"]), escape(e["hyp"])
                        tokens.append(
                            old
                            if old == new
                            else (f"<del>{old}</del>" if old else "")
                            + (f"<ins>{new}</ins>" if new else "")
                        )
                    lines.append(f"  - {label} " + " ".join(tokens))
    return "\n".join(lines) + "\n"


def write_reports(report, output):
    path = Path(output)
    path.mkdir(exist_ok=True, parents=True)
    (path / "error_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    (path / "error_analysis.md").write_text(markdown(report), encoding="utf-8")
