"""Mixed Error Rate (MER), CJK/Latin script breakdown, and Paired Bootstrap significance testing."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import jiwer
import numpy as np

from polyglot_asr.metrics.hallucination import detect_hallucination
from polyglot_asr.metrics.normalizer import TextNormalizer

# Shared by the CLI, the error-analysis report, and the archived audit so that published
# intervals and ad-hoc comparisons use the same number of resamples by default.
DEFAULT_NUM_BOOTSTRAP = 5000

# Match either:
# 1) A single CJK Han / Hiragana / Katakana / iteration mark (`々`) / prolonged sound mark character
# 2) A contiguous Latin/numeric word (optionally with internal apostrophe like don't)
_CJK_CHAR_RE = re.compile(r"^[\u3005\u3400-\u4dbf\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\u30fc]$")
_LATIN_WORD_RE = re.compile(r"^[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*$")
_MIXED_TOKEN_RE = re.compile(
    r"[\u3005\u3400-\u4dbf\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\u30fc]"
    r"|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*"
)


def tokenize_mixed(text: str, normalizer: TextNormalizer | None = None) -> list[str]:
    """Tokenize CJK characters individually and Latin/English segments by word."""
    cleaned = normalizer(text) if normalizer is not None else text
    return _MIXED_TOKEN_RE.findall(cleaned)


def split_tokens_by_script(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Split a mixed token list into (cjk_tokens, latin_tokens)."""
    cjk = [t for t in tokens if _CJK_CHAR_RE.match(t)]
    latin = [t for t in tokens if _LATIN_WORD_RE.match(t)]
    return cjk, latin


def edit_counts(ref_toks: list[str], hyp_toks: list[str]) -> tuple[int, int, int, int]:
    """Return (substitutions, deletions, insertions, reference units) for a single utterance."""
    if not ref_toks:
        return 0, 0, len(hyp_toks), 0
    if not hyp_toks:
        return 0, len(ref_toks), 0, len(ref_toks)
    out = jiwer.process_words(" ".join(ref_toks), " ".join(hyp_toks))
    return out.substitutions, out.deletions, out.insertions, len(ref_toks)


def _corpus_error_counts(
    ref_token_lists: list[list[str]],
    hyp_token_lists: list[list[str]],
) -> tuple[int, int, int, int]:
    """Compute corpus-level (S, D, I, N) using jiwer's exact Levenshtein alignment."""
    total_s = 0
    total_d = 0
    total_i = 0
    total_n = 0
    for ref_toks, hyp_toks in zip(ref_token_lists, hyp_token_lists):
        s, d, i, n = edit_counts(ref_toks, hyp_toks)
        total_s += s
        total_d += d
        total_i += i
        total_n += n
    return total_s, total_d, total_i, total_n


def compute_mer(
    references: list[str],
    hypotheses: list[str],
    normalizer: TextNormalizer | None = None,
) -> float:
    """Compute corpus-level Mixed Error Rate (CJK char-level + Latin word-level)."""
    if len(references) != len(hypotheses):
        raise ValueError(f"Length mismatch: {len(references)} refs vs {len(hypotheses)} hyps")
    norm = normalizer or TextNormalizer()
    ref_lists = [tokenize_mixed(r, norm) for r in references]
    hyp_lists = [tokenize_mixed(h, norm) for h in hypotheses]
    s, d, i, n = _corpus_error_counts(ref_lists, hyp_lists)
    if n == 0:
        return 0.0 if i == 0 else 1.0
    return (s + d + i) / n


def compute_script_breakdown(
    references: list[str],
    hypotheses: list[str],
    normalizer: TextNormalizer | None = None,
) -> dict[str, float | int | None]:
    """Compute corpus-wide CJK CER and Latin/numeric WER via per-script alignment across all utterances."""
    if len(references) != len(hypotheses):
        raise ValueError(f"Length mismatch: {len(references)} refs vs {len(hypotheses)} hyps")
    norm = normalizer or TextNormalizer()

    ref_cjk_lists: list[list[str]] = []
    hyp_cjk_lists: list[list[str]] = []
    ref_lat_lists: list[list[str]] = []
    hyp_lat_lists: list[list[str]] = []

    for r, h in zip(references, hypotheses):
        r_cjk, r_lat = split_tokens_by_script(tokenize_mixed(r, norm))
        h_cjk, h_lat = split_tokens_by_script(tokenize_mixed(h, norm))
        ref_cjk_lists.append(r_cjk)
        hyp_cjk_lists.append(h_cjk)
        ref_lat_lists.append(r_lat)
        hyp_lat_lists.append(h_lat)

    cs, cd, ci, cn = _corpus_error_counts(ref_cjk_lists, hyp_cjk_lists)
    ls, ld, li, ln = _corpus_error_counts(ref_lat_lists, hyp_lat_lists)

    return {
        "cjk_cer": ((cs + cd + ci) / cn) if cn > 0 else None,
        "cjk_ref_tokens": cn,
        "latin_wer": ((ls + ld + li) / ln) if ln > 0 else None,
        "latin_ref_tokens": ln,
    }


def compute_script_strata(
    references: list[str],
    hypotheses: list[str],
    normalizer: TextNormalizer | None = None,
) -> dict[str, dict[str, float | int | None]]:
    """Stratify evaluation into cjk_only, code_switched (both CJK & Latin), and latin_only subsets."""
    if len(references) != len(hypotheses):
        raise ValueError(f"Length mismatch: {len(references)} refs vs {len(hypotheses)} hyps")
    norm = normalizer or TextNormalizer()
    buckets: dict[str, tuple[list[str], list[str]]] = {
        "cjk_only": ([], []),
        "code_switched": ([], []),
        "latin_only": ([], []),
    }
    for r, h in zip(references, hypotheses):
        r_cjk, r_lat = split_tokens_by_script(tokenize_mixed(r, norm))
        if r_cjk and r_lat:
            key = "code_switched"
        elif r_cjk:
            key = "cjk_only"
        elif r_lat:
            key = "latin_only"
        else:
            continue
        buckets[key][0].append(r)
        buckets[key][1].append(h)

    strata: dict[str, dict[str, float | int | None]] = {}
    for name, (b_refs, b_hyps) in buckets.items():
        if not b_refs:
            strata[name] = {
                "num_samples": 0,
                "mer_pct": None,
                "cjk_cer_pct": None,
                "latin_wer_pct": None,
                "latin_ref_tokens": 0,
            }
            continue
        bd = compute_script_breakdown(b_refs, b_hyps, normalizer=norm)
        strata[name] = {
            "num_samples": len(b_refs),
            "mer_pct": round(compute_mer(b_refs, b_hyps, normalizer=norm) * 100.0, 2),
            "cjk_cer_pct": round(bd["cjk_cer"] * 100.0, 2) if bd["cjk_cer"] is not None else None,
            "latin_wer_pct": round(bd["latin_wer"] * 100.0, 2) if bd["latin_wer"] is not None else None,
            "latin_ref_tokens": int(bd["latin_ref_tokens"] or 0),
        }
    return strata


def compute_cer(
    references: list[str],
    hypotheses: list[str],
    normalizer: TextNormalizer | None = None,
) -> float:
    """Compute corpus-level Character Error Rate (ignoring spaces)."""
    if len(references) != len(hypotheses):
        raise ValueError(f"Length mismatch: {len(references)} refs vs {len(hypotheses)} hyps")
    norm = normalizer or TextNormalizer()
    ref_lists = [list(norm(r).replace(" ", "")) for r in references]
    hyp_lists = [list(norm(h).replace(" ", "")) for h in hypotheses]
    s, d, i, n = _corpus_error_counts(ref_lists, hyp_lists)
    if n == 0:
        return 0.0 if i == 0 else 1.0
    return (s + d + i) / n


def compute_wer(
    references: list[str],
    hypotheses: list[str],
    normalizer: TextNormalizer | None = None,
) -> float:
    """Compute corpus-level Word Error Rate (space-delimited words)."""
    if len(references) != len(hypotheses):
        raise ValueError(f"Length mismatch: {len(references)} refs vs {len(hypotheses)} hyps")
    norm = normalizer or TextNormalizer()
    ref_lists = [norm(r).split() for r in references]
    hyp_lists = [norm(h).split() for h in hypotheses]
    s, d, i, n = _corpus_error_counts(ref_lists, hyp_lists)
    if n == 0:
        return 0.0 if i == 0 else 1.0
    return (s + d + i) / n


@dataclass(frozen=True)
class BootstrapResult:
    mer_a: float
    mer_b: float
    diff_b_minus_a: float
    relative_reduction_pct: float
    ci95_low: float
    ci95_high: float
    p_value: float
    significant: bool
    num_samples: int
    num_bootstrap: int
    valid_bootstrap_draws: int
    metric: str = "mer"
    zero_crossing_draws: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "mer_a_pct": round(self.mer_a * 100.0, 2),
            "mer_b_pct": round(self.mer_b * 100.0, 2),
            "metric_a_pct": round(self.mer_a * 100.0, 2),
            "metric_b_pct": round(self.mer_b * 100.0, 2),
            "diff_b_minus_a_pct": round(self.diff_b_minus_a * 100.0, 2),
            "relative_reduction_pct": round(self.relative_reduction_pct, 2),
            "ci95_diff_pct": [round(self.ci95_low * 100.0, 2), round(self.ci95_high * 100.0, 2)],
            "p_value": round(self.p_value, 4),
            "zero_crossing_draws": self.zero_crossing_draws,
            "significant_p05": self.significant,
            "num_samples": self.num_samples,
            "num_bootstrap": self.num_bootstrap,
            "valid_bootstrap_draws": self.valid_bootstrap_draws,
        }


def metric_units(text: str, metric: str, normalizer: TextNormalizer | None = None) -> list[str]:
    """Split a transcript into the units scored by MER, CER (characters), or WER (words)."""
    norm = normalizer or TextNormalizer()
    m = metric.lower()
    if m == "mer":
        return tokenize_mixed(text, norm)
    if m == "cer":
        return list(norm(text).replace(" ", ""))
    if m == "wer":
        return norm(text).split()
    raise ValueError(f"Unsupported metric '{metric}'. Expected one of: mer, cer, wer.")


def utterance_metric_counts(
    reference: str,
    hypothesis: str,
    metric: str = "mer",
    normalizer: TextNormalizer | None = None,
) -> tuple[int, int]:
    """Return per-utterance (edit_errors, ref_units) for MER, CER, or WER."""
    norm = normalizer or TextNormalizer()
    s, d, i, n = edit_counts(metric_units(reference, metric, norm), metric_units(hypothesis, metric, norm))
    return s + d + i, n


@lru_cache(maxsize=4)
def _resample_weights(n_utt: int, num_bootstrap: int, seed: int) -> np.ndarray:
    """Return a (num_bootstrap, n_utt) matrix of how often each utterance is drawn per resample.

    The draws are exactly those of ``random.Random(seed).randrange(n_utt)`` called
    ``num_bootstrap * n_utt`` times. CPython implements ``randrange`` by rejection sampling on
    the top bits of 32-bit Mersenne Twister outputs, so the same stream is replayed through
    NumPy's MT19937 to stay reproducible without a Python-level inner loop.
    """
    _, internal, _ = random.Random(seed).getstate()
    bit_generator = np.random.MT19937()
    state = bit_generator.state
    state["state"] = {"key": np.array(internal[:-1], dtype=np.uint32), "pos": internal[-1]}
    bit_generator.state = state

    bits = n_utt.bit_length()
    needed = num_bootstrap * n_utt
    accepted: list[np.ndarray] = []
    have = 0
    while have < needed:
        raw = bit_generator.random_raw(max(1024, 2 * (needed - have))) >> np.uint64(32 - bits)
        kept = raw[raw < n_utt].astype(np.int64)
        accepted.append(kept)
        have += kept.size
    draws = np.concatenate(accepted)[:needed]
    rows = np.repeat(np.arange(num_bootstrap, dtype=np.int64), n_utt)
    weights = np.bincount(rows * n_utt + draws, minlength=needed).reshape(num_bootstrap, n_utt)
    weights = weights.astype(np.int32)
    weights.setflags(write=False)
    return weights


def paired_bootstrap_from_counts(
    counts_a: list[tuple[int, int]],
    counts_b: list[tuple[int, int]],
    num_bootstrap: int = DEFAULT_NUM_BOOTSTRAP,
    seed: int = 42,
    metric: str = "mer",
) -> BootstrapResult:
    """Paired utterance-level bootstrap over precomputed per-utterance (errors, ref_units) pairs.

    The two-sided p-value is ``min(1, 2 * (k + 1) / (B + 1))`` where ``k`` is the number of
    resamples on the minority side of zero. The ``+ 1`` terms keep a finite simulation from
    reporting an impossible ``p = 0``: with B = 5000 and no crossing the result is 0.0004.
    """
    n_utt = len(counts_a)
    if n_utt == 0 or len(counts_b) != n_utt:
        raise ValueError("counts_a and counts_b must be non-empty and equal length")

    err_a = np.array([e for e, _ in counts_a], dtype=np.int64)
    err_b = np.array([e for e, _ in counts_b], dtype=np.int64)
    ref_units = np.array([n for _, n in counts_a], dtype=np.int64)
    if [n for _, n in counts_a] != [n for _, n in counts_b]:
        raise ValueError("Paired counts must share identical per-utterance reference units")
    total_ref = int(ref_units.sum())

    if not total_ref or num_bootstrap < 1:
        raise ValueError("Bootstrap requires reference tokens and at least one draw")
    val_a = int(err_a.sum()) / total_ref
    val_b = int(err_b.sum()) / total_ref
    rel_red = ((val_a - val_b) / val_a * 100.0) if val_a > 0 else 0.0

    weights = _resample_weights(n_utt, num_bootstrap, seed)
    boot_ref = weights @ ref_units
    boot_delta = weights @ (err_b - err_a)
    has_ref = boot_ref > 0
    valid = int(has_ref.sum())
    if not valid:
        raise ValueError("No valid bootstrap draws with reference tokens. Increase --bootstrap.")
    diffs = np.sort(boot_delta[has_ref] / boot_ref[has_ref])

    crossings = int(min((diffs >= 0.0).sum(), (diffs <= 0.0).sum()))
    p_value = min(1.0, 2.0 * (crossings + 1) / (valid + 1))

    return BootstrapResult(
        mer_a=val_a,
        mer_b=val_b,
        diff_b_minus_a=val_b - val_a,
        relative_reduction_pct=rel_red,
        ci95_low=float(diffs[int(0.025 * valid)]),
        ci95_high=float(diffs[min(int(0.975 * valid), valid - 1)]),
        p_value=p_value,
        significant=p_value < 0.05,
        num_samples=n_utt,
        num_bootstrap=num_bootstrap,
        valid_bootstrap_draws=valid,
        metric=metric.lower(),
        zero_crossing_draws=crossings,
    )


def paired_bootstrap_metric_test(
    references: list[str],
    hypotheses_a: list[str],
    hypotheses_b: list[str],
    metric: str = "mer",
    num_bootstrap: int = DEFAULT_NUM_BOOTSTRAP,
    seed: int = 42,
    normalizer: TextNormalizer | None = None,
) -> BootstrapResult:
    """Paired bootstrap significance test comparing baseline (A) vs candidate (B) on corpus MER/CER/WER."""
    n_utt = len(references)
    if n_utt == 0 or len(hypotheses_a) != n_utt or len(hypotheses_b) != n_utt:
        raise ValueError("references, hypotheses_a, and hypotheses_b must be non-empty and equal length")

    norm = normalizer or TextNormalizer()
    counts_a = [utterance_metric_counts(r, ha, metric=metric, normalizer=norm) for r, ha in zip(references, hypotheses_a)]
    counts_b = [utterance_metric_counts(r, hb, metric=metric, normalizer=norm) for r, hb in zip(references, hypotheses_b)]
    return paired_bootstrap_from_counts(counts_a, counts_b, num_bootstrap=num_bootstrap, seed=seed, metric=metric)


def paired_bootstrap_mer_test(
    references: list[str],
    hypotheses_a: list[str],
    hypotheses_b: list[str],
    num_bootstrap: int = DEFAULT_NUM_BOOTSTRAP,
    seed: int = 42,
    normalizer: TextNormalizer | None = None,
) -> BootstrapResult:
    """Paired bootstrap significance test comparing baseline (A) vs candidate (B) on corpus MER.

    Two-sided p-value tests H0: MER(B) == MER(A). Negative diff_b_minus_a means B is better than A.
    """
    return paired_bootstrap_metric_test(
        references=references,
        hypotheses_a=hypotheses_a,
        hypotheses_b=hypotheses_b,
        metric="mer",
        num_bootstrap=num_bootstrap,
        seed=seed,
        normalizer=normalizer,
    )


@dataclass
class ASRMetrics:
    mer: float
    cer: float
    wer: float
    cjk_cer: float | None
    latin_wer: float | None
    substitutions: int
    deletions: int
    insertions: int
    ref_tokens: int
    num_samples: int
    hallucination_rate: float
    repetition_loop_rate: float
    rtf: float | None = None
    worst_samples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mer": round(self.mer, 6),
            "mer_pct": round(self.mer * 100.0, 2),
            "cer": round(self.cer, 6),
            "cer_pct": round(self.cer * 100.0, 2),
            "wer": round(self.wer, 6),
            "wer_pct": round(self.wer * 100.0, 2),
            "cjk_cer": round(self.cjk_cer, 6) if self.cjk_cer is not None else None,
            "cjk_cer_pct": round(self.cjk_cer * 100.0, 2) if self.cjk_cer is not None else None,
            "latin_wer": round(self.latin_wer, 6) if self.latin_wer is not None else None,
            "latin_wer_pct": round(self.latin_wer * 100.0, 2) if self.latin_wer is not None else None,
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "ref_tokens": self.ref_tokens,
            "num_samples": self.num_samples,
            "hallucination_rate": round(self.hallucination_rate, 6),
            "hallucination_pct": round(self.hallucination_rate * 100.0, 2),
            "repetition_loop_rate": round(self.repetition_loop_rate, 6),
            "rtf": round(self.rtf, 4) if self.rtf is not None else None,
            "worst_samples": self.worst_samples,
        }


def evaluate_predictions(
    references: list[str],
    hypotheses: list[str],
    durations_sec: list[float] | None = None,
    total_inference_sec: float | None = None,
    normalizer: TextNormalizer | None = None,
    top_k_errors: int = 10,
) -> ASRMetrics:
    """Compute full ASR metric suite (MER, CJK/Latin breakdown, CER, WER, hallucination, RTF)."""
    if len(references) != len(hypotheses):
        raise ValueError(f"Length mismatch: {len(references)} refs vs {len(hypotheses)} hyps")
    norm = normalizer or TextNormalizer()

    ref_mixed = [tokenize_mixed(r, norm) for r in references]
    hyp_mixed = [tokenize_mixed(h, norm) for h in hypotheses]

    s, d, i, n = _corpus_error_counts(ref_mixed, hyp_mixed)
    mer = ((s + d + i) / n) if n > 0 else (0.0 if i == 0 else 1.0)
    cer = compute_cer(references, hypotheses, norm)
    wer = compute_wer(references, hypotheses, norm)
    breakdown = compute_script_breakdown(references, hypotheses, norm)

    hallucinations = 0
    loops = 0
    per_sample: list[dict[str, Any]] = []

    for idx, (ref_raw, hyp_raw, r_toks, h_toks) in enumerate(
        zip(references, hypotheses, ref_mixed, hyp_mixed)
    ):
        dur = durations_sec[idx] if durations_sec is not None else None
        h_res = detect_hallucination(h_toks, r_toks, audio_duration_sec=dur)
        if h_res.is_hallucination:
            hallucinations += 1
        if h_res.has_repetition_loop:
            loops += 1

        ss, dd, ii, nn = edit_counts(r_toks, h_toks)
        sample_mer = ((ss + dd + ii) / nn) if nn > 0 else (0.0 if ii == 0 else 1.0)
        per_sample.append(
            {
                "index": idx,
                "mer": round(sample_mer, 4),
                "reference": ref_raw,
                "hypothesis": hyp_raw,
                "hallucination": h_res.is_hallucination,
                "repeated_phrase": h_res.repeated_phrase,
            }
        )

    per_sample.sort(key=lambda item: item["mer"], reverse=True)
    num_samples = len(references)

    rtf: float | None = None
    if total_inference_sec is not None and durations_sec is not None:
        total_audio = sum(durations_sec)
        if total_audio > 0:
            rtf = total_inference_sec / total_audio

    return ASRMetrics(
        mer=mer,
        cer=cer,
        wer=wer,
        cjk_cer=breakdown["cjk_cer"],  # type: ignore[arg-type]
        latin_wer=breakdown["latin_wer"],  # type: ignore[arg-type]
        substitutions=s,
        deletions=d,
        insertions=i,
        ref_tokens=n,
        num_samples=num_samples,
        hallucination_rate=(hallucinations / num_samples) if num_samples else 0.0,
        repetition_loop_rate=(loops / num_samples) if num_samples else 0.0,
        rtf=rtf,
        worst_samples=per_sample[:top_k_errors],
    )
