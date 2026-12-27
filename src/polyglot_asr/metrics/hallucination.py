"""Hallucination & repetition-loop detection for autoregressive ASR models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HallucinationResult:
    is_hallucination: bool
    has_repetition_loop: bool
    has_length_blowup: bool
    repeated_phrase: str | None = None
    max_consecutive_repeats: int = 1
    length_ratio: float | None = None


def detect_repetition_loop(
    tokens: list[str],
    min_ngram: int = 1,
    max_ngram: int = 8,
    min_repeats: int = 4,
) -> tuple[bool, str | None, int]:
    """Detect consecutive repeated n-grams (e.g., Whisper decoding loops)."""
    n = len(tokens)
    if n < min_repeats:
        return False, None, 1

    best_repeats = 1
    best_phrase: str | None = None

    upper_n = min(max_ngram, n // min_repeats)
    for k in range(min_ngram, upper_n + 1):
        # A run of m equal pairs at distance k contains 1 + floor(m/k)
        # complete copies. Checking every offset also catches overlapping starts.
        run = 0
        for i in range(k, n):
            run = run + 1 if tokens[i] == tokens[i - k] else 0
            repeats = 1 + run // k
            if repeats >= min_repeats and repeats > best_repeats:
                best_repeats = repeats
                best_phrase = " ".join(tokens[i + 1 - k : i + 1])

    return best_repeats >= min_repeats, best_phrase, best_repeats


def detect_hallucination(
    hyp_tokens: list[str],
    ref_tokens: list[str] | None = None,
    audio_duration_sec: float | None = None,
    min_repeats: int = 4,
    length_ratio_threshold: float = 2.5,
    min_blowup_tokens: int = 12,
    max_tokens_per_sec: float = 12.0,
) -> HallucinationResult:
    """Flag classic ASR hallucination failure modes on a single utterance."""
    has_loop, phrase, max_rep = detect_repetition_loop(hyp_tokens, min_repeats=min_repeats)

    length_ratio: float | None = None
    has_blowup = False
    if ref_tokens is not None and len(hyp_tokens) >= min_blowup_tokens:
        denom = max(len(ref_tokens), 1)
        length_ratio = len(hyp_tokens) / denom
        if length_ratio >= length_ratio_threshold:
            has_blowup = True

    if (
        audio_duration_sec is not None
        and audio_duration_sec >= 2.0
        and len(hyp_tokens) / audio_duration_sec >= max_tokens_per_sec
        and len(hyp_tokens) >= min_blowup_tokens
    ):
        has_blowup = True

    return HallucinationResult(
        is_hallucination=has_loop or has_blowup,
        has_repetition_loop=has_loop,
        has_length_blowup=has_blowup,
        repeated_phrase=phrase,
        max_consecutive_repeats=max_rep,
        length_ratio=length_ratio,
    )
