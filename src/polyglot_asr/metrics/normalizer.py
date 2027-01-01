"""Text normalization for Chinese, Japanese, English, and code-switched ASR scoring.

Two views are provided:

* ``TextNormalizer`` is the strict view behind every headline number. It folds case, width,
  script variant, and punctuation, and does not unify how numbers are written.
* ``FormatNeutralNormalizer`` is the secondary view. It additionally maps written variants of
  the same spoken content (``二零一一`` and ``2011``, ``20%`` and ``百分之二十``) to one form, so the
  gap between the two views shows how much of an error rate is formatting.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from polyglot_asr.metrics.numerals import (
    strip_thousands_separators,
    unify_written_format,
)

# Bump when the rules change: the value is part of the audit file and of evaluation fingerprints.
FORMAT_NEUTRAL_SPEC_VERSION = 1

# Punctuation replaced by a space. U+2000-206F contains the curly apostrophe U+2019, so the
# strict view splits "don’t" into "don t" while "don't" stays one word. Published strict scores
# were computed this way and it is kept for comparability; the format-neutral view folds both.
_PUNCT_RE = re.compile(
    r"[\u3000-\u3004\u3006-\u303f\uff00-\uffef\u2000-\u206f"
    r"!\"#$%&()*+,\-./:;<=>?@\[\\\]^_`{|}~・…—–―「」『』【】《》〈〉（）［］｛｝、。，．！？：；～]+"
)
_LONE_APOS_RE = re.compile(r"(?<![A-Za-z])'|'(?![A-Za-z])")
_WHITESPACE_RE = re.compile(r"\s+")
# Special tokens and non-speech tags in angle or square brackets: <|zh|>, <unk>, [noise], [UNK].
# Parenthesised cues such as (laughs) are not tags and stay in the text.
_TAG_RE = re.compile(r"<\|[^|]+\|>|<[^>]+>|\[[^\]]+\]")
UNK_MARKER_RE = re.compile(r"\[unk\]|<unk>|<\|unk\|>", re.IGNORECASE)


def count_unk_markers(text: str) -> int:
    """Count literal unknown-token markers, which tag stripping removes before scoring."""
    return len(UNK_MARKER_RE.findall(text or ""))


def strip_unk_markers(text: str) -> str:
    """Remove literal unknown-token markers from a training label."""
    return _WHITESPACE_RE.sub(" ", UNK_MARKER_RE.sub(" ", text)).strip()


@dataclass
class TextNormalizer:
    """Strict scoring view: tags, width, Traditional/Simplified, case, and punctuation."""

    convert_t2s: bool = True
    lowercase: bool = True
    strip_punctuation: bool = True
    strip_tags: bool = True
    _cc: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.convert_t2s:
            return
        try:
            from opencc import OpenCC
        except ImportError as exc:
            # Skipping the conversion would silently change scores: on ASCEND it adds about
            # 4.5 points of MER to zero-shot Whisper, which often writes Traditional Chinese.
            raise ImportError(
                "convert_t2s=True requires OpenCC. Install it with "
                "`pip install opencc-python-reimplemented`, or pass convert_t2s=False "
                "(--no-t2s) and do not compare the result with published scores."
            ) from exc
        self._cc = OpenCC("t2s")

    @property
    def opencc_active(self) -> bool:
        return self._cc is not None

    def _fold(self, text: str) -> str:
        if self.strip_tags:
            text = _TAG_RE.sub(" ", text)
        text = unicodedata.normalize("NFKC", text)
        if self._cc is not None:
            text = self._cc.convert(text)
        return text.lower() if self.lowercase else text

    def __call__(self, text: str) -> str:
        if not text:
            return ""
        out = self._fold(text)
        if self.strip_punctuation:
            out = _PUNCT_RE.sub(" ", out)
            out = _LONE_APOS_RE.sub(" ", out)
        return _WHITESPACE_RE.sub(" ", out).strip()


@dataclass
class FormatNeutralNormalizer(TextNormalizer):
    """Secondary scoring view that also unifies number and abbreviation formats.

    The same rules are applied to references and hypotheses, independently of each other. Numbers
    are compared by value, so ``three``, ``3``, and ``三`` become equal: on code-switched speech
    this view can hide a numeral written in the other language. Currency symbols and measurement
    units are left alone.
    """

    def __post_init__(self) -> None:
        if not (self.lowercase and self.strip_punctuation and self.strip_tags):
            raise ValueError("FormatNeutralNormalizer requires lowercase, strip_punctuation, and strip_tags")
        super().__post_init__()

    def _fold(self, text: str) -> str:
        return unify_written_format(super()._fold(strip_thousands_separators(text)))
