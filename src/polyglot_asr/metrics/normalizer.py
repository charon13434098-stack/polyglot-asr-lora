"""Multilingual text normalizer tailored for ZH / JA / EN code-switching ASR."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Punctuation & symbols to strip while keeping apostrophes inside English contractions
# and Japanese kanji iteration mark `々` (U+3005).
_PUNCT_RE = re.compile(
    r"[\u3000-\u3004\u3006-\u303f\uff00-\uffef\u2000-\u206f"
    r"!\"#$%&()*+,\-./:;<=>?@\[\\\]^_`{|}~・…—–―「」『』【】《》〈〉（）［］｛｝、。，．！？：；～]+"
)
# Lone apostrophes not flanked by ASCII letters (e.g., 'hello' -> hello, don't -> don't)
_LONE_APOS_RE = re.compile(r"(?<![A-Za-z])'|'(?![A-Za-z])")
_WHITESPACE_RE = re.compile(r"\s+")
# Common ASR special / non-speech tags like [noise], <unk>, <|zh|>, (laughs)
_TAG_RE = re.compile(r"<\|[^|]+\|>|<[^>]+>|\[[^\]]+\]")


@dataclass
class TextNormalizer:
    """Normalizes CJK + Latin ASR transcripts consistently across models and datasets."""

    convert_t2s: bool = True
    lowercase: bool = True
    strip_punctuation: bool = True
    strip_tags: bool = True

    def __post_init__(self) -> None:
        self._cc = None
        if self.convert_t2s:
            try:
                from opencc import OpenCC  # type: ignore

                self._cc = OpenCC("t2s")
            except ImportError:
                self._cc = None

    @property
    def opencc_active(self) -> bool:
        return self._cc is not None

    def __call__(self, text: str) -> str:
        if not text:
            return ""

        out = text
        if self.strip_tags:
            out = _TAG_RE.sub(" ", out)

        # NFKC normalizes full-width Latin/digits and half-width Katakana
        out = unicodedata.normalize("NFKC", out)

        if self._cc is not None:
            out = self._cc.convert(out)

        if self.lowercase:
            out = out.lower()

        if self.strip_punctuation:
            out = _PUNCT_RE.sub(" ", out)
            out = _LONE_APOS_RE.sub(" ", out)

        out = _WHITESPACE_RE.sub(" ", out).strip()
        return out
