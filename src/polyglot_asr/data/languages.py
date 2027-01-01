"""Spoken language of a training utterance, from its source dataset and transcript script."""

from __future__ import annotations

from polyglot_asr.metrics.mer import split_tokens_by_script, tokenize_mixed

# `<name>_spaced` entries hold the same audio as `<name>` with another label column.
SPACED_SUFFIX = "_spaced"

_SOURCE_LANGUAGE = {
    "ascend": "zh",
    "switchlingua_zho": "zh",
    "fleurs_zh": "zh",
    "switchlingua_jpn": "ja",
    "fleurs_ja": "ja",
    "fleurs_en": "en",
}
_CODE_SWITCH_SOURCES = frozenset({"ascend", "switchlingua_zho", "switchlingua_jpn"})


def utterance_language(source: str, text: str) -> str:
    """Return ``zh``, ``ja``, or ``en`` for one utterance.

    A code-switching corpus keeps its matrix language, except that an utterance with Latin letters
    and no CJK at all is English.
    """
    name = source.removesuffix(SPACED_SUFFIX)
    if name not in _SOURCE_LANGUAGE:
        raise ValueError(
            f"No language is defined for dataset '{source}'. Add it to {__name__}._SOURCE_LANGUAGE."
        )
    if name in _CODE_SWITCH_SOURCES:
        cjk, latin = split_tokens_by_script(tokenize_mixed(text))
        if not cjk and any(char.isalpha() for token in latin for char in token):
            return "en"
    return _SOURCE_LANGUAGE[name]
