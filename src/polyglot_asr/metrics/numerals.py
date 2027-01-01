"""Deterministic number and abbreviation unification for format-neutral ASR scoring.

ASR systems may write the same spoken number as ``二零一一`` or ``2011``, ``百分之二十`` or
``20%``, ``twenty five`` or ``25``. These helpers rewrite such variants to one canonical form.
They use only the standard library, never look at the other side of a comparison, and leave
anything that is not a well-formed numeral untouched.

Callers pass text that is already NFKC-folded and lower-cased
(see ``FormatNeutralNormalizer`` in :mod:`polyglot_asr.metrics.normalizer`).
"""

from __future__ import annotations

import re
from decimal import Decimal

_CJK = r"\u3005\u3007\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff"
_KANA_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
_HAN_OR_KANA_RE = re.compile(rf"[{_CJK}]")
_CJK_GAP_RE = re.compile(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])")
_CJK_PAIR_RE = re.compile(rf"(?<=[{_CJK}])(?=[{_CJK}])")
_DIGIT_GAP_RE = re.compile(rf"(?<=\d)\s+(?=[{_CJK}])|(?<=[{_CJK}])\s+(?=\d)")

# --------------------------------------------------------------------------------------------
# CJK numerals
# --------------------------------------------------------------------------------------------
_CJK_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}  # fmt: skip
_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
# 兆 is 10^12 in Japanese but the SI prefix "mega" in mainland Chinese (千兆赫 = GHz), so it is
# only read as a numeral in Japanese text.
_BIG_UNITS = {"万": 10**4, "萬": 10**4, "亿": 10**8, "億": 10**8, "兆": 10**12}
_D = "".join(_CJK_DIGITS)
_S = "".join(_SMALL_UNITS)
_B = "".join(_BIG_UNITS)

# A run of numerals. The look-behind skips approximate quantities such as 几十 / 数百万 / 何千.
_CJK_NUMBER_RE = re.compile(rf"(?<![几幾数數何{_S}{_B}])(?:\d+(?:\.\d+)?(?=[{_S}{_B}])|[{_D}{_S}{_B}])(?:\d+(?:\.\d+)?|[{_D}{_S}{_B}])*")
_CJK_NUMBER_TOKEN_RE = re.compile(rf"\d+(?:\.\d+)?|[{_D}]+|[{_S}{_B}]")
# 三点五亿 / 3点5万: a spoken decimal is only merged when a large unit makes it unambiguous.
_CJK_SCALED_DECIMAL_RE = re.compile(rf"([{_D}十]+|\d+)[点點]([{_D}]+|\d+)(?=[{_B}])")
# Words in which 十 is not a quantity. 十分钟, 五点十分, and 二十字 remain numbers.
_CJK_NON_NUMERIC_RE = re.compile(rf"(?<![\d{_D}{_S}{_B}点點时時])(?:十全十美|十足|十字|十分(?![钟鐘之]))")
_CHINESE_SI_PREFIX_RE = re.compile(r"[百千]?兆")
_PLACEHOLDER_BASE = 0xE000  # private-use code points, restored before returning


def _format_decimal(value: Decimal) -> str:
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def _cjk_digits_to_arabic(run: str) -> str:
    return "".join(str(_CJK_DIGITS[ch]) for ch in run)


def parse_cjk_number(span: str, japanese: bool = False) -> str | None:
    """Convert one numeral span to Arabic digits, or return ``None`` if it is not well-formed.

    Supports digit strings (二零一一), positional numerals (两千零一十一), mixed forms
    (3万5000, 1.5亿), and the Chinese shorthand in which a bare last digit takes the next
    lower unit (三百五 = 350). Approximate forms such as 五六十 and a leading bare unit in
    Chinese (百万富翁, 千万不要) are rejected. Japanese allows a leading 百 or 千 (千九百).
    """
    tokens = _CJK_NUMBER_TOKEN_RE.findall(span)
    if not tokens or "".join(tokens) != span:
        return None
    if len(tokens) == 1:
        token = tokens[0]
        if token[0] in _CJK_DIGITS:
            return _cjk_digits_to_arabic(token)
        return "10" if token == "十" else None

    total = Decimal(0)
    section = Decimal(0)
    pending: Decimal | None = None
    last_small = 10**4
    last_big = 10**16
    previous_unit = 0
    zero_before_pending = False

    for position, token in enumerate(tokens):
        if token in _SMALL_UNITS:
            unit = _SMALL_UNITS[token]
            if unit >= last_small:
                return None
            if pending is None:
                # 十五 is regular; 百二十 and 千九百 are regular in Japanese only.
                if not (unit == 10 or japanese):
                    return None
                pending = Decimal(1)
            section += pending * unit
            pending, last_small, previous_unit = None, unit, unit
        elif token in _BIG_UNITS:
            unit = _BIG_UNITS[token]
            section += pending if pending is not None else 0
            if section == 0:
                # 3万亿 multiplies the value collected so far; any other bare unit is malformed.
                if unit == 10**8 and previous_unit == 10**4 and position and total:
                    total *= unit
                    previous_unit, last_big = unit, unit
                    continue
                return None
            if unit >= last_big:
                return None
            total += section * unit
            section, pending = Decimal(0), None
            last_small, last_big, previous_unit = 10**4, unit, unit
        else:
            if pending is not None:
                return None
            zero_before_pending = False
            if token[0] in _CJK_DIGITS:
                digits = token.lstrip("零〇")
                zero_before_pending = digits != token
                if len(digits) > 1:
                    return None
                if not digits:
                    continue
                pending = Decimal(_CJK_DIGITS[digits])
            else:
                pending = Decimal(token)
                if position and pending >= previous_unit:
                    return None

    if pending is not None:
        shorthand = (
            not japanese
            and previous_unit >= 100
            and not zero_before_pending
            and tokens[-1][0] in _CJK_DIGITS
        )
        section += pending * (previous_unit // 10 if shorthand else 1)
    return _format_decimal(total + section)


def _replace_cjk_numbers(text: str, japanese: bool) -> str:
    def repl(match: re.Match[str]) -> str:
        parsed = parse_cjk_number(match.group(0), japanese=japanese)
        return match.group(0) if parsed is None else parsed

    protected: list[str] = []

    def protect(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return chr(_PLACEHOLDER_BASE + len(protected) - 1)

    if not japanese:
        text = _CHINESE_SI_PREFIX_RE.sub(protect, text)
    text = _CJK_NON_NUMERIC_RE.sub(protect, text)
    text = _CJK_SCALED_DECIMAL_RE.sub(_merge_scaled_decimal, text)
    text = _CJK_NUMBER_RE.sub(repl, text)
    for index, original in enumerate(protected):
        text = text.replace(chr(_PLACEHOLDER_BASE + index), original)
    return text


def _merge_scaled_decimal(match: re.Match[str]) -> str:
    whole, fraction = match.group(1), match.group(2)
    whole_digits = whole if whole.isdecimal() else parse_cjk_number(whole)
    if whole_digits is None:
        return match.group(0)
    return f"{whole_digits}.{fraction if fraction.isdecimal() else _cjk_digits_to_arabic(fraction)}"


# --------------------------------------------------------------------------------------------
# English numerals
# --------------------------------------------------------------------------------------------
_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9,
}  # fmt: skip
_TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}  # fmt: skip
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}  # fmt: skip
_SCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
_ORDINAL_UNITS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9,
}  # fmt: skip
_ORDINAL_TEENS = {
    "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
    "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
}  # fmt: skip
_ORDINAL_TENS = {
    "twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50, "sixtieth": 60,
    "seventieth": 70, "eightieth": 80, "ninetieth": 90,
}  # fmt: skip
_ORDINAL_SCALES = {"hundredth": 100, "thousandth": 10**3, "millionth": 10**6, "billionth": 10**9}
_DECADES = {
    "twenties": 20, "thirties": 30, "forties": 40, "fifties": 50, "sixties": 60,
    "seventies": 70, "eighties": 80, "nineties": 90,
}  # fmt: skip

_ENGLISH_ABBREVIATIONS = {"doctor": "dr", "mister": "mr", "missus": "mrs", "versus": "vs", "okay": "ok"}
_DOTTED_INITIALISM_RE = re.compile(r"(?<![a-z0-9.])[a-z](?:\.[a-z])+\b\.?")
_SPACED_MERIDIEM_RE = re.compile(r"(?<=\d) ([ap]) m\b")
_ENGLISH_RUN_RE = re.compile(r"[a-z0-9']+(?:(?: +|-)[a-z0-9']+)*")
_LETTER_DIGIT_RE = re.compile(r"(?<=[a-z])(?=\d)")
_DIGIT_LETTER_RE = re.compile(r"(?<=\d)(?=[a-z])(?!(?:st|nd|rd|th|s)(?![a-z]))")


def _ordinal_suffix(value: int) -> str:
    if 10 <= value % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")


def _below_hundred(words: list[str], i: int) -> tuple[int, int, bool] | None:
    """Parse 0-99 at ``i``; return (value, next index, is_ordinal)."""
    word = words[i] if i < len(words) else ""
    if word in _TENS:
        following = words[i + 1] if i + 1 < len(words) else ""
        if _UNITS.get(following, 0):
            return _TENS[word] + _UNITS[following], i + 2, False
        if following in _ORDINAL_UNITS:
            return _TENS[word] + _ORDINAL_UNITS[following], i + 2, True
        return _TENS[word], i + 1, False
    for table, ordinal in (
        (_UNITS, False), (_TEENS, False), (_ORDINAL_UNITS, True), (_ORDINAL_TEENS, True), (_ORDINAL_TENS, True),
    ):  # fmt: skip
        if word in table:
            return table[word], i + 1, ordinal
    return None


def _year_or_decade(words: list[str], i: int) -> tuple[str, int] | None:
    """Parse pair readings such as nineteen ninety eight, twenty eleven, nineteen oh five."""
    century = _TEENS.get(words[i], _TENS.get(words[i], 0))
    if not 13 <= century <= 20 or i + 1 >= len(words):
        return None
    following = words[i + 1]
    if following in _DECADES:
        return f"{century}{_DECADES[following]}s", i + 2
    if following in {"oh", "o"}:
        unit = _UNITS.get(words[i + 2], 0) if i + 2 < len(words) else 0
        return (f"{century}0{unit}", i + 3) if unit else None
    if following in _TENS or following in _TEENS:
        value, end, ordinal = _below_hundred(words, i + 1) or (0, i, True)
        if not ordinal and not (end < len(words) and words[end] in {"hundred", *_SCALES}):
            return f"{century}{value}", end
    return None


def _cardinal(words: list[str], i: int) -> tuple[int, int, bool] | None:
    """Parse a cardinal or ordinal number phrase; return (value, next index, is_ordinal)."""
    total = 0
    last_scale = 10**15
    position = i
    consumed = False
    while position < len(words):
        start = position
        if consumed and words[start] == "and" and start + 1 < len(words):
            start += 1
        if words[start] == "a" and not consumed and start + 1 < len(words) and words[start + 1] in {"hundred", *_SCALES}:
            group: tuple[int, int, bool] | None = (1, start + 1, False)
        else:
            group = _below_hundred(words, start)
        if group is None:
            break
        value, end, ordinal = group
        if not ordinal and value and end < len(words) and words[end] in {"hundred", "hundredth"}:
            ordinal = words[end] == "hundredth"
            value, end = value * 100, end + 1
            if not ordinal:
                tail_start = end + 1 if end + 1 < len(words) and words[end] == "and" else end
                tail = _below_hundred(words, tail_start)
                if tail is not None and tail[0]:
                    value, end, ordinal = value + tail[0], tail[1], tail[2]
        scale_word = words[end] if end < len(words) else ""
        scale = 0 if ordinal else _SCALES.get(scale_word, _ORDINAL_SCALES.get(scale_word, 0))
        if scale >= 1000 and scale < last_scale and value:
            total += value * scale
            last_scale, position, consumed = scale, end + 1, True
            if scale_word in _ORDINAL_SCALES:
                return total, position, True
            continue
        if consumed and value >= last_scale:
            break
        return total + value, end, ordinal
    return (total, position, False) if consumed else None


def _scaled_arabic(words: list[str], i: int) -> tuple[str, int] | None:
    """Parse 5 million, 2 point 5 million, and 3 hundred written with Arabic digits."""
    if not words[i].isdecimal():
        return None
    value, end = Decimal(words[i]), i + 1
    if end + 1 < len(words) and words[end] == "point" and words[end + 1].isdecimal():
        value, end = Decimal(f"{words[i]}.{words[end + 1]}"), end + 2
    scale = {"hundred": 100, **_SCALES}.get(words[end], 0) if end < len(words) else 0
    return (_format_decimal(value * scale), end + 1) if scale else None


def _digit_sequence(words: list[str], i: int) -> tuple[str, int] | None:
    """Parse digit-by-digit readings of three or more digits, such as eight oh two."""
    digits = ""
    end = i
    while end < len(words) and (words[end] in _UNITS or (digits and words[end] in {"oh", "o"})):
        digits += str(_UNITS.get(words[end], 0))
        end += 1
    followed_by_scale = end < len(words) and words[end] in {"hundred", *_SCALES}
    return (digits, end) if len(digits) >= 3 and not followed_by_scale else None


def _english_number(words: list[str], i: int) -> tuple[str, int] | None:
    parsed = _scaled_arabic(words, i) or _year_or_decade(words, i)
    if parsed is not None:
        return parsed
    if words[i] in _DECADES:
        return f"{_DECADES[words[i]]}s", i + 1
    sequence = _digit_sequence(words, i)
    if sequence is not None:
        whole, end = sequence
    else:
        cardinal = _cardinal(words, i)
        if cardinal is None:
            return None
        value, end, ordinal = cardinal
        if ordinal:
            return f"{value}{_ordinal_suffix(value)}", end
        whole = str(value)
    if end < len(words) and words[end] == "point":
        fraction = ""
        cursor = end + 1
        while cursor < len(words) and (words[cursor] in _UNITS or words[cursor] in {"oh", "o"}):
            fraction += str(_UNITS.get(words[cursor], 0))
            cursor += 1
        if fraction:
            scale = _SCALES.get(words[cursor], 0) if cursor < len(words) else 0
            if scale:
                return _format_decimal(Decimal(f"{whole}.{fraction}") * scale), cursor + 1
            return f"{whole} point {fraction}", cursor
    return whole, end


def _rewrite_english_run(match: re.Match[str]) -> str:
    words = [w for w in re.split(r"[ -]+", match.group(0)) if w]
    out: list[str] = []
    i = 0
    while i < len(words):
        parsed = _english_number(words, i)
        if parsed is not None:
            text, i = parsed
            out.append(text)
            continue
        out.append(_ENGLISH_ABBREVIATIONS.get(words[i], words[i]))
        i += 1
    return " ".join(out)


def _unify_english(text: str) -> str:
    text = text.replace("ph.d", "phd")
    text = _DOTTED_INITIALISM_RE.sub(lambda m: m.group(0).replace(".", ""), text)
    text = re.sub(r"(?<=\d)'s\b", "s", text)
    text = _LETTER_DIGIT_RE.sub(" ", text)
    text = _DIGIT_LETTER_RE.sub(" ", text)
    text = re.sub(r"\bper cent\b", "percent", text)
    text = _ENGLISH_RUN_RE.sub(_rewrite_english_run, text)
    return _SPACED_MERIDIEM_RE.sub(r" \1m", text)


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------
LATIN_GLOSS_RE = re.compile(r"[(（][^()（）]*[a-z][^()（）]*[)）]", re.IGNORECASE)
_THOUSANDS_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d,]*\d)")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_TIME_RE = re.compile(r"(?<![\d:])([01]?\d|2[0-4]):([0-5]\d)(?![\d:]|\.\d)")
_FRACTION_RE = re.compile(r"(?<![\d/])(\d{1,3})/(\d{1,3})(?![\d/])")
_DECIMAL_RE = re.compile(r"(?<!\d)(?<!\d\.)(\d+)\.(\d+)(?!\d|\.\d)")


def strip_thousands_separators(text: str) -> str:
    """Join digit groups such as 1,000,000.

    Call this before NFKC folding: a full-width comma between numbers separates list items.
    """
    return _THOUSANDS_RE.sub(lambda m: m.group(0).replace(",", ""), text)


def join_cjk_spacing(text: str) -> str:
    """Undo character-level spacing (二 零 一 一 年) and digit padding (400 万).

    Spaces between CJK characters are only removed when they outnumber unspaced pairs, because a
    single space in ordinary text usually stands for punctuation. Spacing next to CJK characters
    never affects CER or MER directly; this step exists so that numerals are read as a whole.
    """
    if len(_CJK_GAP_RE.findall(text)) > len(_CJK_PAIR_RE.findall(text)):
        text = _CJK_GAP_RE.sub("", text)
    return _DIGIT_GAP_RE.sub("", text)


def strip_latin_gloss(text: str) -> str:
    """Drop parenthesised glosses containing Latin letters from text that contains CJK."""
    return LATIN_GLOSS_RE.sub("", text) if _HAN_OR_KANA_RE.search(text) else text


def unify_written_format(text: str) -> str:
    """Rewrite number, date, time, percentage, and abbreviation variants to one form."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = strip_latin_gloss(text)

    if not _HAN_OR_KANA_RE.search(text):
        text = _PERCENT_RE.sub(r"\1 percent ", text).replace("&", " and ")
        text = _DECIMAL_RE.sub(r"\1 point \2", text)
        return _unify_english(text)

    text = join_cjk_spacing(text)
    japanese = _KANA_RE.search(text) is not None
    hour = "时" if japanese else "点"

    def clock(match: re.Match[str]) -> str:
        minutes = "" if match.group(2) == "00" else f"{match.group(2)}分"
        return f"{int(match.group(1))}{hour}{minutes}"

    text = _PERCENT_RE.sub(r"\1パーセント" if japanese else r"百分之\1", text)
    text = re.sub(r"百分之百|百分百", "百分之100", text)
    text = _TIME_RE.sub(clock, text)
    text = _replace_cjk_numbers(text, japanese=japanese)
    text = re.sub(r"(?<=\d)([点點时時])半", r"\g<1>30分", text)
    text = _FRACTION_RE.sub(r"\2分之\1", text)
    text = _DECIMAL_RE.sub(r"\1点\2", text)
    return _unify_english(text)
