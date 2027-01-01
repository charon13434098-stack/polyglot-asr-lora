import sys

import pytest

from polyglot_asr.metrics.mer import utterance_metric_counts
from polyglot_asr.metrics.normalizer import (
    FormatNeutralNormalizer,
    TextNormalizer,
    count_unk_markers,
    strip_unk_markers,
)
from polyglot_asr.metrics.numerals import parse_cjk_number


def test_normalizer_nfkc_and_punctuation():
    norm = TextNormalizer(convert_t2s=False)
    raw = "我刚才做了个 Ｒｅｆａｃｔｏｒ，don't worry！[noise] <|zh|>"
    assert norm(raw) == "我刚才做了个 refactor don't worry"


def test_normalizer_japanese_halfwidth_katakana_and_quotes():
    norm = TextNormalizer(convert_t2s=False)
    raw = "「ﾃｽﾄ」の Remote Work は convenient です。"
    assert norm(raw) == "テスト の remote work は convenient です"


def test_normalizer_lone_apostrophes_removed():
    norm = TextNormalizer(convert_t2s=False)
    assert norm("'hello' it's fine'") == "hello it's fine"


def test_normalizer_preserves_japanese_iteration_mark():
    norm = TextNormalizer(convert_t2s=False)
    assert norm("時々、人々が行く。") == "時々 人々が行く"
    assert norm("時々") != norm("時")


def test_strict_view_does_not_unify_formats_and_keeps_curly_apostrophe_behaviour():
    strict = TextNormalizer()
    assert strict("二零一一年") == "二零一一年"
    assert strict("20%") == "20"
    assert strict("2.4GHz") == "2 4ghz"
    # Documented quirk that published strict scores depend on.
    assert strict("don’t") == "don t"
    assert strict("don't") == "don't"


def test_missing_opencc_is_an_error_instead_of_a_silent_score_change(monkeypatch):
    monkeypatch.setitem(sys.modules, "opencc", None)
    with pytest.raises(ImportError, match="opencc-python-reimplemented"):
        TextNormalizer()
    with pytest.raises(ImportError, match="opencc-python-reimplemented"):
        FormatNeutralNormalizer()
    assert TextNormalizer(convert_t2s=False).opencc_active is False


def test_unk_markers_are_counted_and_removed_from_labels():
    assert count_unk_markers("我[UNK]觉得 <unk> ok <|unk|>") == 3
    assert count_unk_markers("") == 0
    assert strip_unk_markers("我 [UNK] 觉得 ok") == "我 觉得 ok"
    assert strip_unk_markers("没有标记") == "没有标记"


@pytest.mark.parametrize(
    "variants",
    [
        # Chinese years, integers, large units, and the colloquial last-digit shorthand
        ["在二零一一年", "在2011年", "在两千零一十一年", "在二〇一一年", "在 2011 年", "在 二 零 一 一 年"],
        ["约一千五百万人", "约1500万人", "约15,000,000人", "约1500 萬人"],
        ["一点五亿美元", "1.5亿美元", "150,000,000美元"],
        ["三万五千人", "35,000人", "3万5000人", "3.5万人"],
        ["三百五块", "350块", "三百五十块"],
        ["三百零五个", "305个"],
        ["一万零五十米", "10,050米"],
        ["三万亿元", "3万亿元"],
        ["第十五届", "第15届"],
        ["十分钟后", "10分钟后"],
        ["两个人", "2个人"],
        # Chinese percentages, fractions, clock times, decimals
        ["百分之二十的人", "20%的人", "２０％的人"],
        ["增长百分之三点五", "增长3.5%"],
        ["百分之百确定", "100%确定", "百分百确定"],
        ["三分之一的人", "1/3的人"],
        ["上午八点三十分", "上午8:30", "上午八点半", "上午08:30"],
        ["上午八点", "上午8:00"],
        ["二点四千兆赫", "2.4千兆赫"],
        # Japanese
        ["二十パーセントです", "20%です"],
        ["千九百九十八年に", "1998年に"],
        ["十二月に", "12月に"],
        ["1億2千万人が", "一億二千万人が", "120,000,000人が"],
        ["五時十分に", "5:10に"],
        # English cardinals, years, ordinals, decades, decimals, percentages
        ["twenty five percent", "25%", "25 per cent", "twenty-five percent"],
        ["in nineteen ninety eight", "in 1998"],
        ["in two thousand eleven", "in two thousand and eleven", "in twenty eleven", "in 2011"],
        ["nineteen oh five", "1905"],
        ["the nineteen nineties", "the 1990s", "the 1990's"],
        ["the fifteenth century", "the 15th century"],
        ["the twenty-first century", "the 21st century"],
        ["two point five million", "2.5 million", "2,500,000"],
        ["three point one four.", "3.14."],
        ["four hundred and twenty", "420"],
        ["a hundred people", "100 people", "one hundred people"],
        ["five hundred thousand", "500,000"],
        ["eight oh two point one one n", "802.11n"],
        # English abbreviations, units written with or without a space, apostrophes
        ["the U.S. Navy", "the US Navy"],
        ["at 8:30 p.m.", "at 8:30 PM", "at eight thirty pm", "at 8 30 p m"],
        ["COVID-19", "covid19", "covid nineteen"],
        ["Dr. Smith", "Doctor Smith"],
        ["don’t", "don't"],
        ["2.4GHz", "2.4 GHz", "two point four ghz"],
        ["O.K.", "okay", "ok"],
        # Latin words inside Chinese text
        ["我有twenty five个ticket", "我有25个ticket"],
    ],
)
def test_format_neutral_view_unifies_written_variants(variants):
    norm = FormatNeutralNormalizer()
    assert len({norm(v) for v in variants}) == 1, [norm(v) for v in variants]


@pytest.mark.parametrize(
    "text",
    ["百万富翁", "千万不要", "十分重要", "五六十个", "几十万人", "数百万", "上百人", "万一", "千兆赫", "hundreds of thousands"],
)
def test_format_neutral_view_keeps_approximate_and_idiomatic_expressions(text):
    assert FormatNeutralNormalizer()(text) == text


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("二十个", "二十五个"),
        ("在2011年", "在2012年"),
        # Strict scoring drops this punctuation; here losing it is a visible error.
        ("2.4GHz的频率", "24GHz的频率"),
        ("20%的人", "20的人"),
        ("一百，二百", "一百二百"),
        ("fifteen people", "fifty people"),
        ("the first", "the one"),
    ],
)
def test_format_neutral_view_does_not_hide_different_content(left, right):
    norm = FormatNeutralNormalizer()
    assert norm(left) != norm(right)


def test_latin_gloss_is_removed_from_cjk_text_only():
    norm = FormatNeutralNormalizer()
    assert norm("麦加（Mecca）北部") == norm("麦加北部")
    assert norm("三宅(Miyake)さん") == norm("三宅さん")
    assert norm("发生在（约四百年前）") == "发生在 约400年前"
    assert norm("the plan (see below) works") == "the plan see below works"


def test_format_neutral_view_is_stable_and_requires_strict_options():
    norm = FormatNeutralNormalizer()
    for text in ("在二零一一年增长3.5%", "at 8:30 p.m. on the twenty-first", "1億2千万人が5:10に"):
        assert norm(norm(text)) == norm(text)
    with pytest.raises(ValueError, match="strip_punctuation"):
        FormatNeutralNormalizer(strip_punctuation=False)


def test_format_neutral_view_works_with_every_metric():
    strict, neutral = TextNormalizer(), FormatNeutralNormalizer()
    assert utterance_metric_counts("在2011年", "在二零一一年", "cer", strict)[0] > 0
    for metric in ("mer", "cer", "wer"):
        errors, units = utterance_metric_counts("在2011年", "在二零一一年", metric, neutral)
        assert errors == 0
        assert units > 0


@pytest.mark.parametrize(
    ("span", "japanese", "expected"),
    [
        ("二零一一", False, "2011"),
        ("十", False, "10"),
        ("一百二十三", False, "123"),
        ("一百二", False, "120"),
        ("一百二", True, "102"),
        ("百二十", True, "120"),
        ("百二十", False, None),
        ("五六十", False, None),
        ("十十", False, None),
        ("一万一千一百一十一", False, "11111"),
        ("一百万亿", False, "100000000000000"),
        ("1.23万", False, "12300"),
        ("1.23456万", False, "12345.6"),
        ("年", False, None),
    ],
)
def test_parse_cjk_number(span, japanese, expected):
    assert parse_cjk_number(span, japanese=japanese) == expected
