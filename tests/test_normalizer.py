from polyglot_asr.metrics.normalizer import TextNormalizer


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
