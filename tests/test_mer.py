import random

import pytest

from polyglot_asr.metrics.mer import (
    DEFAULT_NUM_BOOTSTRAP,
    compute_cer,
    compute_mer,
    compute_script_breakdown,
    compute_wer,
    evaluate_predictions,
    paired_bootstrap_from_counts,
    paired_bootstrap_mer_test,
    tokenize_mixed,
)
from polyglot_asr.metrics.normalizer import TextNormalizer


def test_tokenize_mixed_zh_en_and_ja_en():
    norm = TextNormalizer(convert_t2s=False)
    assert tokenize_mixed("我喜欢 Python 和 unit test！", norm) == [
        "我",
        "喜",
        "欢",
        "python",
        "和",
        "unit",
        "test",
    ]
    assert tokenize_mixed("昨日からremote workをしていてconvenientです。", norm) == [
        "昨",
        "日",
        "か",
        "ら",
        "remote",
        "work",
        "を",
        "し",
        "て",
        "い",
        "て",
        "convenient",
        "で",
        "す",
    ]


def test_compute_mer_exact_match_and_substitutions():
    norm = TextNormalizer(convert_t2s=False)
    ref = ["我刚才做了个 refactor 非常 nice"]
    # Tokens: 我 刚 才 做 了 个 refactor 非 常 nice -> 10 tokens
    assert compute_mer(ref, ref, norm) == 0.0
    hyp = ["我刚才做了个 refactoring 非常 nice"]
    # 1 substitution out of 10 tokens -> MER = 0.10
    assert compute_mer(ref, hyp, norm) == pytest.approx(0.10)


def test_compute_mer_is_corpus_micro_averaged():
    norm = TextNormalizer(convert_t2s=False)
    # Sample 1: 2 tokens, 1 error (50%); Sample 2: 10 tokens, 0 errors (0%)
    # Corpus MER must be 1 / 12 = 0.0833... (NOT macro-average of 0.50 and 0.00 = 0.25)
    refs = ["你好", "今天我们测试 code switching 效果"]
    hyps = ["你坏", "今天我们测试 code switching 效果"]
    assert compute_mer(refs, hyps, norm) == pytest.approx(1.0 / 12.0)


def test_compute_cer_and_wer():
    norm = TextNormalizer(convert_t2s=False)
    assert compute_cer(["你好世界"], ["你好是界"], norm) == pytest.approx(0.25)
    assert compute_wer(["hello world from tokyo"], ["hello word from tokyo"], norm) == pytest.approx(0.25)


def test_evaluate_predictions_rtf_and_worst_samples():
    norm = TextNormalizer(convert_t2s=False)
    refs = ["测试 nice", "今天 remote work 很好"]
    hyps = ["测试 nice", "今天 remote working 很坏 很坏 很坏 很坏"]
    res = evaluate_predictions(
        refs,
        hyps,
        durations_sec=[2.0, 3.0],
        total_inference_sec=0.5,
        normalizer=norm,
    )
    assert res.rtf == pytest.approx(0.1)
    assert res.num_samples == 2
    assert res.repetition_loop_rate == pytest.approx(0.5)
    assert res.worst_samples[0]["index"] == 1
    assert res.cjk_cer is not None and res.latin_wer is not None


def test_script_breakdown_separates_cjk_and_english_errors():
    norm = TextNormalizer(convert_t2s=False)
    # CJK tokens: 我 喜 欢 和 -> 4 chars, 0 errors -> cjk_cer = 0.0
    # Latin tokens: python unit test -> 3 words, 1 sub (pythons) -> latin_wer = 1/3
    refs = ["我喜欢 Python 和 unit test"]
    hyps = ["我喜欢 Pythons 和 unit test"]
    br = compute_script_breakdown(refs, hyps, norm)
    assert br["cjk_cer"] == pytest.approx(0.0)
    assert br["cjk_ref_tokens"] == 4
    assert br["latin_wer"] == pytest.approx(1.0 / 3.0)
    assert br["latin_ref_tokens"] == 3


def test_paired_bootstrap_detects_significant_improvement_and_null_case():
    norm = TextNormalizer(convert_t2s=False)
    refs = ["我刚才做了个 refactor 非常 nice"] * 30
    hyps_bad = ["我刚才做了个 瑞法特 非常 奈斯"] * 30
    hyps_good = ["我刚才做了个 refactor 非常 nice"] * 30

    sig = paired_bootstrap_mer_test(refs, hyps_bad, hyps_good, num_bootstrap=500, seed=42, normalizer=norm)
    assert sig.diff_b_minus_a < 0.0
    assert sig.relative_reduction_pct == pytest.approx(100.0)
    assert sig.p_value < 0.05
    assert sig.significant is True

    same = paired_bootstrap_mer_test(refs, hyps_good, hyps_good, num_bootstrap=200, seed=42, normalizer=norm)
    assert same.diff_b_minus_a == 0.0
    assert same.significant is False
    assert same.p_value == 1.0


def test_bootstrap_p_value_uses_plus_one_correction():
    """p = min(1, 2 * (k + 1) / (B + 1)), so a finite simulation never reports zero."""
    worse = [(3, 10)] * 40
    better = [(1, 10)] * 40
    for draws in (99, 5000):
        res = paired_bootstrap_from_counts(worse, better, num_bootstrap=draws)
        assert res.zero_crossing_draws == 0
        assert res.p_value == pytest.approx(2 / (draws + 1))
    assert res.to_dict()["p_value"] == 0.0004
    assert "mc_upper95_p" not in res.to_dict()

    mixed_a = [(i % 4, 10) for i in range(60)]
    mixed_b = [((i * 7) % 5, 10) for i in range(60)]
    res = paired_bootstrap_from_counts(mixed_a, mixed_b, num_bootstrap=400)
    k, valid = res.zero_crossing_draws, res.valid_bootstrap_draws
    assert k > 0
    assert res.p_value == pytest.approx(min(1.0, 2 * (k + 1) / (valid + 1)))


@pytest.mark.parametrize(("n_utt", "draws"), [(1, 7), (2, 40), (33, 120), (350, 60)])
def test_vectorised_bootstrap_matches_sequential_resampling(n_utt, draws):
    """The vectorised sampler must reproduce random.Random(seed).randrange draw for draw."""
    source = random.Random(n_utt)
    counts_a = [(source.randint(0, 9), source.randint(1, 12)) for _ in range(n_utt)]
    counts_b = [(source.randint(0, 9), units) for _, units in counts_a]

    rng = random.Random(42)
    diffs = []
    for _ in range(draws):
        picks = [rng.randrange(n_utt) for _ in range(n_utt)]
        delta = sum(counts_b[i][0] - counts_a[i][0] for i in picks)
        diffs.append(delta / sum(counts_a[i][1] for i in picks))
    diffs.sort()

    res = paired_bootstrap_from_counts(counts_a, counts_b, num_bootstrap=draws, seed=42)
    assert res.ci95_low == diffs[int(0.025 * draws)]
    assert res.ci95_high == diffs[min(int(0.975 * draws), draws - 1)]
    assert res.zero_crossing_draws == min(sum(d >= 0 for d in diffs), sum(d <= 0 for d in diffs))


def test_default_number_of_resamples_matches_published_audit():
    assert DEFAULT_NUM_BOOTSTRAP == 5000
    res = paired_bootstrap_from_counts([(1, 4), (2, 5)], [(1, 4), (1, 5)])
    assert res.num_bootstrap == 5000
