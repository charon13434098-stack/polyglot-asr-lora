from polyglot_asr.metrics.hallucination import (
    detect_hallucination,
    detect_repetition_loop,
)


def test_detect_unigram_and_bigram_repetition_loops():
    has_loop, phrase, reps = detect_repetition_loop(["谢谢"] * 5)
    assert has_loop is True
    assert phrase == "谢谢"
    assert reps == 5

    tokens = ["ok", "thank", "you", "thank", "you", "thank", "you", "thank", "you"]
    has_loop2, phrase2, reps2 = detect_repetition_loop(tokens)
    assert has_loop2 is True
    assert phrase2 == "thank you"
    assert reps2 == 4


def test_detect_clean_utterance_no_hallucination():
    ref = ["我", "今", "天", "去", "office", "开", "会"]
    hyp = ["我", "今", "天", "去", "office", "开", "会"]
    res = detect_hallucination(hyp, ref, audio_duration_sec=2.5)
    assert res.is_hallucination is False
    assert res.has_repetition_loop is False
    assert res.has_length_blowup is False


def test_detect_length_blowup():
    ref = ["hello", "world"]
    hyp = [f"word{i}" for i in range(15)]
    res = detect_hallucination(hyp, ref, audio_duration_sec=2.0)
    assert res.is_hallucination is True
    assert res.has_length_blowup is True
    assert res.length_ratio == 7.5


def test_repetition_loop_overlapping_start():
    tokens = list("babb") + list("aba") * 4
    assert detect_repetition_loop(tokens) == (True, "a b a", 4)
