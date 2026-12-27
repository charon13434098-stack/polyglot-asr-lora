import io
import json
import select
import struct
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from unittest.mock import MagicMock

import numpy as np
import pytest

from polyglot_asr.cli import main
from polyglot_asr.demo import live_transcribe as live
from polyglot_asr.export.runtime import RATE, EdgeModel, decode_audio


def pcm(seconds=0.5, channels=1, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setparams((channels, 2, rate, 0, "NONE", ""))
        f.writeframes(bytes(int(rate * seconds) * 2 * channels))
    return buffer.getvalue()


def test_chunk_silence_and_hard_limit():
    samples = np.ones(2500)
    samples[800:900] = 0
    chunks = live.chunk_audio_samples(samples, 1000, max_seconds=1, search_seconds=0.4)
    assert 800 < len(chunks[0]) < 900
    assert len(chunks[1]) == 1000
    np.testing.assert_array_equal(np.concatenate(chunks), samples)
    assert live.chunk_audio_samples([]) == []
    assert len(live.chunk_audio_samples([1], 1, 1)) == 1
    with pytest.raises(ValueError):
        live.chunk_audio_samples(samples, 0)
    with pytest.raises(ValueError):
        live.chunk_audio_samples(np.zeros((2, 3)))


def test_pcm_decode_limit():
    samples = decode_audio(pcm(channels=2, rate=8000))
    assert samples.shape == (RATE // 2,) and samples.dtype == np.float32
    with pytest.raises(ValueError):
        decode_audio(pcm(2), max_seconds=1)
    with pytest.raises(ValueError):
        decode_audio(pcm()[:-2])


@pytest.fixture
def request_demo():
    models = [EdgeModel("mock", "mock", name) for name in ("A", "B")]
    with live.make_server(models, port=0) as server:
        worker = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        worker.start()

        def request(path, body=None, **headers):
            conn = HTTPConnection(*server.server_address, timeout=3)
            try:
                conn.request("GET" if body is None else "POST", path, body, headers)
                response = conn.getresponse()
                raw = response.read().decode()
                return response.status, raw if path == "/" else json.loads(raw)
            finally:
                conn.close()

        try:
            request.address = server.server_address
            yield request
        finally:
            server.shutdown()
            worker.join()


def test_live_page_and_transcribe(request_demo):
    code, html = request_demo("/")
    assert (
        code == 200
        and "getUserMedia" in html
        and "AudioContext" in html
        and "audio/wav" in html
    )
    assert "A / B" in html and "synthetic" in html
    assert request_demo("/health") == (200, {"ok": True, "models": 2})
    code, body = request_demo("/transcribe", pcm())
    assert code == 200 and body["duration_s"] == 0.5
    a, b = body["results"]
    assert a["text"] != b["text"] and a["rtf"] == 2 * a["latency_s"]
    assert {t["script"] for t in a["tokens"]} == {"latin", "cjk"}
    assert (a["cjk"], a["latin"], a["switches"]) == (4, 2, 2)
    assert request_demo("/transcribe", pcm(29))[1]["chunks"] == 2


def test_live_errors(request_demo):
    assert request_demo("/missing")[0] == 404
    assert request_demo("/missing", b"x")[0] == 404
    assert request_demo("/transcribe", b"")[0] == 400
    assert request_demo("/transcribe", b"invalid")[0] == 400
    assert request_demo("/transcribe", b"x", Origin="null")[0] == 403
    assert (
        request_demo(
            "/transcribe", b"x", **{"Content-Length": str(live.MAX_BYTES + 1)}
        )[0]
        == 413
    )


def test_live_cli(monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(live, "make_server", factory)
    main(["live", "--mock", "--model-b", "B", "--port", "9898"])
    models, port, _, _ = factory.call_args.args
    assert len(models) == 2 and port == 9898
    factory.return_value.__enter__.return_value.serve_forever.assert_called_once()


def test_downsampling_blocks_alias_and_keeps_passband():
    rate = 48000
    t = np.arange(rate) / rate
    signal = np.sin(2 * np.pi * 12000 * t) + np.sin(2 * np.pi * 1000 * t)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(np.rint(signal * 16000).astype("<i2").tobytes())
    samples = decode_audio(buffer.getvalue())
    assert samples.shape == (RATE,) and samples.dtype == np.float32
    spectrum = np.abs(np.fft.rfft(samples)) * 2 / RATE
    assert spectrum[1000] == pytest.approx(16000 / 32768, rel=0.001)
    assert spectrum[4000] < spectrum[1000] * 0.001  # at least 60 dB


def test_invalid_wav_chunk_is_json_400(request_demo):
    bad = b"RIFF" + struct.pack("<I", 12) + b"WAVEJUNK" + struct.pack("<I", 1000)
    with pytest.raises(ValueError, match="Invalid WAV"):
        decode_audio(bad)
    status, body = request_demo("/transcribe", bad)
    assert status == 400 and "Invalid WAV" in body["error"]


def test_live_concurrent_health_and_serial_inference(monkeypatch, request_demo):
    entered, release, second_decoded = (threading.Event() for _ in range(3))
    calls = []

    def predict(*args):
        calls.append("inference")
        entered.set()
        assert release.wait(5)
        return {"ok": True}

    def decode(*args, **kwargs):
        if entered.is_set():
            second_decoded.set()
        return decode_audio(*args, **kwargs)

    monkeypatch.setattr(live, "transcribe_clip", predict)
    monkeypatch.setattr(live, "decode_audio", decode)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(request_demo, "/transcribe", pcm())
        try:
            assert entered.wait(2)
            second = pool.submit(request_demo, "/transcribe", pcm())
            assert second_decoded.wait(2)
            assert request_demo("/health")[0] == request_demo("/")[0] == 200
            assert len(calls) == 1
        finally:
            release.set()
        assert first.result()[0] == second.result()[0] == 200
    assert len(calls) == 2


def test_live_trickle_upload_has_absolute_deadline(monkeypatch, request_demo):
    monkeypatch.setattr(live, "READ_TIMEOUT", 0.3)
    conn = HTTPConnection(*request_demo.address, timeout=2)
    try:
        conn.request("POST", "/transcribe", b"x", {"Content-Length": "100"})
        assert request_demo("/health")[0] == 200
        start = time.monotonic()
        while not select.select([conn.sock], [], [], 0.05)[0]:
            assert time.monotonic() - start < 1
            conn.send(b"x")
        response = conn.getresponse()
        assert time.monotonic() - start < 1
        assert response.status == 400 and "error" in json.loads(response.read())
    finally:
        conn.close()


def test_api_and_legacy_route_share_model_thread(monkeypatch, request):
    workers = []

    def load(*args):
        owner = threading.current_thread()
        workers.append(owner)

        def predict(samples):
            assert threading.current_thread() is owner
            return "今天 code review"

        return predict

    monkeypatch.setattr(live, "load_transcriber", load)
    demo = request.getfixturevalue("request_demo")
    assert len(workers) == 2 and workers[0] is workers[1]
    for route in ("/api/transcribe", "/transcribe"):
        status, data = demo(route, pcm())
        assert status == 200 and data["results"][0]["switches"] == 1
    assert demo("/api/transcribe", pcm(), Origin="null")[0] == 403
