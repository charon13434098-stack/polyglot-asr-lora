"""Shared local-only edge inference and bounded, in-memory audio decoding."""

from __future__ import annotations

import io
import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from polyglot_asr.export.converter import verify_export

RATE = 16000
PRECISIONS = {
    "faster-whisper": ("int8", "int8_float16", "float16"),
    "mlx-whisper": ("float16", "4-bit"),
    "mock": ("mock",),
}


@dataclass(frozen=True)
class EdgeModel:
    backend: str
    precision: str
    path: str = ""

    def __post_init__(self):
        if self.precision not in PRECISIONS.get(self.backend, ()):
            raise ValueError(
                f"Unsupported backend or precision: {self.backend}/{self.precision}"
            )
        if self.backend != "mock" and not self.path:
            raise ValueError("Supply a local model directory")

    def verify(self):
        return (
            0
            if self.backend == "mock"
            else verify_export(self.path, self.backend, self.precision)
        )


def decoding_parameters(backend, language=None):
    if backend == "mock":
        return {}
    options = {"language": language, "temperature": 0.0}
    if backend == "faster-whisper":
        options["beam_size"] = 5
    return options


def load_transcriber(config: EdgeModel, device="auto", language=None):
    """Caller verifies files before starting the load clock."""
    if config.backend == "mock":

        def mock(samples):
            return (
                "今日は code review です"
                if config.path == "B"
                else "今天 code review です"
            )

        return mock

    options = decoding_parameters(config.backend, language)
    path = str(Path(config.path).resolve(strict=True))
    if config.backend == "faster-whisper":
        from faster_whisper import WhisperModel

        model = WhisperModel(
            path, device=device, compute_type=config.precision, local_files_only=True
        )

        if not (Path(path) / "preprocessor_config.json").is_file() and model.model.n_mels != 80:
            raise ValueError("Non-default mel dimensions require preprocessor_config.json")

        def transcribe(samples):
            segments, _ = model.transcribe(samples, **options)
            return " ".join(s.text.strip() for s in segments).strip()

        return transcribe

    import mlx.core as mx
    from mlx_whisper.transcribe import ModelHolder, transcribe

    # The package caches one model. Retain both handles for alternating A/B requests.
    model = ModelHolder.get_model(path, mx.float16)

    def mlx_transcribe(samples):
        ModelHolder.model, ModelHolder.model_path = model, path
        result = transcribe(samples, path_or_hf_repo=path, verbose=None, **options)
        return result["text"].strip()

    return mlx_transcribe


def _decode_av(data, limit):
    try:
        import av
    except ImportError as exc:
        raise ValueError("Install av for compressed audio or upload PCM16 WAV") from exc
    chunks = []
    length = 0
    try:
        with av.open(
            io.BytesIO(data),
            options={
                "protocol_whitelist": "pipe",
                "format_whitelist": "mov,mp3,flac,wav",
            },
        ) as stream:
            resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
            for frame in stream.decode(audio=0):
                for converted in resampler.resample(frame):
                    length += converted.samples
                    if length > limit:
                        raise ValueError("Audio exceeds duration limit")
                    chunks.append(converted.to_ndarray().ravel())
            chunks.extend(f.to_ndarray().ravel() for f in resampler.resample(None))
    except (av.error.FFmpegError, IndexError) as exc:
        raise ValueError("Invalid or unsupported audio") from exc
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


def _resample_pcm(samples: np.ndarray, rate: int) -> np.ndarray:
    """Rational polyphase resampling with a Blackman-windowed sinc per phase."""
    divisor = math.gcd(rate, RATE)
    up, down = RATE // divisor, rate // divisor
    size = round(len(samples) * up / down)
    output = np.empty(size, dtype=np.float32)
    if not size:
        return output
    # Leave a transition band below the lower Nyquist frequency. Limit the
    # filter to the available signal for short clips or extreme WAV rates.
    scale = min(1.0, up / down)
    radius = min(len(samples), math.ceil(24 / scale))
    offsets = np.arange(-radius, radius + 1)
    window = np.blackman(len(offsets))
    padded = np.pad(samples, radius)
    frames = np.lib.stride_tricks.sliding_window_view(padded, len(offsets))
    for phase in range(min(up, size)):
        start, fraction = divmod(phase * down, up)
        kernel = window * np.sinc(0.94 * scale * (offsets - fraction / up))
        kernel /= kernel.sum()
        dest = output[phase::up]
        dest[:] = np.einsum("ij,j->i", frames[start::down][: len(dest)], kernel)
    return output


def decode_audio(data: bytes, max_seconds=1800) -> np.ndarray:
    """Return contiguous mono float32 at 16 kHz. PCM16 WAV needs only NumPy."""
    limit = max_seconds * RATE
    samples = None
    if data.startswith(b"RIFF"):
        try:
            with wave.open(io.BytesIO(data)) as wav:
                channels, width, rate, n = wav.getparams()[:4]
                if rate <= 0 or n > rate * max_seconds:
                    raise ValueError("Invalid sample rate or duration")
                if width == 2:
                    pcm = np.frombuffer(wav.readframes(n), dtype="<i2")
                    if pcm.size != channels * n:
                        raise ValueError("Truncated WAV")
        except RuntimeError as exc:
            raise ValueError("Invalid WAV chunk structure") from exc
        except (wave.Error, EOFError):
            pass
        else:
            if width == 2:
                samples = (
                    pcm.reshape(n, channels).mean(axis=1, dtype=np.float32) / 32768.0
                )
                if rate != RATE and n:
                    samples = _resample_pcm(samples, rate)
    if samples is None:
        samples = _decode_av(data, limit)
    if not 0 < samples.size <= limit or not np.isfinite(samples).all():
        raise ValueError("Missing, invalid or overlong audio")
    return samples
