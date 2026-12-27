import json
import runpy
import shlex
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from polyglot_asr.cli import build_parser, main
from polyglot_asr.export import benchmark, converter
from polyglot_asr.export.runtime import EdgeModel, load_transcriber


def wav_file(path):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 8000, 0, "NONE", ""))
        f.writeframes(bytes(8000))
    return path


def test_mock_metrics_and_deltas(tmp_path):
    wav = wav_file(tmp_path / "clip.wav")
    models = [EdgeModel("mock", "mock", name) for name in ("A", "B")]
    report = benchmark.benchmark_edge(
        models, [wav], ["今天 code review です"], repeats=2
    )
    a, b = report["results"]
    assert a["audio_s"] == 0.5 and a["warm_inference_s"] == 0.005 and a["rtf"] == 0.01
    assert a["mer"] == a["cjk_cer"] == a["en_wer"] == 0
    assert b["mer"] > 0 and b["delta_pp"]["mer"] == pytest.approx(b["mer"] * 100)
    assert b["delta_pp"]["en_wer"] == 0
    assert b["peak_rss_mb"] is None
    assert report == benchmark.benchmark_edge(
        models, [wav], ["今天 code review です"], repeats=2
    )
    table = benchmark.benchmark_markdown(report)
    assert "Synthetic mock" in table and "Peak RSS" in table
    assert (
        "| Export Format | Hardware | Precision | Disk Size (MB) | MER ↓ | RTF ↓ |"
        in table
    )


def test_benchmark_cli(tmp_path):
    main(["benchmark-edge", "--mock", "-o", str(tmp_path)])
    result = json.loads((tmp_path / "benchmark_edge.json").read_text())["results"][0]
    assert result["synthetic"] and "mer" not in result
    assert "—" in (tmp_path / "benchmark_edge.md").read_text()
    with pytest.raises(ValueError, match="reference"):
        benchmark.benchmark_edge([EdgeModel("mock", "mock")], references=[])
    with pytest.raises(ValueError, match="Unsupported"):
        EdgeModel("mlx-whisper", "int8", "bogus")
    with pytest.raises(ValueError, match="audio"):
        benchmark.benchmark_edge([EdgeModel("mlx-whisper", "float16", "bogus")])


def test_export_artifacts_and_dry_run(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "weights.npz").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        converter.verify_export(tmp_path, "mlx-whisper")
    (tmp_path / "weights.npz").write_bytes(b"abc")
    assert converter.verify_export(tmp_path, "mlx-whisper", "float16") == 5
    with pytest.raises(ValueError, match="quantization"):
        converter.verify_export(tmp_path, "mlx-whisper", "4-bit")
    (tmp_path / "config.json").write_text('{"quantization":{"bits":4}}')
    assert converter.verify_export(tmp_path, "mlx-whisper", "4-bit") > 5
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map":{"k":"shard"}}'
    )
    with pytest.raises(FileNotFoundError, match="shard"):
        converter.verify_export(tmp_path, "hf")
    monkeypatch.setattr(converter.shutil, "which", lambda _: None)
    deps = converter.export_dependencies(ct2=True, mlx=True)
    assert not deps["ct2-transformers-converter"] and not deps["--mlx-converter"]


def test_mlx_export_command(tmp_path, monkeypatch):
    def run(cmd, check):
        assert check and "--torch-name-or-path" in cmd and cmd[-2:] == ["--q-bits", "4"]
        (out / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setattr(converter.subprocess, "run", run)
    script = tmp_path / "convert.py"
    script.touch()
    out = tmp_path / "mlx"
    out.mkdir()
    converter.export_to_mlx(
        tmp_path / "merged", out, quantize=True, converter_script=script
    )
    assert (out / "weights.safetensors").read_bytes() == b"weights"


@pytest.mark.parametrize("precision", ["int8", "int8_float16", "float16"])
def test_faster_whisper_lazy_segments_and_timing(monkeypatch, tmp_path, precision):
    for name in (
        "model.bin",
        "config.json",
        "tokenizer.json",
        "preprocessor_config.json",
    ):
        (tmp_path / name).write_text("{}")
    model = EdgeModel("faster-whisper", precision, str(tmp_path))
    assert model.verify() == 8
    transcribe = Mock(
        side_effect=lambda *a, **kw: (iter([SimpleNamespace(text=" ok ")]), None)
    )
    factory = Mock(return_value=SimpleNamespace(transcribe=transcribe))
    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=factory)
    )
    clock = iter([0, 2, 5, 5.2])
    monkeypatch.setattr(benchmark, "perf_counter", lambda: next(clock))
    row = benchmark._measure(model, [wav_file(tmp_path / "x.wav")], "auto", None, 2)
    assert factory.call_args.kwargs["compute_type"] == precision
    assert (
        row["decoding_parameters"]
        == transcribe.call_args.kwargs
        == {"beam_size": 5, "language": None, "temperature": 0.0}
    )
    assert row["output_consistent"]
    assert row["transcripts"] == ["ok"] and transcribe.call_count == 3
    assert row["cold_load_s"] == 2 and row["rtf"] == pytest.approx(0.2)
    assert row["warm_inference_s"] == pytest.approx(0.1)


def test_mlx_alternating_cached_models(tmp_path, monkeypatch):
    holder = SimpleNamespace(get_model=lambda path, dtype: path)
    mx = SimpleNamespace(float16="float16")
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)

    def transcribe(samples, path_or_hf_repo, **kwargs):
        assert kwargs["temperature"] == 0.0
        assert holder.model_path == path_or_hf_repo
        return {"text": holder.model}

    monkeypatch.setitem(
        sys.modules,
        "mlx_whisper.transcribe",
        SimpleNamespace(ModelHolder=holder, transcribe=transcribe),
    )
    a = load_transcriber(EdgeModel("mlx-whisper", "4-bit", str(tmp_path)))
    b = load_transcriber(EdgeModel("mlx-whisper", "float16", str(tmp_path.parent)))
    assert a([]) != b([]) and a([]) == str(tmp_path.resolve())


def test_export_cli_modes(monkeypatch, tmp_path, capsys):
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_export.py"
    monkeypatch.setattr(
        converter, "merge_peft_adapter", Mock(side_effect=AssertionError)
    )
    monkeypatch.setattr(
        converter, "export_dependencies", lambda *args: {"torch": False}
    )
    monkeypatch.setattr(
        sys, "argv", [str(script), "--dry-run", "--ct2-dir", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as status:
        runpy.run_path(str(script), run_name="__main__")
    assert status.value.code == 1 and json.loads(capsys.readouterr().out) == {
        "torch": False
    }
    (tmp_path / "weights.npz").write_bytes(b"mock")
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(
        sys, "argv", [str(script), "--verify-only", "--mlx-dir", str(tmp_path)]
    )
    runpy.run_path(str(script), run_name="__main__")
    assert json.loads(capsys.readouterr().out) == {"mlx-whisper": 6}


def test_ct2_local_tokenizer_fallback(monkeypatch, tmp_path):
    fast = Mock()
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(WhisperTokenizerFast=fast)
    )
    monkeypatch.setattr(converter.shutil, "which", lambda cmd: cmd)
    launch = Mock()
    monkeypatch.setattr(converter.subprocess, "run", launch)
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "preprocessor_config.json").write_text("{}")
    fast.from_pretrained.return_value.backend_tokenizer.save.side_effect = lambda path: (
        Path(path).write_text("{}")
    )
    converter.export_to_ctranslate2(merged, tmp_path / "ct2", quantization="int8")
    fast.from_pretrained.assert_called_once_with(str(merged), local_files_only=True)
    fast.from_pretrained.return_value.backend_tokenizer.save.assert_called_once_with(
        str(merged / "tokenizer.json")
    )
    assert (
        "int8" in launch.call_args.args[0] and "--force" not in launch.call_args.args[0]
    )


def test_invalid_cli_args(capsys):
    with pytest.raises(SystemExit):
        main(["benchmark-edge", "--config", "broken"])
    assert "BACKEND:PRECISION:PATH" in capsys.readouterr().err


def test_scoring_pass_independent_of_timing(monkeypatch, tmp_path):
    wav = wav_file(tmp_path / "clip.wav")

    def changing_transcriber(*args):
        return Mock(side_effect=["one", "two", "different", "one", "two", "two"])

    monkeypatch.setattr(benchmark, "load_transcriber", changing_transcriber)
    for repeats in (1, 2):
        row = benchmark.benchmark_edge(
            [EdgeModel("mock", "mock")], [wav, wav], ["one", "two"], repeats=repeats
        )["results"][0]
        assert row["transcripts"] == ["one", "two"] and row["mer"] == 0
        assert row["output_consistent"] is False


def test_explicit_dataset_label(tmp_path):
    main(["benchmark-edge", "--mock", "--dataset-label", "ASCEND", "-o", str(tmp_path)])
    report = json.loads((tmp_path / "benchmark_edge.json").read_text())
    assert report["dataset_label"] == "ASCEND"
    assert "| ASCEND MER ↓ |" in (tmp_path / "benchmark_edge.md").read_text()


def test_verify_only_requested_mlx_precision(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_export.py"
    (tmp_path / "weights.npz").write_bytes(b"weights")
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--verify-only",
            "--mlx-dir",
            str(tmp_path),
            "--mlx-quantize",
        ],
    )
    with pytest.raises(ValueError, match="quantization.*4-bit"):
        runpy.run_path(str(script), run_name="__main__")
    (tmp_path / "config.json").write_text('{"quantization":{"bits":4}}')
    runpy.run_path(str(script), run_name="__main__")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--verify-only",
            "--mlx-dir",
            str(tmp_path),
            "--mlx-precision",
            "float16",
        ],
    )
    with pytest.raises(ValueError, match="quantization.*float16"):
        runpy.run_path(str(script), run_name="__main__")


@pytest.mark.parametrize("backend", ["faster-whisper", "mlx-whisper", "mlx"])
def test_transcribe_decodes_wav_before_backend(backend, tmp_path, monkeypatch, capsys):
    wav = wav_file(tmp_path / "clip.wav")
    segment = SimpleNamespace(start=0, end=0.5, text="hello")
    predict = Mock(return_value=([segment], None))
    if backend == "faster-whisper":
        factory = Mock(return_value=SimpleNamespace(transcribe=predict))
        monkeypatch.setitem(
            sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=factory)
        )
    else:
        predict.return_value = {"text": "hello", "segments": [vars(segment)]}
        monkeypatch.setitem(
            sys.modules, "mlx_whisper", SimpleNamespace(transcribe=predict)
        )
    main(["transcribe", str(wav), "--backend", backend, "--model", "local", "--json"])
    samples = predict.call_args.args[0]
    assert samples.shape == (8000,) and samples.dtype == "float32"
    assert json.loads(capsys.readouterr().out)["text"] == "hello"


def test_legacy_ct2_uses_default_mel_bins_only(tmp_path, monkeypatch):
    for name in ("config.json", "model.bin", "tokenizer.json"):
        (tmp_path / name).write_text("{}")
    config = EdgeModel("faster-whisper", "int8", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="preprocessor_config"):
        config.verify()
    (tmp_path / "vocabulary.txt").write_text("token")
    assert config.verify() == 11
    model = SimpleNamespace(model=SimpleNamespace(n_mels=80))
    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=Mock(return_value=model)),
    )
    assert callable(load_transcriber(config))
    model.model.n_mels = 128
    with pytest.raises(ValueError, match="preprocessor_config"):
        load_transcriber(config)
    (tmp_path / "preprocessor_config.json").touch()
    with pytest.raises(FileNotFoundError, match="preprocessor_config"):
        config.verify()


def test_benchmark_predictions_feed_dashboard(tmp_path):
    wav = wav_file(tmp_path / "clip.wav")
    refs = tmp_path / "refs.txt"
    refs.write_text("hello\n")
    args = [
        "benchmark-edge",
        "--config",
        "mock:mock:A",
        "--config",
        "mock:mock:B",
        "--audio",
        str(wav),
        "--write-predictions",
        "-o",
        str(tmp_path),
    ]
    with pytest.raises(SystemExit):
        main(args)
    main([*args, "--ref", str(refs)])
    a, b = sorted(tmp_path.glob("*.jsonl"))
    assert a.name == "01-mock-mock.jsonl" and b.name == "02-mock-mock.jsonl"
    for path in (a, b):
        row = json.loads(path.read_text())
        assert (
            row["index"] == 0 and row["duration"] == 0.5 and row["reference"] == "hello"
        )
    main(["dashboard", "--pred-a", str(a), "--pred-b", str(b), "-o", str(tmp_path)])
    assert (tmp_path / "dashboard.html").is_file()
    assert json.loads((tmp_path / "error_analysis.json").read_text())["sources"] == {
        "A": a.name,
        "B": b.name,
    }


def test_export_notebook_pairs_local_benchmark_and_dashboard(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks/03_export_and_report.ipynb").read_text())
    lines = [
        line.strip().removesuffix(" &&")
        for cell in nb["cells"]
        for line in cell["source"]
    ]
    parser = build_parser()
    bench, dashboard = [
        parser.parse_args(shlex.split(line)[1:])
        for line in lines
        if line.startswith("polyglot-asr ")
    ]
    assert (
        bench.command == "benchmark-edge"
        and bench.dataset_label
        and bench.write_predictions
    )
    assert bench.ref and bench.audio and dashboard.command == "dashboard"
    assert dashboard.output == bench.output
    for i, (spec, name) in enumerate(
        zip(bench.config, [dashboard.pred_a, dashboard.pred_b], strict=True), 1
    ):
        backend, precision, _ = spec.split(":", 2)
        assert name == f"{bench.output}/{i:02d}-{backend}-{precision}.jsonl"
    verify = next(
        line for line in lines if "--verify-only" in line and "--mlx-dir" in line
    )
    script = root / "scripts/run_export.py"
    check = Mock(return_value=1)
    monkeypatch.setattr(converter, "verify_export", check)
    monkeypatch.setattr(sys, "argv", shlex.split(verify)[1:])
    runpy.run_path(str(script), run_name="__main__")
    check.assert_any_call(bench.config[0].split(":", 2)[2], "faster-whisper", None)
    check.assert_any_call(bench.config[1].split(":", 2)[2], "mlx-whisper", "float16")
