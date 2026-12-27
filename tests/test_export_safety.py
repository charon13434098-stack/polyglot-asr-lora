import json
import runpy
import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from polyglot_asr.export import converter
from polyglot_asr.train.whisper_peft import _prepare_adapter, _save_adapter

DIRS = ("adapter_dir", "merged_dir", "ct2_dir", "mlx_dir")


@pytest.mark.parametrize("first,second", list(combinations(DIRS, 2)))
def test_export_cli_rejects_overlap_before_merge(
    tmp_path, monkeypatch, capsys, first, second
):
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_export.py"
    paths = {name: tmp_path / name for name in DIRS}
    paths[first].mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(paths[first], target_is_directory=True)
    paths[second] = alias / "child"
    merge = Mock(side_effect=AssertionError)
    monkeypatch.setattr(converter, "merge_peft_adapter", merge)
    args = [str(script), "--overwrite", "--mlx-converter", str(script)]
    for name, path in paths.items():
        args.extend(["--" + name.replace("_", "-"), str(path)])
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        runpy.run_path(str(script), run_name="__main__")
    assert "overlap" in capsys.readouterr().err
    merge.assert_not_called()


@pytest.mark.parametrize(
    "export",
    [
        converter.export_to_ctranslate2,
        converter.export_to_mlx,
        lambda src, dst, **kw: converter.merge_peft_adapter("base", src, dst, **kw),
    ],
)
def test_export_rejects_nonempty_and_never_overlaps(tmp_path, export):
    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    marker = output / "keep"
    marker.write_text("intact")
    with pytest.raises(FileExistsError, match="--force"):
        export(source, output)
    for dest in (tmp_path, source, source / "subdir"):
        with pytest.raises(ValueError, match="overlap"):
            export(source, dest, force=True)
    assert marker.read_text() == "intact"


def test_ct2_force_only_on_request_and_processor_fallback(tmp_path, monkeypatch):
    merged = tmp_path / "merged"
    merged.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (merged / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(converter.shutil, "which", lambda cmd: cmd)
    launch = Mock()
    monkeypatch.setattr(converter.subprocess, "run", launch)
    with pytest.raises(ValueError, match="feature_extractor.save_pretrained"):
        converter.export_to_ctranslate2(merged, out)
    launch.assert_not_called()
    feature = {"feature_size": 128}
    (merged / "processor_config.json").write_text(
        json.dumps({"feature_extractor": feature})
    )
    converter.export_to_ctranslate2(merged, out)
    cmd = launch.call_args.args[0]
    assert not out.exists() and "--force" not in cmd
    assert json.loads((merged / "preprocessor_config.json").read_text()) == feature
    assert set(cmd[cmd.index("--copy_files") + 1 :]) == {
        "tokenizer.json",
        "preprocessor_config.json",
        "processor_config.json",
    }
    out.mkdir()
    (out / "old").touch()
    converter.export_to_ctranslate2(merged, out, force=True)
    assert "--force" in launch.call_args.args[0]


def test_merge_saves_processor_components(tmp_path, monkeypatch):
    src = tmp_path / "adapter"
    src.mkdir()
    (src / "adapter_config.json").write_text('{"init_lora_weights":true}')
    processor_cls = Mock()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float16="fp16"))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=Mock()))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            WhisperProcessor=processor_cls, WhisperForConditionalGeneration=Mock()
        ),
    )
    out = converter.merge_peft_adapter("base", src, tmp_path / "merged")
    processor = processor_cls.from_pretrained.return_value
    for component in (processor, processor.feature_extractor, processor.tokenizer):
        component.save_pretrained.assert_called_once_with(out)


def test_pissa_conversion_uses_original_factors(tmp_path, monkeypatch):
    init = "pissa_niter_4"
    config = SimpleNamespace(init_lora_weights=init)

    def save(directory, path_initial_model_for_weight_conversion=None):
        directory.mkdir(exist_ok=True)
        mode = True if path_initial_model_for_weight_conversion else init
        (directory / "adapter_config.json").write_text(
            json.dumps({"init_lora_weights": mode})
        )

    model = Mock(peft_config={"default": config})
    model.save_pretrained.side_effect = save
    monkeypatch.setitem(
        sys.modules, "peft", SimpleNamespace(get_peft_model=lambda *a: model)
    )
    trained, initial = _prepare_adapter(object(), config, tmp_path, None)
    model.save_pretrained.assert_called_once_with(initial)
    with pytest.raises(ValueError, match="path_initial_model_for_weight_conversion"):
        converter.merge_peft_adapter("base", initial, tmp_path / "merged", force=True)
    assert not (tmp_path / "merged").exists()
    dest = tmp_path / "best_adapter"
    _save_adapter(trained, dest, initial)
    model.save_pretrained.assert_called_with(
        dest, path_initial_model_for_weight_conversion=str(initial)
    )
    converter._check_adapter(dest)
    meta = json.loads((dest / "pissa_conversion_meta.json").read_text())
    assert meta["converted_to"] == "lora" and meta["init_lora_weights"] == init
    with pytest.raises(FileExistsError):
        _prepare_adapter(object(), config, tmp_path, None)


def test_macos_alias_cannot_overwrite_source(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(ValueError, match="overlap"):
        converter.export_to_ctranslate2(
            tmp_path / "Run/merged", tmp_path / "run", force=True
        )


def test_pissa_resume_restores_residual_without_new_svd(tmp_path, monkeypatch):
    from contextlib import nullcontext

    initial = tmp_path / "pissa_initial"
    initial.mkdir()
    checkpoint = tmp_path / "checkpoint-1"
    cfg = SimpleNamespace(init_lora_weights="pissa_niter_4")
    saved = SimpleNamespace(init_lora_weights=cfg.init_lora_weights)

    class Layer:
        def __init__(self):
            self.weight = Mock()

        def get_base_layer(self):
            return self

        def get_delta_weight(self, adapter):
            assert adapter == "default"
            return 7

    layer = Layer()
    model = Mock()
    model.modules.return_value = [object(), layer]

    def restore(base, path, config, is_trainable):
        assert path == str(initial) and is_trainable
        assert config.init_lora_weights is True
        return model

    fake = SimpleNamespace(
        get_peft_model=Mock(side_effect=AssertionError),
        LoraConfig=SimpleNamespace(from_pretrained=lambda _: saved),
        PeftModel=SimpleNamespace(from_pretrained=restore),
    )
    monkeypatch.setitem(sys.modules, "peft", fake)
    monkeypatch.setitem(
        sys.modules, "peft.tuners.lora", SimpleNamespace(LoraLayer=Layer)
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext))
    with pytest.raises(ValueError, match="original"):
        _prepare_adapter(object(), cfg, tmp_path, checkpoint)
    (initial / "adapter_config.json").write_text("{}")
    assert _prepare_adapter(object(), cfg, tmp_path, checkpoint) == (model, initial)
    layer.weight.sub_.assert_called_once_with(7)
    assert saved.init_lora_weights == cfg.init_lora_weights
    model.save_pretrained.assert_not_called()
