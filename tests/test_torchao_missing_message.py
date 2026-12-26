# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao is optional: without it every feature that needs it stops at once and names the install command."""

import importlib.metadata
import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import unsloth  # noqa: E402

if getattr(unsloth, "_IS_MLX", False):
    pytest.skip("the torch backend", allow_module_level = True)

from unsloth import import_fixes  # noqa: E402

COMMAND = r"`pip install torchao`"


def _no_metadata(monkeypatch):
    def version(name):
        if name.lower() == "torchao":
            raise importlib.metadata.PackageNotFoundError(name)
        return importlib.metadata.version(name)

    monkeypatch.setattr(import_fixes, "importlib_version", version)


def _remove_torchao(monkeypatch):
    for name in [n for n in sys.modules if n.split(".")[0] == "torchao"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "torchao", None)


@pytest.fixture
def no_torchao(monkeypatch):
    _remove_torchao(monkeypatch)
    _no_metadata(monkeypatch)


def _tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size = 32,
            hidden_size = 16,
            intermediate_size = 16,
            num_hidden_layers = 1,
            num_attention_heads = 2,
        )
    )


def test_qat_names_the_command(no_torchao):
    from unsloth.models._utils import _prepare_model_for_qat
    with pytest.raises(ImportError, match = COMMAND):
        _prepare_model_for_qat(_tiny_model(), "int4")


@pytest.mark.parametrize("kind", ["fp8", "int8"])
def test_the_portable_exports_stop_before_the_merge(no_torchao, tmp_path, kind):
    from unsloth.save import _unsloth_save_torchao
    with pytest.raises(ImportError, match = f"torchao_{kind}.*{COMMAND}"):
        _unsloth_save_torchao(
            _tiny_model(), str(tmp_path / "out"), None, kind = kind, suffix = f"torchao-{kind}"
        )
    assert not list(tmp_path.iterdir())


def test_save_pretrained_torchao_stops_before_the_merge(no_torchao, tmp_path):
    from unsloth.save import unsloth_save_pretrained_torchao
    with pytest.raises(ImportError, match = COMMAND):
        unsloth_save_pretrained_torchao(
            _tiny_model(), str(tmp_path / "out"), torchao_config = object()
        )
    assert not list(tmp_path.iterdir())


def test_float8_training_names_the_command(no_torchao, monkeypatch):
    from unsloth.models import float8_training
    monkeypatch.setattr(float8_training, "resolve_float8_training", lambda *a, **k: "rowwise")
    with pytest.raises(ImportError, match = COMMAND):
        float8_training.convert_model_to_float8_training(_tiny_model(), "rowwise")


def test_float8_training_sees_a_stand_in(no_torchao, monkeypatch):
    from unsloth.models import float8_training
    for name in ("torchao", "torchao.float8", "torchao.float8.float8_linear"):
        module = types.ModuleType(name)
        module.__path__ = []
        for attribute in (
            "quantize_",
            "Float8LinearConfig",
            "convert_to_float8_training",
            "Float8Linear",
        ):
            setattr(module, attribute, _Sentinel(attribute, (), {}))
        monkeypatch.setitem(sys.modules, name, module)
    with pytest.raises(ImportError, match = f"not installed.*{COMMAND}"):
        float8_training.convert_model_to_float8_training(_tiny_model(), True)


def test_loading_a_torchao_checkpoint_names_the_command(no_torchao, tmp_path):
    from transformers import AutoModelForCausalLM

    model = _tiny_model()
    model.save_pretrained(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text(encoding = "utf-8"))
    config["quantization_config"] = {
        "quant_method": "torchao",
        "quant_type": {
            "default": {"_type": "Int8WeightOnlyConfig", "_version": 2, "_data": {}},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding = "utf-8")
    with pytest.raises(ImportError, match = f"saved with torchao.*{COMMAND}"):
        AutoModelForCausalLM.from_pretrained(str(tmp_path))


@pytest.mark.parametrize(
    "system, machine, named",
    [
        ("win32", "AMD64", "Windows"),
        ("linux", "aarch64", "Linux ARM64"),
        ("linux", "x86_64", None),
        ("darwin", "arm64", None),
    ],
)
def test_who_must_use_pypi_is_told(no_torchao, monkeypatch, system, machine, named):
    """PyTorch's GPU indexes have no current torchao for Windows and Linux ARM64."""
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(import_fixes.platform, "machine", lambda: machine)
    with pytest.raises(ImportError, match = "uv pip install torchao") as error:
        import_fixes.require_torchao("this")
    text = str(error.value)
    assert ("--torch-backend" in text) == (named is not None)
    assert named is None or f"On {named} torchao must come from PyPI" in text


class _Sentinel(type):
    pass


@pytest.mark.parametrize(
    "stand_in", [{"quantize_": _Sentinel("quantize_", (), {})}, {"_unsloth_stub": object()}]
)
def test_a_stand_in_counts_as_missing(no_torchao, monkeypatch, stand_in):
    """Windows ROCm without torchao: imports succeed against a stand-in whose calls fail much later."""
    module = types.ModuleType("torchao")
    vars(module).update(stand_in)
    monkeypatch.setitem(sys.modules, "torchao", module)
    with pytest.raises(ImportError, match = COMMAND):
        import_fixes.require_torchao("this")


def test_an_installed_torchao_that_does_not_import_is_not_called_missing(monkeypatch):
    _remove_torchao(monkeypatch)
    monkeypatch.setattr(import_fixes, "importlib_version", lambda name: "0.18.0")
    monkeypatch.setattr(import_fixes, "TORCHAO_DISABLED_FOR_OLD_TORCH", False)
    with pytest.raises(ImportError, match = "torchao 0.18.0 does not import here") as error:
        import_fixes.require_torchao("this")
    assert "not installed" not in str(error.value)


def test_a_working_torchao_passes():
    pytest.importorskip("torchao")
    assert import_fixes.require_torchao("this") is None
