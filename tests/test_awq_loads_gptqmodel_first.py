# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""An AWQ load imports gptqmodel's kernels before the model is built on the meta device: 7.15.0 cannot import them there."""

import sys

import pytest

torch = pytest.importorskip("torch")
quantizer_awq = pytest.importorskip("transformers.quantizers.quantizer_awq")
if not hasattr(quantizer_awq, "is_gptqmodel_available"):
    pytest.skip("transformers 4 loads AWQ with autoawq", allow_module_level = True)

from unsloth.models import _utils  # noqa: E402, F401

_CODEC = "import torch\nUNIT = torch.tensor([1.5]).item()\n"
_LAZY = "def get_kernel_inventory():\n    from gptqmodel import codec\n    return [codec.UNIT]\n"


@pytest.fixture
def package(tmp_path, monkeypatch):
    """Puts a gptqmodel with this utils/importer.py first on the path, or none."""

    def install(importer):
        for name in [n for n in sys.modules if n.split(".")[0] == "gptqmodel"]:
            monkeypatch.delitem(sys.modules, name)
        if importer is None:
            monkeypatch.setitem(sys.modules, "gptqmodel", None)
        else:
            root = tmp_path / "gptqmodel"
            (root / "utils").mkdir(parents = True)
            (root / "__init__.py").touch()
            (root / "utils" / "__init__.py").touch()
            (root / "utils" / "importer.py").write_text(importer)
            (root / "codec.py").write_text(_CODEC)
            monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.setattr(quantizer_awq, "is_gptqmodel_available", lambda: importer is not None)

    yield install
    for name in [n for n in sys.modules if n.split(".")[0] == "gptqmodel"]:
        del sys.modules[name]


def _check_environment():
    from transformers import AwqConfig
    quantizer_awq.AwqQuantizer(AwqConfig(bits = 4)).validate_environment(device_map = None)


def _select_kernel_on_meta():
    with torch.device("meta"):  # as transformers does while it builds the model
        from gptqmodel.utils import importer
        return importer.get_kernel_inventory()


def test_the_kernels_are_imported_off_the_meta_device(package):
    package(_LAZY)
    with pytest.raises(RuntimeError, match = "meta tensors"):
        _select_kernel_on_meta()
    _check_environment()
    assert _select_kernel_on_meta() == [1.5]


def test_a_release_without_kernel_discovery_still_loads(package):
    package("")
    _check_environment()
    assert "gptqmodel.utils.importer" in sys.modules


def test_a_missing_package_keeps_the_message_of_transformers(package):
    package(None)
    with pytest.raises(ImportError, match = "requires gptqmodel"):
        _check_environment()


def test_a_package_that_cannot_be_imported_is_silent_here(package, capsys):
    package("raise RuntimeError('broken')")
    _check_environment()
    captured = capsys.readouterr()
    assert "broken" not in captured.out + captured.err


def test_the_patch_is_applied_once():
    before = quantizer_awq.AwqQuantizer.validate_environment
    _utils.patch_awq_loads_gptqmodel_first()
    assert quantizer_awq.AwqQuantizer.validate_environment is before
