# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""An AWQ load imports gptqmodel before the model is built on the meta device: gptqmodel 7.15.0 cannot be imported there."""

import sys

import pytest

torch = pytest.importorskip("torch")
quantizer_awq = pytest.importorskip("transformers.quantizers.quantizer_awq")
if not hasattr(quantizer_awq, "is_gptqmodel_available"):
    pytest.skip("transformers 4 loads AWQ with autoawq", allow_module_level = True)

from unsloth.models import _utils  # noqa: E402, F401

_LIKE_7_15 = "import torch\nUNIT = torch.tensor([1.5]).item()\n"


@pytest.fixture
def package(tmp_path, monkeypatch):
    """Puts a gptqmodel with this source first on the path, or none."""

    def install(source):
        for name in [n for n in sys.modules if n.split(".")[0] == "gptqmodel"]:
            monkeypatch.delitem(sys.modules, name)
        if source is None:
            monkeypatch.setitem(sys.modules, "gptqmodel", None)
        else:
            (tmp_path / "gptqmodel").mkdir()
            (tmp_path / "gptqmodel" / "__init__.py").write_text(source)
            monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.setattr(quantizer_awq, "is_gptqmodel_available", lambda: source is not None)

    yield install
    sys.modules.pop("gptqmodel", None)


def _check_environment():
    from transformers import AwqConfig
    quantizer_awq.AwqQuantizer(AwqConfig(bits = 4)).validate_environment(device_map = None)


def test_the_package_is_imported_off_the_meta_device(package):
    package(_LIKE_7_15)
    with torch.device("meta"), pytest.raises(RuntimeError, match = "meta tensors"):
        import gptqmodel
    _check_environment()
    with torch.device("meta"):  # as transformers does while it builds the model
        import gptqmodel
    assert gptqmodel.UNIT == 1.5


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
