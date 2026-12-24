# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""An AWQ load imports gptqmodel before the model is built on the meta device: gptqmodel 7.15.0 cannot be imported there."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
quantizer_awq = pytest.importorskip("transformers.quantizers.quantizer_awq")
if not hasattr(quantizer_awq, "is_gptqmodel_available"):
    pytest.skip("transformers 4 loads AWQ with autoawq", allow_module_level = True)

from unsloth.import_fixes import fix_transformers_awq_gptqmodel_meta_import  # noqa: E402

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

    fix_transformers_awq_gptqmodel_meta_import()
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
    fix_transformers_awq_gptqmodel_meta_import()
    before = quantizer_awq.AwqQuantizer.validate_environment
    fix_transformers_awq_gptqmodel_meta_import()
    assert quantizer_awq.AwqQuantizer.validate_environment is before


def test_import_unsloth_applies_it_without_a_gpu():
    probe = (
        "import unsloth\n"
        "from transformers.quantizers.quantizer_awq import AwqQuantizer\n"
        "assert AwqQuantizer.validate_environment._unsloth_gptqmodel_first\n"
    )
    root = str(Path(__file__).resolve().parents[1])
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_GPU_PATH = "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output = True, text = True, env = env, timeout = 1200
    )
    assert out.returncode == 0, out.stderr[-3000:]
