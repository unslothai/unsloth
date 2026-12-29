# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ROCm reports the gfx version as the compute capability: a Radeon's 9, 10 and 12 are not Hopper and Blackwell."""

import os
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from unsloth import import_fixes  # noqa: E402

TESTS = pathlib.Path(__file__).resolve().parent

IMPORT = """
import importlib.metadata as metadata, os, sys
sys.path.insert(0, sys.argv[1])
import _zoo_rocm_spoof
_zoo_rocm_spoof.apply("gfx1100", device_count = 2)
import torch
# An RX 7900 XTX beside the built-in graphics of a Ryzen 7000 (gfx1036).
torch.cuda.get_device_capability = lambda device = None: [(11, 0), (10, 3)][int(getattr(device, "index", device) or 0)]
real = metadata.version
metadata.version = lambda name: {"torch": sys.argv[2], "vllm": "0.11.2"}.get(name) or real(name)
import unsloth
from unsloth.device_type import DEVICE_TYPE
print("IMPORTED", DEVICE_TYPE, os.environ.get("TRITON_DISABLE_PDL"), sorted(m for m in sys.modules if m.startswith("vllm.lora.ops")))
"""


@pytest.mark.parametrize("torch_version", ["2.8.0+rocm7.0.2", "2.9.1+rocm7.2.0"])
def test_unsloth_imports_beside_built_in_graphics(tmp_path, torch_version):
    ops = tmp_path / "vllm" / "lora" / "ops" / "triton_ops"
    ops.mkdir(parents = True)
    for folder in (ops, *list(ops.parents)[:3]):
        (folder / "__init__.py").write_text("")
    (ops / "utils.py").write_text("def supports_pdl(device = None):\n    return True\n")
    (tmp_path / "vllm" / "sampling_params.py").write_text(
        "class GuidedDecodingParams:\n    pass\n\n\nclass StructuredOutputsParams:\n    pass\n"
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(TESTS.parent), str(tmp_path), env.get("PYTHONPATH", "")]
    )
    env.pop("TRITON_DISABLE_PDL", None)
    env.pop("UNSLOTH_ALLOW_CPU", None)
    run = subprocess.run(
        [sys.executable, "-c", IMPORT, str(TESTS), torch_version],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert "IMPORTED hip None []" in run.stdout, (run.stdout + run.stderr)[-3000:]


def _cards(monkeypatch, capabilities, version, hip):
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(capabilities))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = 0: capabilities[i])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i = 0: "a card")
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91900 if hip == "" else None)
    find_spec = import_fixes.importlib.util.find_spec
    monkeypatch.setattr(
        import_fixes.importlib.util,
        "find_spec",
        lambda name, *a: object() if name == "vllm" else find_spec(name, *a),
    )
    monkeypatch.setattr(
        import_fixes,
        "importlib_version",
        lambda name: version if name == "torch" else "0.11.2",
    )


# Some AMD wheels leave torch.version.hip unset.
@pytest.mark.parametrize("hip", ["6.4.43482", None])
@pytest.mark.parametrize("capability", [(9, 0), (9, 4), (10, 1), (10, 3), (11, 0), (12, 0)])
def test_no_startup_check_takes_a_radeon_for_nvidia(monkeypatch, capability, hip):
    _cards(monkeypatch, [capability], "2.8.0+rocm6.4", hip)
    import_fixes.check_vllm_torch_sm100_compatibility()
    assert import_fixes._sdpa_cudnn_d256_sm100_devices() == frozenset()
    assert import_fixes._sdpa_cudnn_known_bad_devices() == (frozenset(), frozenset())


def test_a_blackwell_card_is_still_found(monkeypatch):
    _cards(monkeypatch, [(8, 9), (10, 0)], "2.8.0+cu128", "")
    with pytest.raises(RuntimeError, match = "SM100 / Blackwell"):
        import_fixes.check_vllm_torch_sm100_compatibility()
    assert import_fixes._sdpa_cudnn_d256_sm100_devices() == frozenset({1})
    assert import_fixes._sdpa_cudnn_known_bad_devices()[0] == frozenset({1})
