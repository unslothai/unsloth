# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torch is imported before triton in every process that may load a model. triton-windows imported first loads the
amdhip64 DLL of the graphics driver or of an installed ROCm SDK, and the torch imported after it runs on that one: on a
Ryzen AI Max it reported 98 GiB of graphics memory instead of 77 and Studio planned with it."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
_FAKE_TRITON = """import sys
print("TRITON", "after" if "torch" in sys.modules else "BEFORE", "torch", flush = True)
raise ImportError("stand-in")
"""


def _run(code, tmp_path):
    package = tmp_path / "triton"
    package.mkdir()
    (package / "__init__.py").write_text(_FAKE_TRITON, encoding = "utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(tmp_path), str(_BACKEND)))}
    run = subprocess.run(
        [sys.executable, "-c", f"{code}; print('DONE')"],
        env = env,
        cwd = _BACKEND,
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert "DONE" in run.stdout, run.stderr[-2000:]
    return run.stdout.splitlines()


_LOAD_MODULES = [
    "core.inference.diffusion_nvfp4_route",
    "core.inference.diffusion",
    "core.inference.video",
    "core.inference.diffusion_lora_quant_merge",
]


@pytest.mark.parametrize("first", _LOAD_MODULES)
def test_torch_comes_before_triton(first, tmp_path):
    pytest.importorskip("torch")
    lines = _run(f"import {first}; import core.inference.diffusion_fp8_triton_gemm", tmp_path)
    seen = [line for line in lines if line.startswith("TRITON")]
    assert seen, "nothing imported triton: this test no longer covers the import it guards"
    assert all(line == "TRITON after torch" for line in seen), seen


@pytest.mark.parametrize("module", _LOAD_MODULES)
def test_importing_a_load_module_loads_neither(module, tmp_path):
    """The Images and Video status polls import these on page mount."""
    lines = _run(f"import sys; import {module}; print('TORCH', 'torch' in sys.modules)", tmp_path)
    assert not [line for line in lines if line.startswith("TRITON")]
    assert "TORCH False" in lines
