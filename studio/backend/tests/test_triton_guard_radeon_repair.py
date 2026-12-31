# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pictures and videos run without `import unsloth`: the guard has to bring Unsloth's repair for Radeon kernels."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("triton.backends.amd.compiler")

_BACKEND = Path(__file__).resolve().parents[1]

_SCRIPT = """
import json, sys, types
sys.path[:0] = [{backend!r}, {root!r}]
import torch
import triton
from triton.backends import backends
torch.cuda.is_available = lambda: True
torch.cuda.device_count = lambda: 2
torch.cuda.get_device_properties = lambda i: types.SimpleNamespace(gcnArchName = ["gfx1201", {arch!r}][i])
torch.version.hip = {hip!r}
from core import _triton_guard as guard
guard._off_for_the_card = lambda *args: False
guard._build_driver = lambda: None
import torch.compiler.config as config
from torch._inductor import async_compile
for _ in range(2):
    builds = guard.ensure_triton_builds()
print("RESULT " + json.dumps(dict(
    builds = builds,
    kernels = getattr(backends["amd"].compiler.make_amdgcn, "_unsloth_dual_issue", False),
    compiled = type(async_compile._worker_compile_triton).__name__,
    tag = config.cache_key_tag,
    unsloth = [name for name in ("unsloth", "unsloth_zoo") if name in sys.modules],
)))
"""


def _run(
    arch,
    hip = "7.2",
    then = "",
    **env,
):
    script = _SCRIPT.format(
        backend = str(_BACKEND), root = str(_BACKEND.parents[1]), arch = arch, hip = hip
    )
    script += then
    env = {k: v for k, v in os.environ.items() if k != "TORCH_COMPILE_CACHE_KEY_TAG"} | env
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output = True, text = True, env = env, timeout = 300
    )
    found = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert found, done.stderr[-3000:]
    return json.loads(found[-1][7:])


@pytest.mark.parametrize("guard", ["1", "0"])
@pytest.mark.parametrize("arch", ["gfx1100", "gfx1151"])
def test_an_affected_card_gets_the_repair(arch, guard):
    pytest.importorskip("unsloth_zoo.torch_config")
    assert _run(arch, UNSLOTH_TRITON_GUARD = guard) == dict(
        builds = True,
        kernels = True,
        compiled = "_RepairedTask",
        tag = "unsloth/dual-issue-1",
        unsloth = [],
    )


@pytest.mark.parametrize("arch, hip", [("gfx1201", "7.2"), ("gfx942", "7.2"), ("gfx1151", None)])
def test_other_cards_keep_triton_as_it_is(arch, hip):
    out = _run(arch, hip)
    assert out["builds"] and not out["kernels"] and not out["unsloth"]
    assert out["compiled"] == "function" and out["tag"] == ""


def test_training_later_in_the_same_process_does_not_repair_twice():
    pytest.importorskip("unsloth_zoo.torch_config")
    # As unsloth/_gpu_init.py does, with its own copy of the module.
    then = f"""
import runpy
module = runpy.run_path({str(_BACKEND.parents[1] / "unsloth" / "_triton_dual_issue.py")!r})
amd = backends["amd"].compiler
kernels = amd.make_amdgcn, amd.hash
assert module["install"]() and module["install_in_torch_compile"](["gfx1151"])
print("RESULT " + json.dumps(dict(
    same = kernels == (amd.make_amdgcn, amd.hash),
    inner = type(async_compile._worker_compile_triton.task).__name__,
    tag = config.cache_key_tag,
)))
"""
    assert _run("gfx1151", then = then) == dict(
        same = True, inner = "function", tag = "unsloth/dual-issue-1"
    )


def test_pytorch_for_radeon_without_triton_says_nothing():
    then = """
import contextlib, io
sys.modules["triton"] = None
said = io.StringIO()
with contextlib.redirect_stdout(said):
    repaired = guard.repair_radeon_kernels()
print("RESULT " + json.dumps([repaired, said.getvalue()]))
"""
    assert _run("gfx1151", then = then) == [False, ""]
