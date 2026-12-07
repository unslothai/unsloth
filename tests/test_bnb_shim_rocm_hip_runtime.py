# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""ROCm GPU: the bnb stand-in's driver identity must read the HIP runtime torch mapped, never open a second one
(#21763: a system libamdhip64.so found through ld.so.conf aborted the process in rocprofiler)."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
if not (
    sys.platform.startswith("linux")
    and getattr(torch.version, "hip", None)
    and torch.cuda.is_available()
):
    pytest.skip("needs a ROCm GPU on Linux", allow_module_level = True)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")

BODY = f"""
import importlib.util, json, os, shutil, sys
import torch

def hip_files():
    with open("/proc/self/maps") as f:
        paths = {{l.split()[-1] for l in f if "libamdhip64" in l and "/" in l}}
    return sorted({{(os.stat(p).st_dev, os.stat(p).st_ino) for p in paths if os.path.exists(p)}})

(torch.arange(8, device = "cuda") * 2).sum().item()
mapped = hip_files()
with open("/proc/self/maps") as f:
    real = sorted({{l.split()[-1] for l in f if "libamdhip64" in l and "/" in l}})[0]
# A second copy of the runtime under the unversioned soname, found first on the search path, as a system ROCm is.
shutil.copy(real, os.path.join(os.environ["SECOND_HIP_DIR"], "libamdhip64.so"))
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
identity = shim._driver_identity(True)
(torch.arange(8, device = "cuda") * 2).sum().item()
torch.cuda.synchronize()
print("OUT " + json.dumps({{"identity": identity, "before": len(mapped), "after": len(hip_files()), "real": real}}))
"""


def test_driver_identity_opens_no_second_hip_runtime(tmp_path):
    second = tmp_path / "second"
    second.mkdir()
    env = dict(os.environ)
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(second), torch_lib]
        + [p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    )
    env["SECOND_HIP_DIR"] = str(second)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(BODY)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    print(proc.stdout[-4000:], proc.stderr[-4000:])
    assert proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr[-2000:]}"
    out = json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    assert out["after"] == out["before"], out
    if any(os.path.exists(f"/sys/module/amdgpu/{name}") for name in ("version", "srcversion")):
        assert out["identity"] and out["identity"].startswith("api"), out
