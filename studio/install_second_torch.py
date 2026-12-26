# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A second venv with the other GPU vendor's torch, for a mixed NVIDIA + AMD host (#12248).

install.sh runs this with the main venv's Python when UNSLOTH_SECOND_VENDOR_TORCH=1. It creates
<studio root>/unsloth_studio_<rocm|cuda>, then runs itself in there, so install_python_stack picks
and repairs that torch exactly as it does for a main venv. Nothing runs jobs in it yet.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_OTHER = {"cuda": "rocm", "rocm": "cuda"}
_MARKER = ".unsloth-second-torch"
# The main venv's choices and the caller's import path, which must not steer the second venv.
_DROPPED_ENV = (
    "PYTHONPATH",
    "PYTHONHOME",
    "UNSLOTH_TORCH_INDEX_URL",
    "UNSLOTH_TORCH_INDEX_FAMILY",
    "UNSLOTH_ROCM_TORCH_INSTALLED",
)


def _probe(python: "str | Path", code: str) -> str:
    try:
        out = subprocess.run(
            [str(python), "-I", "-c", code], capture_output = True, text = True, timeout = 300
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def _torch_vendor(python: "str | Path") -> str:
    """The vendor of the torch this Python imports: "rocm", "cuda" or ""."""
    return _probe(
        python,
        "import torch; print('rocm' if torch.version.hip else 'cuda' if torch.version.cuda else '')",
    )


def _install_torch(vendor: str) -> None:
    """Runs inside the second venv."""
    # PYTHONSAFEPATH keeps the script's directory off sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import install_python_stack as stack

    stack.USE_UV = stack._bootstrap_uv()
    if vendor == "rocm":
        # The marker holds what the main install keeps in its manifest: which bitsandbytes was
        # installed. Without it every run downloads the wheel again.
        marker = Path(sys.prefix) / _MARKER
        try:
            stack._PASS_EVIDENCE = dict(json.loads(marker.read_text(encoding = "utf-8")))
        except (OSError, ValueError, TypeError):
            stack._PASS_EVIDENCE = {}
        stack._ensure_rocm_torch()
        record = {
            "bnb_rocm": stack._BNB_ROCM_PASS_PROVENANCE,
            "bnb_rocm_asset": stack._BNB_ROCM_PASS_ASSET,
        }
        marker.write_text(json.dumps(record), encoding = "utf-8")
        return
    if not stack._has_usable_nvidia_gpu():
        return
    if _torch_vendor(sys.executable) == "cuda":
        stack._ensure_cuda_torch()
        return
    index_url = stack._detect_cuda_torch_index_url()
    if index_url is not None:
        specs = stack._cuda_repair_torch_specs(index_url, stack._CUDA_TORCH_PKG_SPEC)
        # Forced: a torch that no longer imports can still have metadata that satisfies the specs.
        stack.pip_install(
            "CUDA torch", "--force-reinstall", *specs, "--index-url", index_url, constrain = False
        )


def build(root: Path) -> int:
    main_vendor = _torch_vendor(sys.executable)
    vendor = _OTHER.get(main_vendor)
    if vendor is None:
        print("   the main venv has no CUDA or ROCm torch to pair with; skipping the second venv")
        return 1
    venv = root / f"unsloth_studio_{vendor}"
    python = venv / "bin" / "python"
    if os.path.lexists(venv) and not (venv / _MARKER).is_file():
        print(f"   {venv} was not made by this installer; leaving it alone")
        return 1
    version = "import sys; print(sys.version_info[:2])"
    if venv.exists() and _probe(python, version) != str(sys.version_info[:2]):
        shutil.rmtree(venv)
    # An existing venv is updated in place: a failed download leaves its torch installed.
    fresh = not venv.exists()
    if fresh:
        # --seed: the ROCm bitsandbytes wheel needs pip.
        cmd = ["uv", "venv", "-q", "--seed", "--python", sys.executable, str(venv)]
        try:
            subprocess.run(cmd, check = True)
        except BaseException:
            # Unmarked, it would read as somebody else's directory on the next run.
            shutil.rmtree(venv, ignore_errors = True)
            raise
        (venv / _MARKER).touch()
    env = {k: v for k, v in os.environ.items() if k not in _DROPPED_ENV}
    env["UNSLOTH_TORCH_BACKEND"] = vendor
    env["UNSLOTH_FORCE_ROCM_TORCH"] = "1" if vendor == "rocm" else "0"
    subprocess.run([str(python), str(Path(__file__).resolve()), "--install", vendor], env = env)
    if _torch_vendor(python) != vendor:
        print(f"   no {vendor} PyTorch could be installed for this host")
        if fresh:
            shutil.rmtree(venv)
        return 1
    # Left over from before the main venv changed vendor.
    stale = root / f"unsloth_studio_{main_vendor}"
    if (stale / _MARKER).is_file():
        shutil.rmtree(stale)
    print(f"   {vendor} PyTorch is in {venv}")
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--install":
        _install_torch(sys.argv[2])
    else:
        try:
            sys.exit(build(Path(sys.argv[1])))
        except (OSError, subprocess.CalledProcessError) as exc:
            sys.exit(f"   could not build the second venv: {exc}")
