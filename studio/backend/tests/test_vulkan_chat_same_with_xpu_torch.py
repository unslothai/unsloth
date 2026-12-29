# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An update can move an Intel Arc host from CPU to XPU torch (#28205). GGUF chat runs on Vulkan there and must not notice."""

import importlib
import io
import sys
from pathlib import Path

import _launch_plan_harness as H
import pytest

_STUDIO = Path(__file__).resolve().parents[2]
_ARC = {
    "igpu": True,
    "card": "Intel(R) Arc(tm) Graphics (MTL)",
    "total_mib": 48000,
    "free_mib": 42000,
}
_MODELS = ("qwen4_35b_a3b_q4kxl", "gemma4_26b_a4b_q4kxl", "qwen38_27b_q4kxl")


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_llama_server_launch_is_the_same(tmp_path):
    profiles = {"arc": _ARC, "arc_xpu": {**_ARC, "torch_xpu": True}}
    cells = [f"vulkan-linux|{model}|v16|g4|r64|" for model in _MODELS]
    ((plans),) = H.plan_variants(
        tmp_path, [([cell + name for cell in cells for name in profiles], {})], profiles
    )
    for cell in cells:
        cpu, xpu = plans[cell + "arc"], plans[cell + "arc_xpu"]
        assert cpu[0]["torch_device"] == "cpu" and xpu[0]["torch_device"] == "xpu"
        assert cpu[2] == xpu[2]
        assert cpu[0]["env_added"] == xpu[0]["env_added"]


@pytest.mark.parametrize("name", ["install_llama_prebuilt", "install_whisper_prebuilt"])
def test_the_runtime_choice_is_the_same(monkeypatch, tmp_path, name):
    monkeypatch.syspath_prepend(str(_STUDIO))
    llama = importlib.import_module("install_llama_prebuilt")
    whisper = importlib.import_module("install_whisper_prebuilt")
    vendor = tmp_path / "vendor"
    vendor.write_text("0x8086\n")
    real_glob = llama.glob.glob
    monkeypatch.setattr(
        llama.glob,
        "glob",
        lambda pattern, **kw: [str(vendor)]
        if pattern == "/sys/class/drm/card*/device/vendor"
        else real_glob(pattern, **kw),
    )
    monkeypatch.setattr(llama.platform, "system", lambda: "Linux")
    monkeypatch.setattr(llama.platform, "machine", lambda: "x86_64")
    # This machine's own NVIDIA or AMD card must not answer.
    monkeypatch.setattr(llama.shutil, "which", lambda *_a, **_k: None)
    monkeypatch.setattr(llama, "nvidia_library_inventory", lambda *_a, **_k: None)
    real_isdir = llama.os.path.isdir
    monkeypatch.setattr(
        llama.os.path,
        "isdir",
        lambda path: not str(path).startswith(
            ("/proc/driver/nvidia", "/sys/class/kfd", "/opt/rocm")
        )
        and real_isdir(path),
    )
    for var in ("UNSLOTH_LLAMA_CPP_BACKEND", "UNSLOTH_FORCE_VULKAN"):
        monkeypatch.delenv(var, raising = False)
    answers = []
    for label in ("2.11.0+cpu", "2.10.0+xpu"):
        site = tmp_path / label
        (site / "torch").mkdir(parents = True)
        (site / "torch" / "__init__.py").write_text("")
        (site / "torch" / "version.py").write_text(
            f"__version__ = '{label}'\ncuda = None\nhip = None\n"
        )
        with monkeypatch.context() as m:
            m.delitem(sys.modules, "torch", raising = False)
            m.syspath_prepend(str(site))
            m.setattr(sys, "stderr", io.StringIO())
            if name == "install_llama_prebuilt":
                host = llama.detect_host()
                routed = llama._route_to_vulkan_prebuilt(
                    host, "unslothai/llama.cpp", "latest", force_cpu = False
                )
                assert "installing the Vulkan" in sys.stderr.getvalue()
                answers.append((host, routed))
            else:
                (tmp_path / "libggml-vulkan.so").write_bytes(b"")
                m.setattr(whisper, "installed_llama_runtime", lambda: (tmp_path, {}))
                host = whisper.detect_host()
                answers.append(whisper.resolve_backend(host, None, cpu_fallback = False))
                assert answers[-1] == "vulkan"
    assert answers[0] == answers[1]
