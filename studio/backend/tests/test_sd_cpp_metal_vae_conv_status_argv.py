# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Metal VAE direct conv status must describe the argv sd.cpp is launched with, and a macOS VM (paravirtual Metal
GPU) never takes the implicit GEMM kernel, even when ``--backend MTL0`` puts sd.cpp on Metal explicitly."""

from __future__ import annotations

import json
import stat
import sys
from types import SimpleNamespace

import pytest

import core.inference.sd_cpp_args as sd_cpp_args
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_args import (
    SdCppModelFiles,
    build_sd_cpp_server_command,
    native_speed_flags,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason = "fake sd.cpp binaries are shell scripts"
)

_HELP = (
    "  --diffusion-conv-direct   deprecated; use --conv-direct auto,diffusion=on,controlnet=on\n"
    "  --conv-direct             on|off|auto or diffusion/vae/controlnet assignments (default: auto)\n"
)
_OLD_HELP = "  --diffusion-fa   use flash attention\n"
GEMM_TAG = "master-982-0518b34-u9213d05"
_ENV = "UNSLOTH_SD_CPP_METAL_VAE_CONV_DIRECT"


def _binary(
    tmp_path,
    tag = GEMM_TAG,
    help_text = _HELP,
):
    root = tmp_path / f"{tag}_{len(help_text)}"
    root.mkdir(exist_ok = True)
    (root / ".unsloth-sd-cpp-install.json").write_text(json.dumps({"tag": tag}))
    path = root / "sd-server"
    path.write_text("#!/bin/sh\ncat <<'EOF'\n" + help_text + "EOF\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _clear_caches():
    sd_cpp_args._conv_direct_in_help.cache_clear()
    sd_cpp_args._installed_sd_cpp_tag.cache_clear()


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in ("UNSLOTH_SD_CPP_CONV_DIRECT", _ENV, "UNSLOTH_DIFFUSION_SD_CPP_MMAP"):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.setattr(sd_cpp_args, "apple_silicon_machine", lambda: True)
    monkeypatch.setattr(sd_cpp_args, "metal_is_paravirtual", lambda: False)
    _clear_caches()
    yield
    _clear_caches()


def _backend():
    from core.inference.sd_cpp_backend import SdCppDiffusionBackend

    backend = SdCppDiffusionBackend.__new__(SdCppDiffusionBackend)
    backend._engine = None
    return backend


def _argv(binary, offload, speed, family_default):
    return build_sd_cpp_server_command(
        binary = binary,
        files = SdCppModelFiles(diffusion_model = "/m/x.gguf", vae = "/m/vae.safetensors"),
        host = "127.0.0.1",
        port = 1234,
        offload = list(offload),
        native_speed = speed,
        accelerator = "metal",
        metal_vae_conv_direct = family_default,
    )


def _vae_direct_in_argv(cmd):
    if "--vae-conv-direct" in cmd:
        return True
    if "--conv-direct" in cmd:
        value = cmd[cmd.index("--conv-direct") + 1]
        return value == "on" or "vae=on" in value.split(",")
    return False


@pytest.mark.parametrize("speed", ["off", "default", "max"])
@pytest.mark.parametrize("opt", [None, "1"])
@pytest.mark.parametrize(
    "backend_args", [["--backend", "MTL0"], ["--backend", "diffusion=MTL0,vae=MTL0"]]
)
def test_paravirtual_mac_with_an_explicit_metal_backend_keeps_im2col(
    tmp_path, monkeypatch, speed, opt, backend_args
):
    monkeypatch.setattr(sd_cpp_args, "metal_is_paravirtual", lambda: True)
    if opt:
        monkeypatch.setenv(_ENV, opt)
    binary = _binary(tmp_path)
    flags = native_speed_flags(speed, backend_args, "metal", binary, metal_vae_conv_direct = True)
    assert "off,vae=on" not in flags, flags
    on, reason = sd_cpp_args.metal_vae_conv_direct_decision(backend_args, binary, True)
    assert on is False and "paravirtual" in reason


def test_paravirtual_mac_force_still_overrides(tmp_path, monkeypatch):
    # ``=force`` is the documented escape hatch; it keeps working inside a VM.
    monkeypatch.setattr(sd_cpp_args, "metal_is_paravirtual", lambda: True)
    monkeypatch.setenv(_ENV, "force")
    binary = _binary(tmp_path)
    assert native_speed_flags("off", ["--backend", "MTL0"], "metal", binary) == [
        "--conv-direct",
        "off,vae=on",
    ]


def test_physical_mac_with_an_explicit_metal_backend_is_unchanged(tmp_path):
    binary = _binary(tmp_path)
    assert native_speed_flags("off", ["--backend", "MTL0"], "metal", binary, True) == [
        "--conv-direct",
        "off,vae=on",
    ]
