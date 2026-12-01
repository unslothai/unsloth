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


def test_status_reads_the_legacy_vae_conv_direct_flag(tmp_path):
    # sd.cpp's legacy --vae-conv-direct turns the VAE direct conv on (and Studio leaves the policy to it).
    qwen = detect_family("unsloth/Qwen-Image-2512-GGUF")
    state = SimpleNamespace(
        offload_flags = ("--backend", "MTL0", "--vae-conv-direct"),
        server = SimpleNamespace(binary = _binary(tmp_path)),
        native_speed = "off",
        family = qwen,
    )
    got = _backend()._metal_vae_conv_status(state)["metal_vae_conv_direct"]
    assert got["enabled"] is True and "--vae-conv-direct" in got["reason"]


def test_status_reads_a_user_diffusion_conv_direct_flag(tmp_path):
    # A user --diffusion-conv-direct suppresses Studio's VAE flag, so the VAE stays on sd.cpp's auto (im2col).
    klein = detect_family("unsloth/FLUX.2-klein-4B-GGUF")
    state = SimpleNamespace(
        offload_flags = ("--diffusion-conv-direct",),
        server = SimpleNamespace(binary = _binary(tmp_path)),
        native_speed = "off",
        family = klein,
    )
    got = _backend()._metal_vae_conv_status(state)["metal_vae_conv_direct"]
    assert got["enabled"] is False and "--diffusion-conv-direct" in got["reason"]


def test_status_is_off_when_the_build_does_not_list_conv_direct(tmp_path):
    klein = detect_family("unsloth/FLUX.2-klein-4B-GGUF")
    binary = _binary(tmp_path, help_text = _OLD_HELP)
    state = SimpleNamespace(
        offload_flags = (), server = SimpleNamespace(binary = binary), native_speed = "off", family = klein
    )
    got = _backend()._metal_vae_conv_status(state)["metal_vae_conv_direct"]
    assert got["enabled"] is False and "--conv-direct" in got["reason"]


@pytest.mark.parametrize("paravirtual", [False, True])
@pytest.mark.parametrize("speed", ["off", "default", "max"])
@pytest.mark.parametrize(
    "family_repo", ["unsloth/FLUX.2-klein-4B-GGUF", "unsloth/Qwen-Image-2512-GGUF"]
)
@pytest.mark.parametrize(
    "offload",
    [
        (),
        ("--backend", "MTL0"),
        ("--backend", "MTL0", "--vae-conv-direct"),
        ("--backend", "MTL0", "--diffusion-conv-direct"),
        ("--conv-direct", "off"),
        ("--conv-direct", "auto,vae=on"),
        ("--vae-on-cpu",),
    ],
)
@pytest.mark.parametrize("env", [{}, {_ENV: "1"}, {_ENV: "0"}, {"UNSLOTH_SD_CPP_CONV_DIRECT": "1"}])
@pytest.mark.parametrize("help_text", [_HELP, _OLD_HELP], ids = ["conv_direct_build", "old_build"])
def test_status_matches_the_launch_argv(
    tmp_path, monkeypatch, paravirtual, speed, family_repo, offload, env, help_text
):
    monkeypatch.setattr(sd_cpp_args, "metal_is_paravirtual", lambda: paravirtual)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    family = detect_family(family_repo)
    family_default = bool(getattr(family, "sd_cpp_metal_vae_conv_direct", False))
    binary = _binary(tmp_path, help_text = help_text)
    cmd = _argv(binary, offload, speed, family_default)
    state = SimpleNamespace(
        offload_flags = offload,
        server = SimpleNamespace(binary = binary),
        native_speed = speed,
        family = family,
    )
    got = _backend()._metal_vae_conv_status(state).get("metal_vae_conv_direct")
    if got is None:
        # Status omits the field off Metal; the argv must not carry the Metal VAE flag either.
        assert not sd_cpp_args._runs_on_apple_metal(offload)
        return
    assert got["enabled"] is _vae_direct_in_argv(cmd), (got, cmd)
