# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402
from utils import binary_scan  # noqa: E402

ENV = "LLAMA_SERVER_CKPT_MIN_SPAN"
SWITCH = "UNSLOTH_SERVER_CKPT_MIN_SPAN"
MODELS = ["inkling2", "inkling2_loop", "qwen35", "qwen4exp"]
WHOLE = ["--parallel", "2", "--flash-attn", "on", "-c", "262144", "-ngl", "-1", "--fit", "off"]


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for row in lc._PIN_OPT_INS:
        monkeypatch.delenv(row.switch, raising = False)
        monkeypatch.delenv(row.env, raising = False)
    monkeypatch.setattr(lc.sys, "platform", "linux")
    binary_scan.clear()
    yield
    binary_scan.clear()


def _build(
    path,
    name = "libllama-server-impl.so",
    keys = (ENV,),
    hip = "libggml-hip.so",
):
    path.mkdir(parents = True, exist_ok = True)
    (path / "llama-server").write_bytes(b"\x7fELF" + b"\0" * 64)
    for lib in (hip, "libllama.so"):
        (path / lib).write_bytes(b"x\0")
    (path / name).write_bytes(b"\x7fELF\0" + b"".join(k.encode() + b"\0" for k in keys))
    return str(path / "llama-server")


def _span(
    binary,
    arch = "qwen35",
    args = WHOLE,
    env = None,
    backend = "unified",
    gfx = "gfx1151",
    n_gpus = 1,
    **kw,
):
    env = dict(env or {})
    lc._pin_opt_in_env(
        [binary, "-m", "m.gguf", *args],
        env,
        architecture = arch,
        backend = backend,
        n_gpus = n_gpus,
        hip_arch = gfx,
        **kw,
    )
    return env.get(ENV)


@pytest.mark.parametrize("arch", MODELS)
@pytest.mark.parametrize("backend", ["rocm", "unified"])
def test_strix_halo(tmp_path, arch, backend):
    assert _span(_build(tmp_path / "impl"), arch, backend = backend) == "64"
    assert _span(_build(tmp_path / "one", "llama-server"), arch, backend = backend) == "64"


@pytest.mark.parametrize(
    "kw",
    [
        {"gfx": "gfx1201"},
        {"gfx": "gfx1200"},
        {"gfx": "gfx1100"},
        {"gfx": None},
        {"backend": "cuda", "gfx": None},
        {"backend": "vulkan"},
        {"backend": "metal", "gfx": None},
        {"n_gpus": 2},
        {"args": [*WHOLE, "--n-cpu-moe", "4"]},
        {"args": ["--parallel", "2", "--fit", "on", "--moe-cache-mib", "auto"]},
        {"args": ["-ngl", "0", "--fit", "off"]},
        {"arch": "gemma4"},
        {"arch": "qwen35moe"},
        {"arch": "lfm2moe"},
        {"arch": "nemotron_h_moe"},
    ],
    ids = str,
)
def test_what_was_not_measured_keeps_the_library_default(tmp_path, kw):
    assert _span(_build(tmp_path), **kw) is None


def test_older_builds(tmp_path):
    assert _span(_build(tmp_path, keys = ("LLAMA_SERVER_LM_TAIL_MERGE",))) is None


@pytest.mark.parametrize(
    "arch, value",
    [
        ("inkling2", "64"),
        ("inkling2_loop", "64"),
        ("qwen35", "64"),
        ("qwen4exp", None),
        ("gemma4", None),
    ],
)
def test_windows(tmp_path, monkeypatch, arch, value):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _span(_build(tmp_path, "llama-server-impl.dll", hip = "ggml-hip.dll"), arch) == value


def test_macos(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "darwin")
    assert _span(_build(tmp_path)) is None


def test_turning_it_off_and_a_value_of_the_user(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    assert _span(binary, env = {ENV: "0"}) == "0"
    assert _span(binary, env = {ENV: "128,8"}) == "128,8"
    monkeypatch.setenv(SWITCH, "off")
    assert _span(binary) is None


SPILLED = ["--parallel", "2", "--fit", "on", "--moe-cache-mib", "auto"]


@pytest.mark.parametrize(
    "arch, args, value",
    [
        ("inkling2", SPILLED, "64"),
        ("inkling2_loop", SPILLED, "64"),
        ("inkling2", WHOLE, None),
        ("inkling2", ["--fit", "on", "--moe-cache-mib", "0"], None),
        ("qwen35", SPILLED, None),
        ("qwen4exp", SPILLED, None),
    ],
)
def test_nvidia_on_linux_sets_it_for_a_spilled_inkling_only(
    tmp_path, monkeypatch, arch, args, value
):
    binary = _build(tmp_path)
    assert _span(binary, arch, args = args, backend = "cuda", gfx = None) == value
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _span(binary, arch, args = args, backend = "cuda", gfx = None) is None
