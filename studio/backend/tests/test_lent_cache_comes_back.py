# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from pathlib import Path

import pytest

import core.inference.llama_cpp as lc

FREE16 = (15909,)
RETURNS = {
    "LLAMA_KV_LEND_KEEP": "2",
    "LLAMA_KV_LEND_SHRINK": "1",
    "LLAMA_KV_LEND_SHRINK_FIRST": "1",
}
LENDS = {"LLAMA_KV_LEND": "20480", "LLAMA_SHARE_COMPUTE_BUFFERS": "0"}
SWITCH = "UNSLOTH_KV_LEND_KEEP"


def _build(path: Path, keeps = True) -> str:
    path.mkdir(exist_ok = True)
    parts = [b"LLAMA_KV_LEND", lc._KV_LEND_FREE_KEEP_MARKER]
    parts += [b"LLAMA_KV_LEND_KEEP", lc._KV_LEND_KEEP_MARKER] if keeps else []
    data = b"\x7fELF" + b"\0" * 32 + b"".join(p + b"\0" for p in parts) + b"\0" * 32
    for name in ("libllama.so", "llama.dll"):
        (path / name).write_bytes(data)
    (path / "llama-server").write_bytes(b"\x7fELF" + b"\0" * 64)
    return str(path / "llama-server")


def _env(
    binary,
    *,
    arch = "inkling2",
    backend = "cuda",
    free = FREE16,
    env = None,
):
    env = dict(env or {})
    args = ["-m", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "-c", "207360", "--moe-cache-mib", "auto"]
    lc._pin_opt_in_env(
        [binary, *args],
        env,
        architecture = arch,
        backend = backend,
        n_gpus = 1,
        gpu_free_mib = free,
    )
    return {k: v for k, v in env.items() if k in {**RETURNS, **LENDS}}


@pytest.fixture(autouse = True)
def _plain(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    for name in ("UNSLOTH_KV_LEND", SWITCH):
        monkeypatch.delenv(name, raising = False)


@pytest.mark.parametrize("arch", ["inkling2", "inkling2_loop"])
def test_inkling_gets_its_cache_back(tmp_path, arch):
    assert _env(_build(tmp_path), arch = arch) == {**LENDS, **RETURNS}


@pytest.mark.parametrize(
    "kw", [{"free": (24000,)}, {"free": (12000,)}, {"backend": "rocm"}, {"backend": "vulkan"}]
)
def test_launches_that_lend_nothing_stay(tmp_path, kw):
    assert _env(_build(tmp_path), **kw) == {}


@pytest.mark.parametrize("switch", [None, "on"])
def test_windows_keeps_its_launch(tmp_path, monkeypatch, switch):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    if switch:
        monkeypatch.setenv(SWITCH, switch)
    assert _env(_build(tmp_path)) == LENDS


@pytest.mark.parametrize("switch", [None, "on"])
def test_wsl2_keeps_its_launch(tmp_path, monkeypatch, switch):
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    if switch:
        monkeypatch.setenv(SWITCH, switch)
    assert _env(_build(tmp_path)) == LENDS


def test_older_builds_and_the_switches(tmp_path, monkeypatch):
    assert _env(_build(tmp_path / "old", keeps = False)) == LENDS
    binary = _build(tmp_path / "new")
    monkeypatch.setenv(SWITCH, "off")
    assert _env(binary) == LENDS
    monkeypatch.delenv(SWITCH)
    monkeypatch.setenv("UNSLOTH_KV_LEND", "off")
    assert _env(binary) == {}


def test_values_set_by_hand_stay(tmp_path):
    binary = _build(tmp_path)
    assert _env(binary, env = {"LLAMA_KV_LEND_KEEP": "0"}) == {**LENDS, "LLAMA_KV_LEND_KEEP": "0"}
    assert _env(binary, env = {"LLAMA_KV_LEND": "0"}) == {"LLAMA_KV_LEND": "0"}


@pytest.mark.parametrize("link, switch", [(15.752, None), (31.5, "on")])
def test_prompt_groups_keep_the_launch_they_were_timed_in(tmp_path, monkeypatch, link, switch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    for name in ("UNSLOTH_MOE_GROUPS", "UNSLOTH_MOE_PROMPT_ONE_PASS"):
        monkeypatch.delenv(name, raising = False)
    binary = _build(tmp_path)
    with open(tmp_path / "libllama.so", "ab") as lib:
        lib.write(b"LLAMA_PROMPT_ONE_PASS_MIN\0" + lc._PROMPT_LEND_REPAIRED_MARKER + b"\0")

    def launch(chats, gbps):
        env = {}
        cmd = [binary, "-m", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "-c", "207360", "--parallel", chats]
        cmd += ["--moe-cache-mib", "auto", "--load-mode", "none", "--ubatch-size", "2048"]
        cmd += ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
        lc._pin_opt_in_env(
            cmd,
            env,
            architecture = "inkling2",
            backend = "cuda",
            n_gpus = 1,
            gpu_free_mib = FREE16,
            cuda_sm = 120,
            link_gbps = gbps,
        )
        return "LLAMA_PROMPT_ONE_PASS_MIN" in env, "LLAMA_KV_LEND_KEEP" in env

    assert launch("2", 31.5) == (False, True)
    if switch:
        monkeypatch.setenv("UNSLOTH_MOE_PROMPT_ONE_PASS", switch)
    assert launch("2", link) == (True, False)
    assert launch("1", link) == (False, True)


def _radeon(
    path,
    chip = "gfx1200",
    hip = b"GGML_HIP_LENDABLE",
    env = None,
    waits = True,
):
    binary = _build(path)
    if waits:
        with open(path / "libllama.so", "ab") as lib:
            lib.write(b"LLAMA_MOE_PROMPT_JOIN\0")
    (path / "libggml-hip.so").write_bytes(b"\x7fELF" + b"\0" * 32 + hip + b"\0" * 32)
    env = dict(env or {})
    model = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    lc._pin_opt_in_env(
        [binary, "-m", model, "-c", "170496", "--moe-cache-mib", "auto"],
        env,
        architecture = "qwen4exp",
        backend = "rocm",
        n_gpus = 1,
        gpu_free_mib = FREE16,
        hip_arch = chip,
    )
    return {k: v for k, v in env.items() if k in {**RETURNS, **LENDS, "GGML_HIP_LENDABLE": ""}}


def test_qwen4_on_an_rx_9060_xt_gets_its_cache_back(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    assert _radeon(tmp_path) == {**LENDS, **RETURNS, "GGML_HIP_LENDABLE": "1"}
    assert _radeon(tmp_path, hip = b"GGML_HIP") == LENDS
    assert _radeon(tmp_path, waits = False) == LENDS
    own = {"LLAMA_KV_LEND_KEEP": "0"}
    assert _radeon(tmp_path, env = own) == {**LENDS, **own}
    own = {"GGML_HIP_LENDABLE": "0"}  # without it the other three do nothing useful
    assert _radeon(tmp_path, env = own) == {**LENDS, **own}
    for chip in ("gfx1201", "gfx1101", None):
        assert _radeon(tmp_path, chip = chip) == LENDS
    monkeypatch.setenv(SWITCH, "off")
    assert _radeon(tmp_path) == LENDS
    monkeypatch.delenv(SWITCH)
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert _radeon(tmp_path) == LENDS
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert _radeon(tmp_path) == LENDS
