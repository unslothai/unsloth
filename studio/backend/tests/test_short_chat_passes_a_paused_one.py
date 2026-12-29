# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

from core.inference import llama_cpp as lc

ENV = "LLAMA_SERVER_PASS_PAUSED"
N = "512"


def _spawn(
    tmp_path,
    *args,
    env = None,
    marker = True,
    model = "Qwen3.5-9B-UD-Q4_K_XL.gguf",
    gpu = "cuda",
    sms = (75,),
):
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF server\0" + (ENV.encode() + b"\0" if marker else b""))
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._preempt_ram_studio = backend._kv_resident_plan = None
    backend._mtp_draft_gpu_backend = lambda binary = None: gpu
    backend._cuda_compute_caps = lambda: dict(enumerate(sms))
    env = dict(env or {})
    argv = [str(server), "-m", model, "-c", "65536", "--kv-unified", *args]
    assert backend._reconcile_kv_parking(list(argv), env) == argv
    return env.get(ENV)


@pytest.fixture(autouse = True)
def _x86(monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)


@pytest.mark.parametrize("slots, forced", [("4", N), ("3", N), ("2", None), ("1", None)])
def test_a_free_slot_is_needed(tmp_path, slots, forced):
    on = {"UNSLOTH_PASS_PAUSED": "1"}
    assert _spawn(tmp_path, "--parallel", slots, env = on) == forced
    assert _spawn(tmp_path, "--parallel", slots) == (N if slots == "4" else None)


def test_not_beside_parking_or_split_memory(tmp_path):
    four = ("--parallel", "4")
    assert _spawn(tmp_path, *four, "--preempt-ram", "2048") is None
    assert _spawn(tmp_path, *four, env = {"LLAMA_ARG_PREEMPT_RAM": "2048"}) is None
    assert _spawn(tmp_path, *four, "--preempt-ram", "0") == N
    assert _spawn(tmp_path, *four, "--no-kv-unified") is None


def test_an_older_server_and_the_users_own_value(tmp_path):
    four = ("--parallel", "4")
    assert _spawn(tmp_path, *four, marker = False) is None
    assert _spawn(tmp_path, *four, env = {ENV: "0"}) == "0"
    assert _spawn(tmp_path, *four, env = {ENV: "4096"}) == "4096"
    assert _spawn(tmp_path, *four, env = {"UNSLOTH_PASS_PAUSED": "0"}) is None


def test_only_the_measured_launches(tmp_path, monkeypatch):
    four = ("--parallel", "4")
    on = {"UNSLOTH_PASS_PAUSED": "1"}
    for sm in (75, 89, 120):
        assert _spawn(tmp_path, *four, sms = (sm,)) == N
    for other in (
        dict(model = "Qwen3.5-0.8B-UD-Q4_K_XL.gguf"),
        dict(sms = (86,)),
        dict(sms = (75, 75)),
        dict(sms = ()),
    ):
        assert _spawn(tmp_path, *four, **other) is None
        assert _spawn(tmp_path, *four, **other, env = on) == N
    assert _spawn(tmp_path, *four, gpu = "rocm") is None
    assert _spawn(tmp_path, *four, gpu = "vulkan", env = on) == N
    assert _spawn(tmp_path, *four, "--spec-type", "draft-mtp") is None
    assert _spawn(tmp_path, *four, "--spec-type", "ngram-mod") == N
    for name, value in (("_is_wsl", True), ("_x86_64_linux", False)):
        monkeypatch.setattr(lc, name, lambda value = value: value)
        assert _spawn(tmp_path, *four) is None
    assert _spawn(tmp_path, "--parallel", "2", env = on) is None
