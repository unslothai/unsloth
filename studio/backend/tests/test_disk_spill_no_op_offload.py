# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A MoE that pages its experts from disk launches with --no-op-offload: op offload uploads every
host expert per prompt micro-batch, so prefill re-reads the whole spill from disk and never ends."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

import core.inference.llama_cpp as lc

from .test_llama_cpp_placement import _REAL_POPEN, _launch_auto_8k, _spilled_moe_backend

SWITCH = "UNSLOTH_DISK_SPILL_OP_OFFLOAD"
_SPILL_MSG = "About 26 GB of this model does not fit in GPU memory and would run from system RAM."


@pytest.fixture(autouse = True)
def _no_switch(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)


def _backend(
    tmp_path,
    *,
    moe = True,
    pages = True,
    discrete = True,
    flag_known = True,
):
    # Bazzite field case: RX 9060 XT 16 GB, a qwen35moe GGUF bigger than VRAM plus usable RAM.
    backend, gguf, _sidecar = _spilled_moe_backend(
        tmp_path, card_mib = 16 * 1024, moe = moe, architecture = "qwen35moe", loop_count = None
    )
    backend._launch_host_shortfall_message = lambda *a, **k: _SPILL_MSG if pages else None
    backend._discrete_gpu_for_expert_spill = lambda *a, **k: discrete
    caps = backend.probe_server_capabilities()
    flags = dict(caps.get("flags") or {})
    if flag_known:
        flags["--no-op-offload"] = "whether to offload host tensor operations to device"
        flags["--op-offload"] = flags["--no-op-offload"]
    backend.probe_server_capabilities = lambda _binary = None: {**caps, "flags": flags}
    return backend, gguf


def test_a_moe_that_pages_from_disk_turns_op_offload_off(tmp_path):
    backend, gguf = _backend(tmp_path)
    cmd = _launch_auto_8k(backend, gguf)["cmd"]
    assert cmd.count("--no-op-offload") == 1
    assert "does not fit in GPU memory" in (backend.last_load_warning or "")


@pytest.mark.parametrize(
    "kw",
    [
        dict(pages = False),  # fits VRAM + usable RAM: op offload stays the fast path
        dict(moe = False),  # dense layers on the CPU read every weight either way
        dict(discrete = False),  # unified memory has no upload to skip
        dict(flag_known = False),  # a build without the flag would refuse it
    ],
    ids = ["fits", "dense", "unified", "old-build"],
)
def test_op_offload_is_left_alone_otherwise(tmp_path, kw):
    backend, gguf = _backend(tmp_path, **kw)
    assert "--no-op-offload" not in _launch_auto_8k(backend, gguf)["cmd"]


@pytest.mark.parametrize("extra", [["--op-offload"], ["--no-op-offload"]])
def test_the_users_op_offload_flag_wins(tmp_path, extra):
    backend, gguf = _backend(tmp_path)
    cmd = _launch_auto_8k(backend, gguf, extra_args = extra)["cmd"]
    assert cmd.count("--no-op-offload") == extra.count("--no-op-offload")
    assert cmd.count("--op-offload") == extra.count("--op-offload")


def test_the_switch_keeps_op_offload(tmp_path, monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    backend, gguf = _backend(tmp_path)
    assert "--no-op-offload" not in _launch_auto_8k(backend, gguf)["cmd"]


def test_the_warning_opt_out_still_gets_the_flag(tmp_path, monkeypatch):
    """UNSLOTH_ALLOW_HOST_OFFLOAD=1 hides the advisory; the weights still page from disk."""
    monkeypatch.setenv("UNSLOTH_ALLOW_HOST_OFFLOAD", "1")
    backend, gguf = _backend(tmp_path)
    real = backend._launch_host_shortfall_message
    backend._launch_host_shortfall_message = lambda *a, honor_opt_out = True, **k: (
        None if honor_opt_out else real(*a, **k)
    )
    assert "--no-op-offload" in _launch_auto_8k(backend, gguf)["cmd"]


def test_a_retry_on_fewer_gpus_that_starts_paging_gets_the_flag(tmp_path, monkeypatch):
    backend, gguf, _sidecar = _spilled_moe_backend(
        tmp_path, card_mib = 16 * 1024, architecture = "qwen35moe", loop_count = None, n_cards = 2
    )
    caps = {**backend.probe_server_capabilities(), "flags": {"--no-op-offload": ""}}
    backend.probe_server_capabilities = lambda _binary = None: caps
    backend._launch_host_shortfall_message = lambda _cmd, rows, *a, **k: (
        _SPILL_MSG if len(rows) == 1 else None
    )
    backend._select_gpus = lambda *a, **k: ([0], True)
    monkeypatch.setattr(lc.LlamaCppBackend, "_arch_crash_retry_gpu_ids", lambda *a: [1])
    monkeypatch.setattr(lc.LlamaCppBackend, "_unpinned_arch_crash_retry", lambda *a: ([0], [1]))
    spawned = []

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        spawned.append(list(cmd))
        rc = 1 if len(spawned) == 1 else None
        proc = MagicMock(pid = 2**31 - 1, stdout = (), returncode = rc)
        proc.poll.return_value = rc
        return proc

    def health(*_a, **_k):
        if len(spawned) == 1:
            backend._stdout_lines = ["ROCm error: device kernel image is invalid"]
        return len(spawned) > 1

    backend._wait_for_health = health
    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        assert backend.load_model(
            lc.GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 8192)
        )
    first, retry = spawned
    assert "--no-op-offload" not in first
    assert retry.count("--no-op-offload") == 1


def test_the_helper_skips_the_expert_cache():
    caps = {"flags": {"--no-op-offload": ""}}
    on = dict(experts_page_from_disk = True, env = {})
    assert lc._disk_spill_op_offload_flags(["--fit", "on"], caps, **on) == ["--no-op-offload"]
    assert lc._disk_spill_op_offload_flags(["--moe-cache-mib", "auto"], caps, **on) == []
    env_cache = {**on, "env": {"LLAMA_ARG_MOE_CACHE_MIB": "auto"}}
    assert lc._disk_spill_op_offload_flags(["--fit", "on"], caps, **env_cache) == []
    # A cache set to 0 is off, so the experts still page through op offload.
    assert lc._disk_spill_op_offload_flags(["--moe-cache-mib", "0"], caps, **on) == [
        "--no-op-offload"
    ]
    assert lc._disk_spill_op_offload_flags(["--op-offload=1"], caps, **on) == []
