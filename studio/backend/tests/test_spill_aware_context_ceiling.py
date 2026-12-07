# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A hand-set context on a MoE whose routed experts spill: --fit offloads the experts to host first,
so the UI ceiling and the overcommit notice price the spilled plan, as Auto does."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402, I001
from test_llama_cpp_placement import (  # noqa: F401, E402 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

GIB = 1024**3
_NATIVE = 1048576
_TENSORS = {"token_embd.weight": int(0.25 * GIB), "output.weight": int(0.4 * GIB)}


def _load(
    tmp_path,
    *,
    n_ctx,
    size_gib = 33,
    expert_gib = 20,
    moe = True,
    kv_per_cell = 25 * 1024,
    nextn = 0,
    **load_kwargs,
):
    tmp_path.mkdir(parents = True, exist_ok = True)
    backend, gguf = placement._moe_backend(
        tmp_path, size_gib = size_gib, memory = [(0, 23_900, 24_576)], moe = moe
    )
    backend._context_length = _NATIVE
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * kv_per_cell
    backend._available_system_memory_mib = lambda: 64 * 1024
    backend._gguf_tensor_scan = lambda _path: (
        "qwen4exp",
        dict(_TENSORS),
        int(expert_gib * GIB) if moe else 0,
    )
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    if nextn:
        read = backend._read_gguf_metadata

        def read_with_head(path):
            read(path)
            backend._nextn_predict_layers = nextn

        backend._read_gguf_metadata = read_with_head
        caps.update(mtp_token = "draft-mtp", spec_draft_n_max_flag = "--spec-draft-n-max")
    backend.probe_server_capabilities = lambda _binary = None: caps
    cmd = placement._launch(backend, gguf, n_ctx = n_ctx, **load_kwargs)["cmd"]
    return backend, cmd


def _ctx(cmd):
    return int(cmd[cmd.index("-c") + 1])


@pytest.fixture
def _spill_aware_on(monkeypatch):
    monkeypatch.delenv("UNSLOTH_SPILL_AWARE_CEILING", raising = False)


def test_an_explicit_context_reports_the_spilled_ceiling_auto_uses(
    tmp_path, _moe_cache_host, _spill_aware_on
):
    auto, auto_cmd = _load(tmp_path / "auto", n_ctx = 0)
    explicit, cmd = _load(tmp_path / "explicit", n_ctx = 65536)

    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    assert _ctx(cmd) == 65536, cmd
    # Not the 8192 offload floor: the same ceiling Auto publishes and launches.
    assert explicit.max_context_length > lc._AUTO_OFFLOAD_CTX
    assert explicit.max_context_length == auto.max_context_length
    # Auto launches at that ceiling (less a ubatch step it may trade for prompt speed).
    assert 0 <= explicit.max_context_length - _ctx(auto_cmd) <= 256
    assert "does not fit in this GPU's memory" not in (explicit.last_load_warning or "")


@pytest.mark.parametrize(
    "kwargs",
    [dict(moe = False), dict(expert_gib = 0)],
    ids = ["dense", "experts_unpriced"],
)
def test_the_offload_floor_ceiling_stays_elsewhere(
    tmp_path, _moe_cache_host, _spill_aware_on, kwargs
):
    backend, cmd = _load(tmp_path, n_ctx = 65536, **kwargs)
    assert _ctx(cmd) == 65536, cmd
    assert backend.max_context_length == lc._AUTO_OFFLOAD_CTX


def test_the_kill_switch_restores_the_offload_floor_ceiling(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SPILL_AWARE_CEILING", "off")
    backend, cmd = _load(tmp_path, n_ctx = 65536)
    assert _ctx(cmd) == 65536, cmd
    assert backend.max_context_length == lc._AUTO_OFFLOAD_CTX


# Fits the card resident only at a short context; the spilled plan (experts on host) holds far more.
_RESIDENT_SHORT = dict(size_gib = 16, expert_gib = 13, kv_per_cell = 100 * 1024)


def _largest(warning):
    m = re.search(r"The largest that fits is ([\d,]+) tokens", warning or "")
    return int(m.group(1).replace(",", "")) if m else None


def test_no_overcommit_notice_while_the_spilled_plan_holds_the_context(
    tmp_path, _moe_cache_host, monkeypatch
):
    monkeypatch.setenv("UNSLOTH_SPILL_AWARE_CEILING", "off")
    old, old_cmd = _load(tmp_path / "old", n_ctx = 20480, **_RESIDENT_SHORT)
    resident_cap = _largest(old.last_load_warning)
    # The resident-only notice fires: the sweep that prices every weight in VRAM stops short.
    assert resident_cap is not None and resident_cap < 20480, old.last_load_warning
    # The resident cap stays the UI ceiling either way: beyond it experts use system RAM.
    assert old.max_context_length == resident_cap

    monkeypatch.delenv("UNSLOTH_SPILL_AWARE_CEILING")
    new, cmd = _load(tmp_path / "new", n_ctx = 20480, **_RESIDENT_SHORT)
    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    assert _ctx(cmd) == _ctx(old_cmd) == 20480
    assert "does not fit in this GPU's memory" not in (new.last_load_warning or "")
    assert new.max_context_length == resident_cap


def test_the_notice_names_the_spilled_ceiling_past_it(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SPILL_AWARE_CEILING", "off")
    old, _ = _load(tmp_path / "old", n_ctx = 131072, **_RESIDENT_SHORT)
    monkeypatch.delenv("UNSLOTH_SPILL_AWARE_CEILING")
    new, cmd = _load(tmp_path / "new", n_ctx = 131072, **_RESIDENT_SHORT)

    assert _ctx(cmd) == 131072, cmd
    resident_cap, spilled_cap = _largest(old.last_load_warning), _largest(new.last_load_warning)
    assert resident_cap is not None and spilled_cap is not None, new.last_load_warning
    assert resident_cap < 20480 < spilled_cap < 131072
    # Growth stays inside Auto's share of the budget, like the Auto spilled context.
    assert spilled_cap * 100 * 1024 <= lc._SPILLED_MOE_CTX_SHARE * 23_900 * 1024**2


@pytest.mark.parametrize("mode", ["auto", "mtp", "mtp+ngram"])
def test_the_spilled_ceiling_reserves_mtp_scratch_in_every_mtp_mode(
    tmp_path, _moe_cache_host, _spill_aware_on, monkeypatch, mode
):
    monkeypatch.setattr(
        LlamaCppBackend, "_estimate_mtp_overhead_bytes", lambda self, *a, **k: 1 << 20
    )

    def ceiling(name, scratch_mib):
        monkeypatch.setattr(
            LlamaCppBackend, "_spilled_mtp_scratch_mib", lambda *a, **k: scratch_mib
        )
        backend, _ = _load(
            tmp_path / name, n_ctx = 131072, nextn = 1, speculative_type = mode, **_RESIDENT_SHORT
        )
        return backend.max_context_length

    assert ceiling("scratch", 12000) < ceiling("none", 0)


def test_the_switch_reads_off_values(monkeypatch):
    for off in ("0", "false", "no", "off", " OFF "):
        monkeypatch.setenv("UNSLOTH_SPILL_AWARE_CEILING", off)
        assert lc._spill_aware_ceiling_enabled() is False
    monkeypatch.setenv("UNSLOTH_SPILL_AWARE_CEILING", "1")
    assert lc._spill_aware_ceiling_enabled() is True
    monkeypatch.delenv("UNSLOTH_SPILL_AWARE_CEILING")
    assert lc._spill_aware_ceiling_enabled() is True


def _kv_type(cmd):
    return next((cmd[i + 1] for i, a in enumerate(cmd) if a in ("-ctk", "--cache-type-k")), "f16")


def test_the_spilled_ceiling_prices_the_stepped_kv_type(tmp_path, _moe_cache_host, monkeypatch):
    def load(name):
        tmp = tmp_path / name
        tmp.mkdir(parents = True, exist_ok = True)
        backend, gguf = placement._moe_backend(
            tmp, size_gib = 16, memory = [(0, 23_900, 24_576)], moe = True
        )
        backend._context_length = _NATIVE
        backend._kv_key_length = backend._kv_value_length = 128
        backend._can_estimate_kv = lambda: True
        backend._estimate_kv_cache_bytes = lambda n, t = None, *a, **k: int(
            int(n) * 100 * 1024 * lc._kv_bytes_per_elem(t) / 2
        )
        backend._available_system_memory_mib = lambda: 64 * 1024
        backend._gguf_tensor_scan = lambda _path: ("qwen4exp", dict(_TENSORS), int(13 * GIB))
        caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
        caps.update(placement._CACHE_CAPS_ON)
        backend.probe_server_capabilities = lambda _binary = None: caps
        return backend, placement._launch(backend, gguf, n_ctx = 1048576)["cmd"]

    monkeypatch.setenv(lc._KV_STEP_ENV, "off")
    f16, f16_cmd = load("f16")
    monkeypatch.delenv(lc._KV_STEP_ENV)
    stepped, cmd = load("stepped")
    kv = _kv_type(cmd)
    assert _kv_type(f16_cmd) == "f16" and kv != "f16", (f16_cmd, cmd)
    f16_cap, cap = _largest(f16.last_load_warning), _largest(stepped.last_load_warning)
    assert f16_cap is not None and cap is not None, stepped.last_load_warning
    # Named at the launched KV type (its bytes per cell), not the pre-step f16 plan.
    assert cap >= 0.9 * f16_cap * lc._kv_bytes_per_elem("f16") / lc._kv_bytes_per_elem(kv), (
        f16_cap,
        cap,
        kv,
    )
