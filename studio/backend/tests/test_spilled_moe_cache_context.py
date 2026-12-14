# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto context for a spilled Qwen4 under the expert cache keeps a minimum cache share (_QWEN4_SPILL_MIN_CACHE_SHARE)."""

from __future__ import annotations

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
    _pinned_host_ram,
)
from test_spilled_moe_auto_context import (  # noqa: E402
    _TABLE_TENSORS,
    _flag,
    _spilled_hybrid_launch,
)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
GIB = 1024**3


def _search(
    ctx,
    *,
    dense_gib = 3,
    budget_gib = 9,
    experts_gib = 10,
    per_cell = 16384,
    mtp = 0,
):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._gguf_tensor_scan = lambda _path: ("qwen4exp", {}, int(experts_gib * GIB))
    return backend._spilled_moe_cache_ctx(
        None,
        ctx,
        floor = 32768,
        n_gpus = 1,
        subset = [(0, 0)],
        min_share = 0.4,
        subset_bytes = lambda _n, _s: int((dense_gib + experts_gib) * GIB),
        budget_mib = lambda _s: budget_gib * 1024,
        kv_bytes = lambda c: c * per_cell,
        mtp_bytes = lambda c: mtp,
        cc_bytes = lambda c, n: 0,
    )


def test_the_cache_share_search():
    # 6 GiB of cache room over 10 GiB of experts: 0.4 holds while the KV takes at most 2 GiB (131072 cells).
    assert _search(100_000) == (100_000, pytest.approx(0.6 - 100_000 * 16384 / (10 * GIB)))
    ctx, share = _search(200_000)
    assert ctx == 131072 and share == pytest.approx(0.4)
    # MTP's draft KV is charged like the target's.
    assert _search(200_000, mtp = 1 * GIB)[0] == 65536
    # Below the share already at the floor: the floor, never under it, never above the request.
    ctx, share = _search(200_000, dense_gib = 5)
    assert ctx == 32768 and share < 0.4
    assert _search(16384, dense_gib = 5)[0] == 16384
    # Unpriceable: unchanged.
    assert _search(200_000, experts_gib = 0) == (200_000, None)


def _arch(
    tmp_path,
    identifier,
    n_ctx = 0,
    caps_extra = None,
    sidecar_bytes = None,
    ram_mib = 64 * 1024,
    **load_kwargs,
):
    tmp_path.mkdir(parents = True, exist_ok = True)
    backend, gguf = placement._moe_backend(
        tmp_path, size_gib = 33, memory = [(0, 23_900, 24_576)], moe = True
    )
    if sidecar_bytes is not None:
        _size = backend._get_gguf_size_bytes
        backend._get_gguf_size_bytes = lambda path: (
            sidecar_bytes if Path(str(path)).name.startswith("dflash-") else _size(path)
        )
    backend._context_length = 1048576
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * 25 * 1024
    backend._available_system_memory_mib = lambda: ram_mib
    backend._gguf_tensor_scan = lambda _path: ("qwen4exp", dict(_TABLE_TENSORS), int(20 * GIB))
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    caps.update(caps_extra or {})
    backend.probe_server_capabilities = lambda _binary = None: caps
    cmd = placement._launch(backend, gguf, model_identifier = identifier, n_ctx = n_ctx, **load_kwargs)[
        "cmd"
    ]
    return backend, cmd


def _spilled_qwen4(tmp_path, **load_kwargs):
    return _arch(tmp_path, "unsloth/Qwen4-GGUF", **load_kwargs)


def test_the_floor_is_per_serving_slot(tmp_path, _moe_cache_host, _cache_share_binds):
    # Two default slots under a capped spill: the cap stops at two reasoning floors, not one.
    _, cmd = _spilled_qwen4(tmp_path, n_parallel = 2, caps_extra = {"supports_kv_unified": True})
    assert _flag(cmd, "--parallel") == "2", cmd
    assert _ctx(cmd) >= 2 * lc._REASONING_SLOT_CTX_FLOOR, cmd


def _ctx(cmd):
    return int(cmd[cmd.index("-c") + 1])


@pytest.fixture
def _cache_share_binds(monkeypatch):
    # The fake card's cache holds about 0.75 of its experts at the 25% context; ask for more so the cap binds.
    monkeypatch.setattr(lc, "_QWEN4_SPILL_MIN_CACHE_SHARE", 0.9)
    monkeypatch.setattr(lc, "_QWEN4_SPILL_CTX_CACHE_SHARE_CUDA", 0.9)


def test_auto_context_keeps_the_expert_cache_share(
    tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch
):
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_ENV, "off")
    _, wide = _spilled_qwen4(tmp_path / "off")
    monkeypatch.delenv(lc._QWEN4_SPILL_CACHE_CTX_ENV)
    said = []
    real_info = lc.logger.info
    monkeypatch.setattr(
        lc.logger,
        "info",
        lambda msg, *a, **k: (said.append(msg % a if a else msg), real_info(msg, *a, **k)),
    )
    _, capped = _spilled_qwen4(tmp_path / "on")
    assert placement._has_moe_cache(capped), capped
    assert lc._REASONING_SLOT_CTX_FLOOR <= _ctx(capped) < _ctx(wide), (capped, wide)
    assert any(
        "so the expert cache keeps about" in m and f"{_ctx(capped)} tokens, not {_ctx(wide)}" in m
        for m in said
    ), said


def test_an_explicit_context_is_never_capped(tmp_path, _moe_cache_host, _cache_share_binds):
    _, cmd = _spilled_qwen4(tmp_path, n_ctx = 200_000)
    assert _ctx(cmd) == 200_000, cmd


@pytest.mark.parametrize("spec", ["off", "mtp"])
def test_a_chosen_speculative_mode_keeps_the_context(
    tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch, spec
):
    _, on = _spilled_qwen4(tmp_path / "on", speculative_type = spec)
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_ENV, "off")
    _, off = _spilled_qwen4(tmp_path / "off", speculative_type = spec)
    assert _ctx(on) == _ctx(off), (on, off)


def test_only_qwen4_trades_context_for_the_cache(
    tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch
):
    # Other qwen4exp models keep the 25% rule alone: the switch does not move them.
    _, on = _arch(tmp_path / "on", "unsloth/Qwen3.8-Flash-Next-GGUF")
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_ENV, "off")
    _, off = _arch(tmp_path / "off", "unsloth/Qwen3.8-Flash-Next-GGUF")
    assert _ctx(on) == _ctx(off)


def test_the_cap_needs_the_expert_cache(tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_moe_cache_auto_eligible", lambda self, **kw: False)
    _, on = _spilled_qwen4(tmp_path / "on")
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_ENV, "off")
    _, off = _spilled_qwen4(tmp_path / "off")
    assert _ctx(on) == _ctx(off)


@pytest.mark.parametrize("capped", [True, False])
def test_a_cache_capped_spill_drafts_one_token(tmp_path, monkeypatch, capped):
    orig = lc.LlamaCppBackend._build_speculative_flags

    def forced(self, *args, **kwargs):
        kwargs["spill_cache_capped"] = capped
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(lc.LlamaCppBackend, "_build_speculative_flags", forced)
    monkeypatch.setattr(LlamaCppBackend, "n_moe_layers", property(lambda self: 40))
    _, cmd = _spilled_hybrid_launch(tmp_path, "unsloth/Qwen4-GGUF")
    assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
    expected = (
        lc._QWEN4_CACHE_CAPPED_MTP_DRAFT_N_MAX
        if capped
        else lc._spilled_moe_mtp_draft_n_max(("unsloth/Qwen4-GGUF",))
    )
    assert _flag(cmd, "--spec-draft-n-max") == str(expected), cmd


def test_a_named_spilled_depth_wins_over_the_cache_capped_depth(tmp_path, monkeypatch):
    orig = lc.LlamaCppBackend._build_speculative_flags

    def forced(self, *args, **kwargs):
        kwargs["spill_cache_capped"] = True
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(lc.LlamaCppBackend, "_build_speculative_flags", forced)
    monkeypatch.setattr(LlamaCppBackend, "n_moe_layers", property(lambda self: 40))
    monkeypatch.setenv(lc._SPILLED_MOE_MTP_DRAFT_N_MAX_ENV, "3")
    monkeypatch.setattr(lc, "_SPILLED_QWEN4_MTP_DRAFT_N_MAX", 3)
    _, cmd = _spilled_hybrid_launch(tmp_path, "unsloth/Qwen4-GGUF")
    assert _flag(cmd, "--spec-draft-n-max") == "3", cmd


@pytest.mark.parametrize("near_f16", [True, False])
def test_a_floor_capped_cache_takes_q8_kv_where_it_decodes_near_f16(
    tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch, near_f16
):
    import test_flashnext_cache_kv as flashnext

    flashnext._cuda_host(monkeypatch)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_cuda_quant_kv_decodes_near_f16",
        classmethod(lambda cls, *a, **k: near_f16),
    )
    cmd = flashnext._spilled(tmp_path, monkeypatch, "unsloth/Qwen4-GGUF")
    assert placement._has_moe_cache(cmd), cmd
    assert _ctx(cmd) == lc._REASONING_SLOT_CTX_FLOOR, cmd
    assert flashnext._kv(cmd) == (("q8_0", "q8_0") if near_f16 else (None, None)), cmd


@pytest.mark.parametrize(
    "load_mode, extra_args, env, ok",
    [
        (None, None, {}, True),
        ("auto", None, {}, True),
        ("none", None, {}, True),
        ("mmap", None, {}, False),
        ("mlock", None, {}, False),
        ("dio", None, {}, False),
        (None, ["--load-mode", "mmap"], {}, False),
        (None, ["--load-mode", "none"], {}, True),
        ("mmap", ["--load-mode", "none"], {}, True),
        (None, None, {"LLAMA_ARG_MLOCK": "1"}, False),
    ],
)
def test_the_cap_needs_a_load_that_carries_the_cache(load_mode, extra_args, env, ok):
    assert lc._spill_cache_cap_load_ok(load_mode, extra_args, env) is ok


def test_a_chosen_mmap_load_keeps_the_context(
    tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch
):
    _, on = _spilled_qwen4(tmp_path / "on", load_mode = "mmap")
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_ENV, "off")
    _, off = _spilled_qwen4(tmp_path / "off", load_mode = "mmap")
    assert _ctx(on) == _ctx(off), (on, off)


def test_a_disabled_expert_cache_keeps_the_context(
    tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch
):
    monkeypatch.setenv(lc._MOE_CACHE_ENV, "off")
    _, on = _spilled_qwen4(tmp_path / "on")
    assert not placement._has_moe_cache(on), on
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_ENV, "off")
    _, off = _spilled_qwen4(tmp_path / "off")
    assert _ctx(on) == _ctx(off), (on, off)


def _auto_dflash_spill(tmp_path, monkeypatch, **load_kwargs):
    tmp_path.mkdir(parents = True, exist_ok = True)
    draft = tmp_path / "dflash-Qwen4-35B-A3B-Q8_0.gguf"
    draft.write_bytes(b"GGUF")
    monkeypatch.setattr(LlamaCppBackend, "_auto_dflash_spill_expected", lambda self, *a, **k: True)
    monkeypatch.setattr(lc, "_qwen4_dflash2_lacks_tap_fix", lambda *a, **k: False)
    return _spilled_qwen4(
        tmp_path,
        dflash_draft_path = str(draft),
        caps_extra = {"supports_dflash": True},
        sidecar_bytes = 431_124_544,
        **load_kwargs,
    )[1]


def test_an_auto_promoted_dflash_spill_keeps_the_expert_cache_share(
    tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch
):
    on = _auto_dflash_spill(tmp_path / "on", monkeypatch)
    assert _flag(on, "--spec-type") == "draft-dflash", on
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_ENV, "off")
    off = _auto_dflash_spill(tmp_path / "off", monkeypatch)
    assert _flag(off, "--spec-type") == "draft-dflash", off
    assert lc._REASONING_SLOT_CTX_FLOOR <= _ctx(on) < _ctx(off), (on, off)


def test_a_chosen_dflash_keeps_the_context(
    tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch
):
    on = _auto_dflash_spill(tmp_path / "on", monkeypatch, speculative_type = "dflash")
    assert _flag(on, "--spec-type") == "draft-dflash", on
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_ENV, "off")
    off = _auto_dflash_spill(tmp_path / "off", monkeypatch, speculative_type = "dflash")
    assert _ctx(on) == _ctx(off), (on, off)


def _never_called():
    raise AssertionError("lazy bytes priced although the whole GGUF fits")


def test_the_host_ram_gate_discounts_the_streamed_lookup_tables(monkeypatch):
    monkeypatch.delenv(lc._QWEN4_SPILL_CACHE_CTX_MAPPED_ENV, raising = False)
    ok = lc._spill_cache_cap_host_ram_ok
    # The whole GGUF fits: no lazy pricing.
    assert ok(64 * GIB, 33 * GIB, _never_called)
    # 32 GB host (27.5 GiB free), 33 GiB UD-Q4_K_XL, 11.65 GiB table streamed from disk: the cache rides mmap.
    assert ok(int(27.5 * GIB), 33 * GIB, lambda: int(11.65 * GIB))
    # Nothing streamed, too little streamed, or unpriceable: the whole-GGUF gate.
    assert not ok(int(27.5 * GIB), 33 * GIB, lambda: 0)
    assert not ok(int(27.5 * GIB), 33 * GIB, lambda: 4 * GIB)
    assert not ok(int(27.5 * GIB), 33 * GIB, lambda: 1 / 0)
    # A 16 GB host never holds it.
    assert not ok(int(11.5 * GIB), 33 * GIB, lambda: int(11.65 * GIB))
    # Kill switch: the whole GGUF again.
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_MAPPED_ENV, "off")
    assert not ok(int(27.5 * GIB), 33 * GIB, lambda: int(11.65 * GIB))
    assert ok(64 * GIB, 33 * GIB, _never_called)


def test_a_32gb_host_trades_context_for_the_cache_on_a_mapped_load(
    tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch
):
    # 28 GiB free beside a 33 GiB GGUF whose 11.65 GiB lookup tables stream from disk.
    monkeypatch.delenv(lc._QWEN4_SPILL_CACHE_CTX_MAPPED_ENV, raising = False)
    _, capped = _spilled_qwen4(tmp_path / "on", ram_mib = 28 * 1024)
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_MAPPED_ENV, "off")
    _, wide = _spilled_qwen4(tmp_path / "off", ram_mib = 28 * 1024)
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_ENV, "off")
    _, uncapped = _spilled_qwen4(tmp_path / "ctx_off", ram_mib = 28 * 1024)
    assert placement._has_moe_cache(capped), capped
    assert lc._REASONING_SLOT_CTX_FLOOR <= _ctx(capped) < _ctx(wide), (capped, wide)
    # The kill switch is the pre-change launch: the Auto context the cap would replace.
    assert _ctx(wide) == _ctx(uncapped), (wide, uncapped)


def test_a_16gb_host_keeps_the_context(tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch):
    monkeypatch.delenv(lc._QWEN4_SPILL_CACHE_CTX_MAPPED_ENV, raising = False)
    _, on = _spilled_qwen4(tmp_path / "on", ram_mib = 12 * 1024)
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_ENV, "off")
    _, off = _spilled_qwen4(tmp_path / "off", ram_mib = 12 * 1024)
    assert _ctx(on) == _ctx(off), (on, off)


def test_rocm_keeps_the_whole_gguf_gate(tmp_path, _moe_cache_host, _cache_share_binds, monkeypatch):
    # Measured on CUDA only: a 32 GB ROCm host keeps today's Auto context.
    monkeypatch.delenv(lc._QWEN4_SPILL_CACHE_CTX_MAPPED_ENV, raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_llama_server_runs_on_rocm", staticmethod(lambda *a, **k: True)
    )
    _, on = _spilled_qwen4(tmp_path / "on", ram_mib = 28 * 1024)
    monkeypatch.setenv(lc._QWEN4_SPILL_CACHE_CTX_MAPPED_ENV, "off")
    _, off = _spilled_qwen4(tmp_path / "off", ram_mib = 28 * 1024)
    assert _ctx(on) == _ctx(off), (on, off)
