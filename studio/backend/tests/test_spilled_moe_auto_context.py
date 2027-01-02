# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
GIB = 1024**3


def test_the_spilled_moe_context_search():
    auto = lc._spilled_moe_auto_ctx
    kv = lambda c: c * 30_000
    assert auto(8192, 1 << 20, 10 * GIB, 10 * GIB, kv, kv) == 8192
    ctx = auto(8192, 1 << 20, 24 * GIB, 4 * GIB, kv, kv)
    assert ctx % 256 == 0 and kv(ctx) <= 6 * GIB < kv(ctx + 256)
    ctx = auto(8192, 1 << 20, 24 * GIB, 21 * GIB, kv, kv)
    assert 4 * GIB + kv(ctx) <= 24 * GIB + 1 and 21 * GIB + kv(ctx) <= 24 * GIB < 21 * GIB + kv(
        ctx + 256
    )
    assert auto(8192, 65536, 80 * GIB, 1 * GIB, kv, kv) == 65536
    assert auto(8192, 4096, 80 * GIB, 1 * GIB, kv, kv) == 8192


_TABLE_TENSORS = {
    "per_layer_token_embd.weight": int(11 * GIB),
    "token_embd.weight": int(0.25 * GIB),
    "output.weight": int(0.4 * GIB),
}


def _spilled_moe(
    tmp_path,
    *,
    moe = True,
    expert_gib = 20,
    n_ctx = 0,
    kv_per_cell = 25 * 1024,
    ram_mib = 64 * 1024,
):
    backend, gguf = placement._moe_backend(
        tmp_path, size_gib = 33, memory = [(0, 23_900, 24_576)], moe = moe
    )
    backend._context_length = 1048576
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * kv_per_cell
    backend._available_system_memory_mib = lambda: ram_mib
    backend._gguf_tensor_scan = lambda _path: (
        "qwen4exp",
        dict(_TABLE_TENSORS),
        int(expert_gib * GIB) if moe else 0,
    )
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: caps
    cmd = placement._launch(backend, gguf, n_ctx = n_ctx)["cmd"]
    return backend, cmd


def _ctx(cmd):
    return int(cmd[cmd.index("-c") + 1])


def test_a_spilling_moe_gets_a_context_beyond_the_offload_floor(tmp_path, _moe_cache_host):
    backend, cmd = _spilled_moe(tmp_path)

    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    ctx = _ctx(cmd)
    assert lc._AUTO_OFFLOAD_CTX < ctx <= 1048576, cmd
    assert ctx * 25 * 1024 <= lc._SPILLED_MOE_CTX_SHARE * 24_576 * MIB


@pytest.mark.parametrize(
    "kwargs",
    [dict(moe = False), dict(expert_gib = 0)],
    ids = ["dense", "experts_unpriced"],
)
def test_the_offload_floor_stays_elsewhere(tmp_path, _moe_cache_host, kwargs):
    _backend, cmd = _spilled_moe(tmp_path, **kwargs)
    assert _ctx(cmd) == lc._AUTO_OFFLOAD_CTX, cmd


def test_an_explicit_context_is_kept(tmp_path, _moe_cache_host):
    _backend, cmd = _spilled_moe(tmp_path, n_ctx = 16384)
    assert _ctx(cmd) == 16384, cmd


def test_the_share_is_one_constant(tmp_path, _moe_cache_host, monkeypatch):
    _, wide = _spilled_moe(tmp_path)
    monkeypatch.setattr(lc, "_SPILLED_MOE_CTX_SHARE", lc._SPILLED_MOE_CTX_SHARE / 2)
    _, narrow = _spilled_moe(tmp_path)
    assert lc._AUTO_OFFLOAD_CTX < _ctx(narrow) < _ctx(wide)


@pytest.mark.parametrize(
    "share, admitted",
    [(0.05, True), (0.17, True), (0.5, True), (0.9, True), (1.0, False), (None, False)],
)
def test_any_spill_takes_the_expert_cache_at_every_spilled_share(share, admitted):
    admits = lc._moe_cache_share_admits
    assert admits(share, drafter = False, any_spill = True) is admitted
    assert admits(0.05, drafter = False) is False
    assert admits(0.9, drafter = False) is False
    assert admits(share, drafter = False, switch = "off", any_spill = True) is False


@pytest.mark.parametrize(
    "arch, identifier, path, general_name, expected",
    [
        ("qwen4exp", "unsloth/Qwen4-GGUF", None, None, True),
        ("qwen4exp", "local", "/models/x/Qwen4-Q-00001-of-00002.gguf", None, True),
        # A parent folder never names the model.
        ("qwen4exp", "local", "/models/qwen4-gguf/Q-00001-of-00002.gguf", None, False),
        ("qwen4exp", "local", "/m/model.gguf", "Qwen4-Instruct", True),
        (
            "qwen4exp",
            "unsloth/Qwen3.8-Flash-Next-GGUF",
            "/m/Qwen3.8-Flash-Next.gguf",
            "Qwen3.8-Flash-Next",
            False,
        ),
        ("qwen4exp", "local", "/m/model.gguf", None, False),
        ("qwen3moe", "unsloth/Qwen4-GGUF", None, None, False),
    ],
)
def test_only_qwen4_by_name_takes_the_cache_at_any_spill(
    arch, identifier, path, general_name, expected
):
    b = LlamaCppBackend()
    b._architecture = arch
    b._model_identifier = identifier
    b._gguf_general_name = general_name
    assert b._moe_cache_on_any_spill(path) is expected


@pytest.mark.parametrize(
    "identifier, cached",
    [("unsloth/Qwen4-GGUF", True), ("unsloth/Qwen3.8-Flash-Next-GGUF", False)],
)
def test_a_low_share_qwen4exp_plan_takes_the_cache_only_for_qwen4(
    tmp_path, _moe_cache_host, identifier, cached
):
    _backend, cmd = placement._cache_launch(
        tmp_path,
        memory = [(0, 8_000, 8_192)],
        arch = "qwen4exp",
        model_identifier = identifier,
    )
    assert placement._has_moe_cache(cmd) is cached, cmd


def test_the_spilled_context_leaves_host_ram_for_the_experts_it_pushes_off(
    tmp_path, _moe_cache_host
):
    _, roomy = _spilled_moe(tmp_path)
    _, tight = _spilled_moe(tmp_path, ram_mib = 12 * 1024)
    assert lc._AUTO_OFFLOAD_CTX < _ctx(tight) < _ctx(roomy)
    _, short = _spilled_moe(tmp_path, ram_mib = 8 * 1024)
    assert _ctx(short) == lc._AUTO_OFFLOAD_CTX


def test_the_host_ram_bound_of_the_spilled_context():
    b = LlamaCppBackend(manages_processes = False)
    b._n_experts = 256
    b._gguf_tensor_scan = lambda _p: ("qwen4exp", {}, 20 * GIB)
    per_token = 30_000
    kw = dict(
        subset_bytes = lambda _n, _s: 24 * GIB,
        budget_mib = lambda _s: 16 * 1024,
        kv_bytes = lambda c: c * per_token,
        mtp_bytes = lambda c: 0,
        cc_bytes = lambda c, n: 0,
    )
    subsets = [(1, [(0, 0)])]
    free = b._spilled_moe_context("m.gguf", 8192, 1 << 22, subsets, **kw)
    host_mib = 14 * 1024
    held = b._spilled_moe_context("m.gguf", 8192, 1 << 22, subsets, host_mib = host_mib, **kw)
    room = (
        host_mib * lc._REASONING_SPILL_HOST_SHARE
        - lc._LLAMA_SERVER_HOST_MIB
        - lc._HOST_RAM_HEADROOM_MIB
    ) * MIB
    spill = lambda c: 24 * GIB + c * per_token - 16 * GIB
    assert 8192 < held < free
    assert spill(held) <= room < spill(held + 256)
    assert b._spilled_moe_context("m.gguf", 8192, 1 << 22, subsets, host_mib = 8 * 1024, **kw) == 8192


def test_an_igpu_in_the_subset_counts_against_host_ram():
    """A dGPU + iGPU subset: the iGPU's share of the budget is host RAM, not spare room."""
    b = LlamaCppBackend(manages_processes = False)
    b._n_experts = 256
    b._gguf_tensor_scan = lambda _p: ("qwen4exp", {}, 20 * GIB)
    per_token = 30_000
    kw = dict(
        subset_bytes = lambda _n, _s: 24 * GIB,
        budget_mib = lambda _s: 16 * 1024,
        kv_bytes = lambda c: c * per_token,
        mtp_bytes = lambda c: 0,
        cc_bytes = lambda c, n: 0,
    )
    subsets = [(2, [(0, 0), (1, 0)])]
    host_mib = 20 * 1024
    igpu_mib = 4 * 1024
    discrete_only = b._spilled_moe_context(
        "m.gguf", 8192, 1 << 22, subsets, host_mib = host_mib, **kw
    )
    mixed = b._spilled_moe_context(
        "m.gguf",
        8192,
        1 << 22,
        subsets,
        host_mib = host_mib,
        shared_budget_mib = lambda s: igpu_mib if (1, 0) in s else 0,
        **kw,
    )
    room = (
        host_mib * lc._REASONING_SPILL_HOST_SHARE
        - lc._LLAMA_SERVER_HOST_MIB
        - lc._HOST_RAM_HEADROOM_MIB
        - igpu_mib
    ) * MIB
    host_use = lambda c: 24 * GIB + c * per_token - 16 * GIB
    assert 8192 < mixed < discrete_only
    assert host_use(mixed) <= room < host_use(mixed + 256)


def test_an_all_shared_igpu_load_keeps_the_host_ram_bound(tmp_path, _moe_cache_host):
    """A lone Vulkan iGPU's pool and the spilled experts come out of the same RAM."""
    backend, gguf = placement._backend(tmp_path, vulkan = True, memory = [(0, 23_900, 0)])
    backend._get_gguf_size_bytes = lambda _path: int(33 * GIB)
    backend._n_layers = 40
    backend._n_experts = 256
    backend._leading_dense_block_count = 0
    backend._context_length = 1048576
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * 25 * 1024
    backend._available_system_memory_mib = lambda: 64 * 1024
    backend._gguf_tensor_scan = lambda _path: ("qwen4exp", dict(_TABLE_TENSORS), 20 * GIB)
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: caps
    seen = []
    search = backend._spilled_moe_context

    def spy(*args, **kwargs):
        seen.append(kwargs.get("host_mib"))
        return search(*args, **kwargs)

    backend._spilled_moe_context = spy
    placement._launch(backend, gguf, n_ctx = 0)
    assert seen and all(h is not None for h in seen), seen


def test_every_launch_gpu_holds_its_compute_reserve():
    """The smallest card must still hold its replicated compute scratch."""
    gib = 1024**3
    b = LlamaCppBackend(manages_processes = False)
    b._n_experts = 256
    b._gguf_tensor_scan = lambda _p: ("qwen4exp", {}, 20 * gib)
    kw = dict(
        subset_bytes = lambda _n, _s: 24 * gib,
        budget_mib = lambda _s: 48 * 1024,
        kv_bytes = lambda c: c * 1024,
        mtp_bytes = lambda c: 0,
        cc_bytes = lambda c, n: c * 4096 * n,
    )
    subsets = [(2, [(0, 0), (1, 0)])]
    free = b._spilled_moe_context("m.gguf", 8192, 1 << 22, subsets, **kw)
    small_card_mib = 1024
    held = b._spilled_moe_context(
        "m.gguf",
        8192,
        1 << 22,
        subsets,
        launch_holds = lambda c: c * 4096 <= small_card_mib * 1024 * 1024,
        **kw,
    )
    assert 8192 < held < free
    assert held * 4096 <= small_card_mib * 1024 * 1024 < (held + 256) * 4096


def _spilled_hybrid_launch(
    tmp_path,
    identifier,
    *,
    spilled = True,
    **load_kwargs,
):
    tmp_path.mkdir(exist_ok = True)
    backend, gguf = placement._hybrid_mtp_backend(tmp_path, partial_offload = spilled)
    read = backend._read_gguf_metadata

    def read_qwen4exp(path):
        read(path)
        backend._architecture = "qwen4exp"

    backend._read_gguf_metadata = read_qwen4exp
    caps = {**backend.probe_server_capabilities(), "supports_fit_target": True}
    backend.probe_server_capabilities = lambda _binary = None: caps
    cmd = placement._launch_auto_spec(backend, gguf, model_identifier = identifier, **load_kwargs)[
        "cmd"
    ]
    return backend, cmd


def _flag(cmd, name):
    return cmd[len(cmd) - 1 - cmd[::-1].index(name) + 1] if name in cmd else None


def test_a_spilled_qwen4_keeps_embedded_mtp_at_the_spilled_depth(tmp_path):
    backend, cmd = _spilled_hybrid_launch(tmp_path / "q", "unsloth/Qwen4-GGUF")
    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
    # This fake target has no MoE layers.
    expected = (
        lc._spilled_moe_mtp_draft_n_max(("unsloth/Qwen4-GGUF",))
        if backend.n_moe_layers > 0
        else lc._SPILLED_DENSE_MTP_DRAFT_N_MAX
    )
    assert _flag(cmd, "--spec-draft-n-max") == str(expected)
    assert backend.spec_fallback_reason is None
    # The depth is Studio's pick, so an unchanged reload still matches.
    assert backend._spec_draft_n_max is None

    flash, flash_cmd = _spilled_hybrid_launch(tmp_path / "f", "unsloth/Qwen3.8-Flash-Next-GGUF")
    assert _flag(flash_cmd, "--spec-type") == "none", flash_cmd
    assert flash.spec_fallback_reason == "mtp_partial_offload"
    # The kept head's draft context outgrows the fitter's measure, so more stays free.
    assert int(_flag(cmd, "--fit-target")) == int(_flag(flash_cmd, "--fit-target")) + (
        lc._SPILLED_MOE_MTP_SCRATCH_MIB
    )


def test_a_spilled_qwen4_drops_mtp_after_the_no_vram_recovery(tmp_path, monkeypatch):
    # OOM recovery sets drafter_no_vram, dropping MTP overhead from the fit: MTP must stay off.
    orig = lc.LlamaCppBackend._build_speculative_flags

    def forced(self, *args, **kwargs):
        kwargs["drafter_no_vram"] = True
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(lc.LlamaCppBackend, "_build_speculative_flags", forced)
    _backend, cmd = _spilled_hybrid_launch(tmp_path, "unsloth/Qwen4-GGUF")
    assert _flag(cmd, "--spec-type") != "draft-mtp", cmd


def test_a_resident_qwen4_keeps_its_default_depth(tmp_path):
    _backend, cmd = _spilled_hybrid_launch(tmp_path, "unsloth/Qwen4-GGUF", spilled = False)
    assert cmd[cmd.index("--fit") + 1] == "off", cmd
    assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
    assert _flag(cmd, "--spec-draft-n-max") == str(lc._QWEN4_MTP_DRAFT_N_MAX)


@pytest.mark.parametrize(
    "load_kwargs, spec_type, n_max",
    [
        (dict(spec_draft_n_max = 3), "draft-mtp", "3"),
        (dict(extra_args = ["--spec-draft-n-max", "2"]), "draft-mtp", "2"),
        (dict(speculative_type = "off"), None, None),
    ],
)
def test_a_user_choice_wins_over_the_spilled_qwen4_depth(tmp_path, load_kwargs, spec_type, n_max):
    _backend, cmd = _spilled_hybrid_launch(tmp_path, "unsloth/Qwen4-GGUF", **load_kwargs)
    if spec_type is None:
        assert "draft-mtp" not in cmd, cmd
        return
    assert _flag(cmd, "--spec-type") == spec_type, cmd
    assert _flag(cmd, "--spec-draft-n-max") == n_max, cmd


def test_the_spilled_qwen4_scratch_is_only_for_its_embedded_head():
    b = LlamaCppBackend()
    b._architecture = "qwen4exp"
    b._model_identifier = "unsloth/Qwen4-GGUF"
    b._nextn_predict_layers = 1
    scratch = lc._SPILLED_MOE_MTP_SCRATCH_MIB
    assert b._spilled_mtp_scratch_mib("m.gguf", "auto", None, None) == scratch
    assert b._spilled_mtp_scratch_mib("m.gguf", "mtp", None, None) == scratch
    assert b._spilled_mtp_scratch_mib("m.gguf", "mtp+ngram", None, None) == scratch
    assert b._spilled_mtp_scratch_mib("m.gguf", "off", None, None) == 0
    assert b._spilled_mtp_scratch_mib("m.gguf", "auto", "draft.gguf", None) == 0
    assert b._spilled_mtp_scratch_mib("m.gguf", "auto", None, ["--spec-type", "none"]) == 0
    b._model_identifier = "unsloth/Qwen3.8-Flash-Next-GGUF"
    assert b._spilled_mtp_scratch_mib("m.gguf", "auto", None, None) == 0


def _last_value(cmd, name):
    return cmd[len(cmd) - 1 - cmd[::-1].index(name) + 1] if name in cmd else None


@pytest.mark.parametrize(
    "identifier, n_ctx, kept",
    [
        ("unsloth/Qwen4-GGUF", 0, True),
        ("unsloth/Qwen3.8-Flash-Next-GGUF", 0, False),
        ("unsloth/Qwen4-GGUF", 8192, False),
    ],
)
def test_auto_context_shrinks_to_keep_the_qwen4_mtp_head(
    tmp_path, monkeypatch, identifier, n_ctx, kept
):
    # The head misses at Auto context but fits at half, below the MLA heads' floor.
    backend, gguf = placement._tight_embedded_mtp_backend(
        tmp_path, monkeypatch, architecture = "qwen4exp", floor = 8192
    )
    read = backend._read_gguf_metadata

    def read_qwen4exp(path):
        read(path)
        backend._kv_lora_rank = None  # not an MLA head

    backend._read_gguf_metadata = read_qwen4exp
    cmd = placement._launch_auto_8k(backend, gguf, n_ctx = n_ctx, model_identifier = identifier)["cmd"]
    if kept:
        assert _last_value(cmd, "--spec-type") == "draft-mtp", cmd
        assert _last_value(cmd, "-c") == "4096", cmd
        assert backend.spec_fallback_reason != "drafter_no_vram"
    else:
        assert "draft-mtp" not in cmd, cmd
        assert _last_value(cmd, "-c") == "8192", cmd
        assert backend.spec_fallback_reason == "drafter_no_vram"


_FLASH_UNDER_QWEN4 = dict(
    identifier = "/data/Qwen4-comparisons/Qwen3.8-Flash-Next-Q4.gguf",
    path = "/data/Qwen4-comparisons/Qwen3.8-Flash-Next-Q4.gguf",
    header = "Qwen3.8-Flash-Next",
)
_QWEN4_UNDER_OTHER = dict(
    identifier = r"C:\models\comparisons\Qwen4-test-Q4-00001-of-00002.gguf",
    path = r"C:\models\comparisons\Qwen4-test-Q4-00001-of-00002.gguf",
    header = None,
)
_QWEN4_CACHED_SHARD = dict(
    identifier = "/home/u/.cache/huggingface/hub/models--unsloth--Qwen4-GGUF/snapshots/abc/UD-Q4/Q-00001-of-00002.gguf",
    path = "/home/u/.cache/huggingface/hub/models--unsloth--Qwen4-GGUF/snapshots/abc/UD-Q4/Q-00001-of-00002.gguf",
    header = None,
)
_QWEN4_RENAMED = dict(
    identifier = "/data/misc/model-final.gguf",
    path = "/data/misc/model-final.gguf",
    header = "Qwen4-35B-A3B",
)


@pytest.mark.parametrize(
    "case, expected",
    [
        (_FLASH_UNDER_QWEN4, False),
        (_QWEN4_UNDER_OTHER, True),
        (_QWEN4_CACHED_SHARD, True),
        (_QWEN4_RENAMED, True),
    ],
    ids = [
        "flash_next_in_a_qwen4_folder",
        "qwen4_in_another_folder",
        "qwen4_shard_in_its_hub_cache",
        "qwen4_renamed",
    ],
)
def test_every_qwen4_rule_reads_the_model_name_not_its_folders(case, expected):
    b = LlamaCppBackend()
    b._architecture = "qwen4exp"
    b._model_identifier = case["identifier"]
    b._gguf_general_name = case["header"]
    b._gguf_general_names = (case["header"],) if case["header"] else ()
    b._nextn_predict_layers = 1
    headers = b._gguf_general_names
    assert b._moe_cache_on_any_spill(case["path"]) is expected
    assert bool(b._spilled_mtp_scratch_mib(case["path"], "auto", None, None)) is expected
    depth = lc._mtp_default_draft_n_max(True, (case["identifier"], case["path"]), headers)
    assert (
        depth == lc._QWEN4_MTP_DRAFT_N_MAX
        and lc._is_qwen4_family((case["identifier"], case["path"]), headers)
    ) is expected


def _qwen4_named(backend):
    read = backend._read_gguf_metadata

    def read_qwen4exp(path):
        read(path)
        backend._architecture = "qwen4exp"
        backend._kv_lora_rank = None

    backend._read_gguf_metadata = read_qwen4exp
    return backend


def test_qwen4_keeps_its_head_on_fewer_slots_before_less_context(tmp_path):
    # Four slots fit the head only at half context; two fit at full context.
    gb = 1024**3
    backend, gguf = placement._per_slot_mtp_backend(tmp_path, gb_per_slot = 2.0)
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *a, _np = None, n_parallel = None, **k: int(
        2.0 * gb * int(_np or n_parallel or 1) * n_ctx / 8192
    )

    def fit(
        requested,
        budget_mib,
        base,
        *a,
        mtp_engaged = False,
        mtp_overhead_fn = None,
        **k,
    ):
        ctx = requested
        while (
            mtp_engaged
            and mtp_overhead_fn is not None
            and ctx > 256
            and base + gb + mtp_overhead_fn(ctx) > budget_mib * MIB
        ):
            ctx //= 2
        return ctx

    backend._fit_context_to_vram = fit
    _qwen4_named(backend)
    result = placement._launch_default_slots(backend, gguf, model_identifier = "unsloth/Qwen4-GGUF")
    assert placement._launched(result, "--spec-type") == "draft-mtp"
    assert placement._launched(result, "--parallel") == "2"
    assert placement._launched(result, "-c") == "8192"


@pytest.mark.parametrize(
    "floor, want", [(False, ("draft-mtp", "4096")), (True, ("ngram-mod", "8192"))]
)
def test_qwen4_pays_context_when_fewer_slots_cannot_hold_its_head(
    tmp_path, monkeypatch, floor, want
):
    backend, gguf = placement._tight_embedded_mtp_backend(
        tmp_path, monkeypatch, architecture = "qwen4exp", floor = 8192
    )
    caps = {**backend.probe_server_capabilities(), "supports_kv_unified": True}
    backend.probe_server_capabilities = lambda _binary = None: caps
    _qwen4_named(backend)
    monkeypatch.setattr(lc, "_draft_ctx_floor_enabled", lambda: floor)
    monkeypatch.setattr("utils.hardware.is_apple_silicon", lambda: False)
    result = placement._launch_default_slots(backend, gguf, model_identifier = "unsloth/Qwen4-GGUF")
    assert placement._launched(result, "--parallel") == "4"
    assert tuple(placement._launched(result, flag) for flag in ("--spec-type", "-c")) == want


def test_the_spilled_qwen4_residency_floor():
    floor = lc._SPILLED_MOE_MTP_MIN_RESIDENT_SHARE
    assert lc._spill_mtp_below_floor(floor / 2)
    assert not lc._spill_mtp_below_floor(floor)
    assert not lc._spill_mtp_below_floor(None)


@pytest.mark.parametrize("below, kept", [(True, False), (False, True)])
def test_a_spilled_qwen4_keeps_mtp_only_above_the_residency_floor(
    tmp_path, monkeypatch, below, kept
):
    monkeypatch.setattr(lc, "_spill_mtp_below_floor", lambda _share, **_kw: below)
    backend, cmd = _spilled_hybrid_launch(tmp_path, "unsloth/Qwen4-GGUF")
    flash, flash_cmd = _spilled_hybrid_launch(tmp_path / "f", "unsloth/Qwen3.8-Flash-Next-GGUF")
    assert _flag(flash_cmd, "--spec-type") == "none", flash_cmd
    if kept:
        assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
        assert int(_flag(cmd, "--fit-target")) == int(_flag(flash_cmd, "--fit-target")) + (
            lc._SPILLED_MOE_MTP_SCRATCH_MIB
        )
    else:
        assert _flag(cmd, "--spec-type") == "none", cmd
        assert backend.spec_fallback_reason == "mtp_partial_offload"
        assert _flag(cmd, "--fit-target") == _flag(flash_cmd, "--fit-target"), cmd


def test_an_explicit_mtp_keeps_its_reserve_below_the_residency_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_spill_mtp_below_floor", lambda _share, **_kw: True)
    backend, cmd = _spilled_hybrid_launch(tmp_path, "unsloth/Qwen4-GGUF", speculative_type = "mtp")
    flash, flash_cmd = _spilled_hybrid_launch(
        tmp_path / "f", "unsloth/Qwen3.8-Flash-Next-GGUF", speculative_type = "mtp"
    )
    assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
    assert int(_flag(cmd, "--fit-target")) == int(_flag(flash_cmd, "--fit-target")) + (
        lc._SPILLED_MOE_MTP_SCRATCH_MIB
    )


@pytest.mark.parametrize(
    "load_kwargs",
    [dict(spec_draft_n_max = 3), dict(extra_args = ["--spec-draft-n-max", "3"])],
    ids = ["request", "extras"],
)
def test_an_explicit_depth_keeps_mtp_below_the_residency_floor(tmp_path, monkeypatch, load_kwargs):
    monkeypatch.setattr(lc, "_spill_mtp_below_floor", lambda _share, **_kw: True)
    backend, cmd = _spilled_hybrid_launch(tmp_path, "unsloth/Qwen4-GGUF", **load_kwargs)
    _, flash_cmd = _spilled_hybrid_launch(tmp_path / "f", "unsloth/Qwen3.8-Flash-Next-GGUF")
    assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
    assert _flag(cmd, "--spec-draft-n-max") == "3", cmd
    assert int(_flag(cmd, "--fit-target")) == int(_flag(flash_cmd, "--fit-target")) + (
        lc._SPILLED_MOE_MTP_SCRATCH_MIB
    )


@pytest.mark.parametrize("raise_cost_gib, kept", [(1.5, True), (2.0, False)])
def test_the_spilled_context_never_costs_the_ubatch_raise(
    tmp_path, _moe_cache_host, monkeypatch, raise_cost_gib, kept
):
    # No smaller raise fits here either, so only the context can give way.
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", "off")
    monkeypatch.setattr(lc, "_MOE_SPILL_PARTIAL_N_UBATCHES", ())
    placement._ubatch_sized_compute_buffer(monkeypatch, raise_cost_gib)
    for sub in ("off", "auto"):
        (tmp_path / sub).mkdir()
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "off")
    _backend, cmd = _spilled_moe(tmp_path / "off")
    searched = _ctx(cmd)
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "auto")
    _backend, cmd = _spilled_moe(tmp_path / "auto")
    if kept:
        assert placement._ubatch_values(cmd) == ["2048"], cmd
        assert lc._AUTO_OFFLOAD_CTX < _ctx(cmd) < searched, cmd
    else:
        assert placement._ubatch_values(cmd) == [], cmd
        assert _ctx(cmd) == searched, cmd


@pytest.mark.parametrize("raise_cost_gib", [1.5, 2.0])
def test_the_expert_cache_keeps_the_raise_at_the_whole_spilled_context(
    tmp_path, _moe_cache_host, monkeypatch, raise_cost_gib
):
    monkeypatch.setattr(lc.LlamaCppBackend, "_moe_cache_on_any_spill", lambda self, path: True)
    placement._ubatch_sized_compute_buffer(monkeypatch, raise_cost_gib)
    for sub in ("off", "auto"):
        (tmp_path / sub).mkdir()
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "off")
    _backend, cmd = _spilled_moe(tmp_path / "off")
    searched = _ctx(cmd)
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "auto")
    _backend, cmd = _spilled_moe(tmp_path / "auto")
    assert placement._has_moe_cache(cmd), cmd
    assert placement._ubatch_values(cmd) in [[]] + [
        [str(u)] for u in lc._MOE_SPILL_PARTIAL_N_UBATCHES
    ], cmd
    assert placement._ubatch_values(cmd) != ["2048"], cmd
    assert _ctx(cmd) == searched, cmd


@pytest.mark.parametrize("raise_cost_gib", [1.5, 2.0])
@pytest.mark.parametrize("why", ["bound", "kill_switch", "not_qwen4"])
def test_a_cache_that_keeps_half_its_room_keeps_the_full_raise(
    tmp_path, _moe_cache_host, monkeypatch, raise_cost_gib, why
):
    if why != "not_qwen4":
        monkeypatch.setattr(lc.LlamaCppBackend, "_moe_cache_on_any_spill", lambda self, path: True)
    if why == "bound":
        monkeypatch.setattr(lc, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    if why == "kill_switch":
        monkeypatch.setenv("UNSLOTH_MOE_UB_CACHE_ROOM", "off")
    placement._ubatch_sized_compute_buffer(monkeypatch, raise_cost_gib)
    for sub in ("off", "auto"):
        (tmp_path / sub).mkdir()
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "off")
    _backend, cmd = _spilled_moe(tmp_path / "off")
    searched = _ctx(cmd)
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "auto")
    _backend, cmd = _spilled_moe(tmp_path / "auto")
    assert placement._has_moe_cache(cmd), cmd
    assert placement._ubatch_values(cmd) == ["2048"], cmd
    assert _ctx(cmd) == searched, cmd


@pytest.mark.parametrize("raise_cost_gib", [1.5, 2.0])
def test_the_cache_keeps_the_auto_context_when_no_raise_keeps_its_room(
    tmp_path, _moe_cache_host, monkeypatch, raise_cost_gib
):
    monkeypatch.setattr(lc.LlamaCppBackend, "_moe_cache_on_any_spill", lambda self, path: True)
    monkeypatch.setattr(lc, "_MOE_SPILL_PARTIAL_N_UBATCHES", ())
    placement._ubatch_sized_compute_buffer(monkeypatch, raise_cost_gib)
    for sub in ("off", "auto"):
        (tmp_path / sub).mkdir()
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "off")
    _backend, cmd = _spilled_moe(tmp_path / "off")
    searched = _ctx(cmd)
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "auto")
    _backend, cmd = _spilled_moe(tmp_path / "auto")
    assert placement._has_moe_cache(cmd), cmd
    assert placement._ubatch_values(cmd) == [], cmd
    assert _ctx(cmd) == searched, cmd


def test_a_smaller_raise_keeps_the_whole_spilled_context(tmp_path, _moe_cache_host, monkeypatch):
    # Only the full micro-batch grows the compute buffer here.
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", "off")
    placement._ubatch_sized_compute_buffer(monkeypatch, 2.0)
    for sub in ("off", "auto"):
        (tmp_path / sub).mkdir()
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "off")
    _backend, cmd = _spilled_moe(tmp_path / "off")
    searched = _ctx(cmd)
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "auto")
    _backend, cmd = _spilled_moe(tmp_path / "auto")
    assert placement._ubatch_values(cmd) == [str(lc._MOE_SPILL_PARTIAL_N_UBATCHES[0])], cmd
    assert _ctx(cmd) == searched, cmd


@pytest.mark.parametrize(
    "n_ctx, ubatch", [(1048576, []), (0, ["2048"])], ids = ["explicit_1m", "auto"]
)
def test_the_raise_is_priced_at_the_loads_own_context(
    tmp_path, _moe_cache_host, monkeypatch, n_ctx, ubatch
):
    monkeypatch.setattr(lc, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    # Qwen4 context scratch grows with micro-batch x context, about 6 bytes per pair.
    monkeypatch.setattr(
        LlamaCppBackend,
        "_compute_buffer_ctx_bytes",
        lambda self, n_ctx, n_ubatch = None, *a, **k: 6 * int(n_ubatch or 512) * int(n_ctx),
    )
    _backend, cmd = _spilled_moe(tmp_path, n_ctx = n_ctx)
    assert placement._ubatch_values(cmd) == ubatch, cmd


def _spilled_qwen4(tmp_path, **load_kwargs):
    return _spilled_arch(tmp_path, "qwen4exp", "unsloth/Qwen4-GGUF", **load_kwargs)


def _spilled_arch(
    tmp_path,
    arch,
    model_identifier,
    *,
    expert_used = None,
    avail_mib = 64 * 1024,
    **load_kwargs,
):
    backend, gguf = placement._moe_backend(
        tmp_path, size_gib = 33, memory = [(0, 23_900, 24_576)], moe = True
    )
    if expert_used is not None:
        backend._expert_used_count = expert_used
    backend._context_length = 1048576
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * 25 * 1024
    backend._available_system_memory_mib = avail_mib if callable(avail_mib) else lambda: avail_mib
    backend._gguf_tensor_scan = lambda _path: (arch, dict(_TABLE_TENSORS), int(20 * GIB))
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: caps
    cmd = placement._launch(
        backend, gguf, model_identifier = model_identifier, n_ctx = 0, **load_kwargs
    )["cmd"]
    return backend, cmd


def _mapped_load_ram_short(monkeypatch):
    real_fit = LlamaCppBackend._fit_derived_load_mode

    def fit(self, **kw):
        if kw.get("host_only_bytes", 0) >= lc._LLAMA_SERVER_HOST_MIB * MIB:
            return None
        return real_fit(self, **kw)

    monkeypatch.setattr(LlamaCppBackend, "_fit_derived_load_mode", fit)


def test_the_mmap_cache_drop_truth_table():
    dropped = lc._moe_cache_dropped_by_mmap
    assert dropped(None, None, [], {})
    # Studio's own pinned load keeps the cache.
    assert not dropped("none", None, [], {})
    # A load mode named elsewhere decides at launch.
    assert not dropped(None, "none", [], {})
    assert not dropped(None, None, ["--load-mode", "none"], {})
    assert not dropped(None, None, [], {"LLAMA_ARG_LOAD_MODE": "none"})


@pytest.mark.parametrize("pinned", [True, False], ids = ["pinned", "mmap"])
def test_a_cache_the_mmap_load_drops_is_never_priced(
    tmp_path, _moe_cache_host, monkeypatch, pinned
):
    monkeypatch.setattr(lc, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    # A memory-mapped load drops the cache, so the raise and MTP floor must be priced without it.
    placement._ubatch_sized_compute_buffer(monkeypatch, 2.0)
    monkeypatch.setattr(lc, "_MOE_SPILL_PARTIAL_N_UBATCHES", ())
    shares = []
    real_floor = lc._spill_mtp_below_floor
    monkeypatch.setattr(
        lc,
        "_spill_mtp_below_floor",
        lambda share, **kw: shares.append(share) or real_floor(share, **kw),
    )
    for sub in ("ref", "run"):
        (tmp_path / sub).mkdir()
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "off")
    _backend, ref = _spilled_qwen4(tmp_path / "ref")
    assert placement._ubatch_values(ref) == [], ref
    ref_share = shares[-1]
    assert ref_share is not None
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "auto")
    if not pinned:
        monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: False)
        # RAM still holds pinned experts; only the mapped cache is off, so the drop decides.
        monkeypatch.setenv(lc._MOE_CACHE_MMAP_ENV, "off")
    shares.clear()
    _backend, cmd = _spilled_qwen4(tmp_path / "run")
    if pinned:
        assert placement._has_moe_cache(cmd), cmd
        assert placement._ubatch_values(cmd) == ["2048"], cmd
    else:
        assert not placement._has_moe_cache(cmd), cmd
        assert placement._ubatch_values(cmd) in ([], ["512"]), cmd
        assert shares[-1] == pytest.approx(ref_share)


@pytest.mark.parametrize("pinned", [True, False], ids = ["cached", "mmap"])
def test_the_spilled_qwen4_mtp_floor_follows_the_expert_cache(
    tmp_path, _moe_cache_host, monkeypatch, pinned
):
    calls = []
    real_floor = lc._spill_mtp_below_floor

    def floor(share, **kw):
        calls.append(kw.get("cached", False))
        return real_floor(share, **kw)

    monkeypatch.setattr(lc, "_spill_mtp_below_floor", floor)
    if not pinned:
        monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: False)
        monkeypatch.setenv(lc._MOE_CACHE_MMAP_ENV, "off")
    _backend, cmd = _spilled_qwen4(tmp_path)
    assert placement._has_moe_cache(cmd) == pinned, cmd
    assert calls and calls[-1] == pinned


@pytest.mark.parametrize("small_growth_fits", [True, False], ids = ["pins", "stays_mmap"])
def test_qwen4_pins_only_together_with_the_expert_cache(
    tmp_path, _moe_cache_host, monkeypatch, small_growth_fits
):
    # Pinning for the cache caps the prompt cache to stay in the safe share; never pin without the cache.
    limit = 2 * GIB

    def keeps(
        self,
        fit_kwargs,
        growth_bytes,
        *,
        announce = True,
    ):
        return small_growth_fits and growth_bytes <= limit

    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", keeps)
    if not small_growth_fits:
        _mapped_load_ram_short(monkeypatch)
    _backend, cmd = _spilled_qwen4(tmp_path)
    if small_growth_fits:
        assert placement._has_moe_cache(cmd), cmd
        assert _flag(cmd, "--load-mode") == "none", cmd
        cache_mib = int(_flag(cmd, "--cache-ram"))
        assert 0 <= cache_mib * MIB + lc._LLAMA_SERVER_HOST_MIB * MIB <= limit, cmd
    else:
        assert not placement._has_moe_cache(cmd), cmd
        assert _flag(cmd, "--load-mode") != "none", cmd


def test_the_expert_cache_pins_only_the_experts_the_fit_leaves_on_the_cpu():
    host = lc._moe_cache_host_expert_bytes
    assert host(20 * GIB, 8 * GIB) == 8 * GIB
    assert host(20 * GIB, 30 * GIB) == 20 * GIB
    assert host(20 * GIB, -1.0) == 0
    assert host(20 * GIB, None) == 20 * GIB
    assert host(0, 8 * GIB) == 0


@pytest.mark.parametrize(
    "arch, ident, pins",
    [
        ("gemma4", "unsloth/gemma-4-26B-A4B-it-GGUF", True),
        ("qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF", True),
        ("gpt-oss", "unsloth/gpt-oss-20b-GGUF", False),
    ],
    ids = ["gemma4_pins", "qwen3moe_pins", "gpt_oss_keeps_its_plan"],
)
def test_moe_families_pin_for_the_expert_cache(
    tmp_path, _moe_cache_host, monkeypatch, arch, ident, pins
):
    # A spilled gemma-4 left memory-mapped thrashes the page cache, so it is pinned like Qwen4.
    limit = 2 * GIB
    monkeypatch.setattr(
        LlamaCppBackend,
        "_pinned_load_mode_keeps",
        lambda self, fit_kwargs, growth_bytes, *, announce = True: growth_bytes <= limit,
    )
    backend, cmd = _spilled_arch(tmp_path, arch, ident, expert_used = 8)
    if pins:
        assert placement._has_moe_cache(cmd), cmd
        assert _flag(cmd, "--load-mode") == "none", cmd
    else:
        # The plan the kill switch launches, i.e. main's.
        monkeypatch.setenv(lc._MOE_CACHE_ALL_ENV, "off")
        (tmp_path / "off").mkdir()
        _b, off = _spilled_arch(tmp_path / "off", arch, ident, expert_used = 8)
        keys = ("--load-mode", "--moe-cache-mib", "--cache-ram", "--ubatch-size", "-c")
        assert [_flag(cmd, k) for k in keys] == [_flag(off, k) for k in keys]
    assert backend._moe_pins_for_cache(None) is pins


@pytest.mark.parametrize("page_cache_holds", [True, False], ids = ["mapped_cache", "no_cache"])
def test_a_refused_pin_keeps_the_expert_cache_on_a_mapped_load_ram_holds(
    tmp_path, _moe_cache_host, monkeypatch, page_cache_holds
):
    # Pinning refused: the cache rides the mmap load only if RAM holds it all plus server growth.
    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: False)
    if not page_cache_holds:
        _mapped_load_ram_short(monkeypatch)
    _backend, cmd = _spilled_qwen4(tmp_path)
    assert _flag(cmd, "--load-mode") != "none", cmd
    if page_cache_holds:
        assert placement._has_moe_cache(cmd), cmd
    else:
        assert not placement._has_moe_cache(cmd), cmd


@pytest.mark.parametrize("gate", ["kill_switch", "rocm"])
def test_the_mapped_expert_cache_stays_off_where_it_was_not_measured(
    tmp_path, _moe_cache_host, monkeypatch, gate
):
    # ROCm without the reuse change re-uploads pageable experts every batch, so no mmap cache.
    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: False)
    if gate == "kill_switch":
        monkeypatch.setenv(lc._MOE_CACHE_MMAP_ENV, "off")
    else:
        monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: True))
    _backend, cmd = _spilled_qwen4(tmp_path)
    assert _flag(cmd, "--load-mode") != "none", cmd
    assert not placement._has_moe_cache(cmd), cmd


@pytest.mark.parametrize("spec_type", ["mtp", "mtp+ngram"])
def test_an_explicit_mtp_on_a_spilled_qwen4_keeps_its_depth_and_reserve(tmp_path, spec_type):
    # Spilled depth 1 vs 2 is a coin flip across consumer cards, so explicit MTP keeps the default.
    backend, cmd = _spilled_hybrid_launch(
        tmp_path / "q", "unsloth/Qwen4-GGUF", speculative_type = spec_type
    )
    _, flash_cmd = _spilled_hybrid_launch(
        tmp_path / "f", "unsloth/Qwen3.8-Flash-Next-GGUF", speculative_type = spec_type
    )
    assert "draft-mtp" in (_flag(cmd, "--spec-type") or ""), cmd
    assert _flag(cmd, "--spec-draft-n-max") == str(lc._QWEN4_MTP_DRAFT_N_MAX), cmd
    assert backend._spec_draft_n_max is None
    assert int(_flag(cmd, "--fit-target")) == int(_flag(flash_cmd, "--fit-target")) + (
        lc._SPILLED_MOE_MTP_SCRATCH_MIB
    )


@pytest.mark.parametrize(
    "load_kwargs",
    [{"cache_ram": 8192}, {"extra_args": ["--cache-ram", "8192"]}],
    ids = ["request", "extras"],
)
def test_a_named_prompt_cache_is_priced_in_the_pin_for_the_expert_cache(
    tmp_path, _moe_cache_host, monkeypatch, load_kwargs
):
    # Studio caps only a prompt cache it sizes itself, not a named one.
    monkeypatch.setattr(
        LlamaCppBackend,
        "_pinned_load_mode_keeps",
        lambda self, fit_kwargs, growth_bytes, *, announce = True: growth_bytes <= 2 * GIB,
    )
    _backend, cmd = _spilled_qwen4(tmp_path, **load_kwargs)
    assert _flag(cmd, "--load-mode") != "none", cmd
    assert _flag(cmd, "--cache-ram") == "8192", cmd
    assert placement._has_moe_cache(cmd), cmd


@pytest.mark.parametrize(
    "load_kwargs",
    [dict(spec_draft_n_max = 3), dict(extra_args = ["--spec-draft-n-max", "3"])],
    ids = ["request", "extras"],
)
def test_an_explicit_mtp_on_a_spilled_qwen4_keeps_a_named_depth(tmp_path, load_kwargs):
    _backend, cmd = _spilled_hybrid_launch(
        tmp_path, "unsloth/Qwen4-GGUF", speculative_type = "mtp", **load_kwargs
    )
    assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
    assert _flag(cmd, "--spec-draft-n-max") == "3", cmd


@pytest.mark.parametrize("spec_type", ["auto", "mtp"])
def test_moe_layers_on_cpu_keep_the_qwen4_default_depth(tmp_path, spec_type):
    backend, gguf = placement._hybrid_mtp_backend(tmp_path, partial_offload = False)
    read = backend._read_gguf_metadata

    def read_qwen4exp(path):
        read(path)
        backend._architecture = "qwen4exp"
        backend._n_experts = 256

    backend._read_gguf_metadata = read_qwen4exp
    cmd = placement._launch_auto_spec(
        backend,
        gguf,
        model_identifier = "unsloth/Qwen4-GGUF",
        speculative_type = spec_type,
        gpu_memory_mode = "manual",
        gpu_layers = 99,
        n_cpu_moe = 20,
    )["cmd"]
    assert "--n-cpu-moe" in cmd, cmd
    assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
    assert _flag(cmd, "--spec-draft-n-max") == str(lc._QWEN4_MTP_DRAFT_N_MAX), cmd


def _rocm_without_torch(monkeypatch, signal):
    """No torch (chat-only AMD): only llama-server's backend or the host says ROCm."""
    import utils.llama_cpp_freshness as freshness
    import utils.llama_cpp_path_settings as path_settings

    # Import before the patch below: a first import under it would bind the fake for later tests.
    import utils.llama_cpp_update  # noqa: F401

    monkeypatch.setitem(sys.modules, "torch", None)
    backends = {"hip_lib": {"cpu", "hip"}, "cuda_lib": {"cpu", "cuda"}}.get(signal, set())
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda *a: frozenset(backends))
    )
    marker = {"backend": "rocm"} if signal == "rocm_marker" else None
    monkeypatch.setattr(freshness, "read_install_marker", lambda *a, **k: marker)
    vendors = {"amd"} if signal == "amd_host" else {"nvidia"}
    monkeypatch.setattr(path_settings, "host_gpu_vendors", lambda **k: vendors)


@pytest.mark.parametrize(
    "signal, rocm",
    [
        ("hip_lib", True),
        ("rocm_marker", True),
        ("amd_host", True),
        ("cuda_lib", False),
        ("none", False),
    ],
)
def test_rocm_is_read_from_llama_server_not_torch(monkeypatch, signal, rocm):
    _rocm_without_torch(monkeypatch, signal)
    assert LlamaCppBackend._host_torch_is_rocm() is False
    assert LlamaCppBackend._llama_server_runs_on_rocm("/fake/llama-server") is rocm


@pytest.mark.parametrize("signal", ["hip_lib", "rocm_marker", "amd_host"])
@pytest.mark.parametrize("pin_fits", [True, False], ids = ["pin_for_cache", "mapped_cache"])
def test_a_torchless_rocm_install_keeps_its_plan_without_the_pin_for_cache(
    tmp_path, _moe_cache_host, monkeypatch, signal, pin_fits
):
    limit = 2 * GIB
    monkeypatch.setattr(
        LlamaCppBackend,
        "_pinned_load_mode_keeps",
        lambda self, fit_kwargs, growth_bytes, *, announce = True: pin_fits and growth_bytes <= limit,
    )
    _rocm_without_torch(monkeypatch, signal)
    _backend, cmd = _spilled_qwen4(tmp_path)
    assert _flag(cmd, "--load-mode") != "none", cmd
    assert not placement._has_moe_cache(cmd), cmd


@pytest.mark.parametrize("pin_fits", [True, False], ids = ["pin_for_cache", "mapped_cache"])
def test_a_torchless_cuda_install_keeps_the_pin_for_cache(
    tmp_path, _moe_cache_host, monkeypatch, pin_fits
):
    limit = 2 * GIB
    monkeypatch.setattr(
        LlamaCppBackend,
        "_pinned_load_mode_keeps",
        lambda self, fit_kwargs, growth_bytes, *, announce = True: pin_fits and growth_bytes <= limit,
    )
    _rocm_without_torch(monkeypatch, "cuda_lib")
    _backend, cmd = _spilled_qwen4(tmp_path)
    assert placement._has_moe_cache(cmd), cmd
    assert (_flag(cmd, "--load-mode") == "none") is pin_fits, cmd


def _qwen4_on_24gb(tmp_path, free_mib):
    backend, gguf = placement._backend(tmp_path, vulkan = False, memory = [(0, free_mib, 24_576)])
    backend._get_gguf_size_bytes = lambda _path: int(16 * GIB)
    backend._n_layers = 40
    backend._n_experts = 256
    backend._leading_dense_block_count = 0
    backend._context_length = 262144
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * 40 * 1024
    backend._available_system_memory_mib = lambda: 64 * 1024
    backend._gguf_tensor_scan = lambda _path: (
        "qwen4exp",
        {"token_embd.weight": int(0.5 * GIB), "output.weight": int(0.5 * GIB)},
        int(14 * GIB),
    )
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: caps
    return placement._launch(
        backend,
        gguf,
        model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
        n_ctx = 0,
        cache_type_kv = "q8_0",
    )["cmd"]


@pytest.mark.parametrize(
    "free_mib, resident_ctx, spills",
    [
        (22_500, 11520, True),
        (23_000, 24320, True),
        (23_330, 32768, True),
        (23_340, 33024, False),
        (23_500, 37120, False),
        (24_000, 49920, False),
    ],
)
def test_qwen4_spills_a_short_resident_plan_only_when_the_capped_spill_doubles_it(
    tmp_path, _moe_cache_host, monkeypatch, free_mib, resident_ctx, spills
):
    monkeypatch.setenv(lc._QWEN4_CTX_POLICY_ENV, "off")
    (tmp_path / "off").mkdir()
    assert _ctx(_qwen4_on_24gb(tmp_path / "off", free_mib)) == resident_ctx
    monkeypatch.delenv(lc._QWEN4_CTX_POLICY_ENV)
    (tmp_path / "on").mkdir()
    cmd = _qwen4_on_24gb(tmp_path / "on", free_mib)
    if not spills:
        assert _ctx(cmd) == resident_ctx and not placement._has_moe_cache(cmd), cmd
        return
    monkeypatch.setenv(lc._MOE_EDGE_CTX_ENV, "0")
    (tmp_path / "capped").mkdir()
    capped = _qwen4_on_24gb(tmp_path / "capped", free_mib)
    assert _ctx(capped) == lc._QWEN4_SPILL_CTX_CAP and placement._has_moe_cache(capped), capped
    # The longer plan (UNSLOTH_MOE_EDGE_CTX) may lift the cap, but not with fewer slots or a smaller micro-batch.
    assert _ctx(cmd) >= _ctx(capped) and placement._has_moe_cache(cmd), cmd
    for flag in ("--parallel", "--ubatch-size"):
        long, short = (int(c[c.index(flag) + 1]) for c in (cmd, capped))
        assert long >= short, (flag, cmd, capped)
