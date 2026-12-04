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
):
    backend, gguf = placement._moe_backend(
        tmp_path, size_gib = 33, memory = [(0, 23_900, 24_576)], moe = moe
    )
    backend._context_length = 1048576
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * kv_per_cell
    backend._available_system_memory_mib = lambda: 64 * 1024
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
    # Without it the measured band holds.
    assert admits(0.05, drafter = False) is False
    assert admits(0.9, drafter = False) is False
    # The switch still wins both ways.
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
    # Most of 15 GiB of experts spill off an 8 GB card: under the band's floor.
    _backend, cmd = placement._cache_launch(
        tmp_path,
        memory = [(0, 8_000, 8_192)],
        arch = "qwen4exp",
        model_identifier = identifier,
    )
    assert placement._has_moe_cache(cmd) is cached, cmd


def test_every_launch_gpu_holds_its_compute_reserve():
    """The spilling launch keeps every GPU, so a context the pooled budget admits still stops where the smallest
    card can no longer hold its replicated compute scratch."""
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


def test_a_spilled_qwen4_keeps_embedded_mtp_at_one_drafted_token(tmp_path):
    backend, cmd = _spilled_hybrid_launch(tmp_path / "q", "unsloth/Qwen4-GGUF")
    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
    assert _flag(cmd, "--spec-draft-n-max") == str(lc._SPILLED_MOE_MTP_DRAFT_N_MAX)
    assert backend.spec_fallback_reason is None
    # The depth is Studio's pick, not a requested one, so an unchanged reload still matches.
    assert backend._spec_draft_n_max is None

    flash, flash_cmd = _spilled_hybrid_launch(tmp_path / "f", "unsloth/Qwen3.8-Flash-Next-GGUF")
    assert _flag(flash_cmd, "--spec-type") == "none", flash_cmd
    assert flash.spec_fallback_reason == "mtp_partial_offload"
    # The kept head's draft context grows past what the fitter measures: that much more stays free.
    assert int(_flag(cmd, "--fit-target")) == int(_flag(flash_cmd, "--fit-target")) + (
        lc._SPILLED_MOE_MTP_SCRATCH_MIB
    )


def test_a_spilled_qwen4_drops_mtp_after_the_no_vram_recovery(tmp_path, monkeypatch):
    # OOM recovery sets drafter_no_vram and drops the MTP overhead from the fit: MTP must stay off.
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
        # An explicit context wins over the head.
        ("unsloth/Qwen4-GGUF", 8192, False),
    ],
)
def test_auto_context_shrinks_to_keep_the_qwen4_mtp_head(
    tmp_path, monkeypatch, identifier, n_ctx, kept
):
    # The head misses at the Auto context and fits at half of it, below the MLA heads' floor.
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
    # Expert cache at any spill, spilled MTP and the Auto context that keeps the head.
    assert b._moe_cache_on_any_spill(case["path"]) is expected
    assert bool(b._spilled_mtp_scratch_mib(case["path"], "auto", None, None)) is expected
    # Draft depth.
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
    # Four slots fit the head only at half context; two fit at full context, so slots drop first.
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


def test_qwen4_pays_context_when_fewer_slots_cannot_hold_its_head(tmp_path, monkeypatch):
    backend, gguf = placement._tight_embedded_mtp_backend(
        tmp_path, monkeypatch, architecture = "qwen4exp", floor = 8192
    )
    caps = {**backend.probe_server_capabilities(), "supports_kv_unified": True}
    backend.probe_server_capabilities = lambda _binary = None: caps
    _qwen4_named(backend)
    result = placement._launch_default_slots(backend, gguf, model_identifier = "unsloth/Qwen4-GGUF")
    assert placement._launched(result, "--spec-type") == "draft-mtp"
    assert placement._launched(result, "--parallel") == "4"
    assert placement._launched(result, "-c") == "4096"


def test_the_spilled_qwen4_residency_floor():
    floor = lc._SPILLED_MOE_MTP_MIN_RESIDENT_SHARE
    assert lc._spill_mtp_below_floor(floor / 2)
    assert not lc._spill_mtp_below_floor(floor)
    assert not lc._spill_mtp_below_floor(None)


@pytest.mark.parametrize("below, kept", [(True, False), (False, True)])
def test_a_spilled_qwen4_keeps_mtp_only_above_the_residency_floor(
    tmp_path, monkeypatch, below, kept
):
    monkeypatch.setattr(lc, "_spill_mtp_below_floor", lambda _share: below)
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
    monkeypatch.setattr(lc, "_spill_mtp_below_floor", lambda _share: True)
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
    monkeypatch.setattr(lc, "_spill_mtp_below_floor", lambda _share: True)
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
    # Without the expert cache, evicted experts run from host RAM: the residency limit decides.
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
        # The raise passes at the floor context: the context stops where it still passes.
        assert placement._ubatch_values(cmd) == ["2048"], cmd
        assert lc._AUTO_OFFLOAD_CTX < _ctx(cmd) < searched, cmd
    else:
        # Not even the floor keeps it: the context is not traded for nothing.
        assert placement._ubatch_values(cmd) == [], cmd
        assert _ctx(cmd) == searched, cmd


@pytest.mark.parametrize("raise_cost_gib", [1.5, 2.0])
def test_the_expert_cache_keeps_the_raise_at_the_whole_spilled_context(
    tmp_path, _moe_cache_host, monkeypatch, raise_cost_gib
):
    # The cache-served raise mechanism (#21311 band; Studio keeps lc._MOE_SPILL_CACHE_MIN_KEPT).
    monkeypatch.setattr(lc, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    # The cache serves the experts the larger compute buffer evicts, so neither gives way.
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


def test_a_smaller_raise_keeps_the_whole_spilled_context(tmp_path, _moe_cache_host, monkeypatch):
    # Only the full micro-batch grows the compute buffer here: 1536 keeps the experts and the context.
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
    # The cache-served raise mechanism (#21311 band; Studio keeps lc._MOE_SPILL_CACHE_MIN_KEPT).
    monkeypatch.setattr(lc, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    # Qwen4's context scratch grows with micro-batch x context (about 6 bytes per pair): at a 1M
    # context the 2048 buffer leaves no room for the dense weights, at the Auto context it fits.
    monkeypatch.setattr(
        LlamaCppBackend,
        "_compute_buffer_ctx_bytes",
        lambda self, n_ctx, n_ubatch = None, *a, **k: 6 * int(n_ubatch or 512) * int(n_ctx),
    )
    _backend, cmd = _spilled_moe(tmp_path, n_ctx = n_ctx)
    assert placement._ubatch_values(cmd) == ubatch, cmd


@pytest.mark.parametrize(
    "before, after, floor_applies, serves",
    [
        # Half the resident room kept, no drafter floor: the cache serves the evicted experts.
        (0.82, 0.42, False, True),
        # Below half: the cache no longer serves them.
        (0.82, 0.40, False, False),
        # A spilled Auto MTP head stands down below its floor: crossing it is a decode loss.
        (0.82, 0.42, True, False),
        (0.69, 0.48, True, False),
        # Staying above the floor, or already below it before the raise, changes no drafter.
        (0.90, 0.60, True, True),
        (0.45, 0.30, True, True),
        (None, 0.5, True, False),
        (0.8, None, False, False),
    ],
)
def test_the_cache_serves_a_raise_only_while_the_drafter_stays(
    monkeypatch, before, after, floor_applies, serves
):
    # The rule at a half-room band and a 50% floor; Studio's own values are pinned below.
    monkeypatch.setattr(lc, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    monkeypatch.setattr(lc, "_SPILLED_MOE_MTP_MIN_RESIDENT_SHARE", 0.5)
    assert (
        lc._moe_cache_serves_raise_share(before, after, mtp_floor_applies = floor_applies) is serves
    )


def _spilled_mtp_moe(
    tmp_path,
    *,
    identifier = "unsloth/Qwen4-35B-A3B-GGUF",
    **load_kwargs,
):
    # Qwen4 with an embedded MTP head, ~69% of its routed experts resident on the card.
    backend, gguf = placement._moe_backend(tmp_path, size_gib = 33, memory = [(0, 19_000, 32_000)])
    read = backend._read_gguf_metadata

    def read_qwen4exp(path):
        read(path)
        backend._architecture = "qwen4exp"
        backend._nextn_predict_layers = 1
        backend._n_kv_heads = 4
        backend._n_heads = 24
        backend._embedding_length = 2048
        backend._kv_key_length = 256
        backend._kv_value_length = 256
        # Hybrid (recurrent + full attention), like Qwen4.
        backend._full_attention_interval = 4
        backend._ssm_inner_size = 4096
        backend._ssm_state_size = 128
        backend._ssm_group_count = 16
        backend._ssm_conv_kernel = 4

    backend._read_gguf_metadata = read_qwen4exp
    backend._context_length = 1048576
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * 25 * 1024
    backend._available_system_memory_mib = lambda: 64 * 1024
    backend._gguf_tensor_scan = lambda _path: ("qwen4exp", dict(_TABLE_TENSORS), 20 * GIB)
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    caps.update(
        {
            "mtp_token": "draft-mtp",
            "spec_draft_n_max_flag": "--spec-draft-n-max",
            "supports_fit_target": True,
        }
    )
    backend.probe_server_capabilities = lambda _binary = None: caps
    load_kwargs.setdefault("n_ctx", 32768)
    cmd = placement._launch(backend, gguf, model_identifier = identifier, **load_kwargs)["cmd"]
    return backend, cmd


@pytest.mark.parametrize(
    "load_kwargs, ubatch",
    [
        # The full raise takes the resident share ~69% -> ~48%, under the MTP head's 50% floor: the
        # cache does not serve that, so the smaller raise (only 2048 grows this buffer) is kept.
        (dict(), "1536"),
        # No drafter, or one the floor does not steer: the cache serves the full raise as before.
        (dict(speculative_type = "off"), "2048"),
        (dict(spec_draft_n_max = 2), "2048"),
        (dict(extra_args = ["--spec-draft-n-max", "1"]), "2048"),
        (dict(identifier = "unsloth/Qwen3.8-Flash-Next-GGUF"), "2048"),
    ],
    ids = ["auto_mtp", "spec_off", "named_depth", "extras_depth", "not_qwen4"],
)
def test_a_cache_served_raise_never_drops_a_spilled_mtp_head(
    tmp_path, _moe_cache_host, monkeypatch, load_kwargs, ubatch
):
    # The cache-served raise mechanism (#21311 band; Studio keeps lc._MOE_SPILL_CACHE_MIN_KEPT).
    monkeypatch.setattr(lc, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    monkeypatch.setattr(lc, "_SPILLED_MOE_MTP_MIN_RESIDENT_SHARE", 0.5)
    placement._ubatch_sized_compute_buffer(monkeypatch, 4.0)
    _backend, cmd = _spilled_mtp_moe(tmp_path, **load_kwargs)
    assert placement._has_moe_cache(cmd), cmd
    assert placement._ubatch_values(cmd) == [ubatch], cmd


@pytest.mark.parametrize(
    "head_gib, spill_ub, resident",
    [
        # The head's blocks load only with draft-mtp: without them the target fits the card, so Auto
        # drops the drafter for full residency and takes the largest micro-batch that still fits.
        (2, "auto", True),
        (2, "off", True),
        # The same card when the head costs nothing to drop: the spilled MTP plan stays.
        (0, "auto", False),
    ],
    ids = ["head_freed", "head_freed_no_raise", "no_head_bytes"],
)
def test_a_qwen4_drafter_gives_way_to_a_full_fit(
    tmp_path, _moe_cache_host, monkeypatch, head_gib, spill_ub, resident
):
    monkeypatch.setattr(
        LlamaCppBackend,
        "_unloaded_nextn_bytes",
        lambda self, _path, experts_only = False: int(head_gib * GIB * (0.9 if experts_only else 1)),
    )
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", spill_ub)
    real = placement._moe_backend
    monkeypatch.setattr(
        placement,
        "_moe_backend",
        lambda tmp_path, *, size_gib, memory, moe = True: real(
            tmp_path, size_gib = size_gib, memory = [(0, 28_000, 48_000)], moe = moe
        ),
    )
    _backend, cmd = _spilled_mtp_moe(tmp_path)
    if resident:
        assert _flag(cmd, "--fit") == "off", cmd
        assert _flag(cmd, "--spec-type") != "draft-mtp", cmd
        assert not placement._has_moe_cache(cmd), cmd
        assert placement._ubatch_values(cmd) == (["1536"] if spill_ub == "auto" else []), cmd
    else:
        assert _flag(cmd, "--fit") == "on", cmd
        assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
        assert _flag(cmd, "--spec-draft-n-max") == "1", cmd


@pytest.mark.parametrize(
    "free_mib, spec, n_max, ubatch",
    [
        # ~44% resident with the head at the default micro-batch: below its floor the head stands down
        # first, so the raise is priced without it (the cache serves the full one).
        (14_000, "none", None, "2048"),
        # ~54%: the head stays and the raise must not take it under the floor: the smaller one.
        (16_000, "draft-mtp", "1", "1536"),
    ],
    ids = ["below_floor", "above_floor"],
)
def test_a_spilled_qwen4_head_is_decided_before_the_raise(
    tmp_path, _moe_cache_host, monkeypatch, free_mib, spec, n_max, ubatch
):
    # Floor and band as in the shares below (Studio's own values are pinned elsewhere).
    monkeypatch.setattr(lc, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    monkeypatch.setattr(lc, "_SPILLED_MOE_MTP_MIN_RESIDENT_SHARE", 0.5)
    placement._ubatch_sized_compute_buffer(monkeypatch, 1.0)
    real = placement._moe_backend
    monkeypatch.setattr(
        placement,
        "_moe_backend",
        lambda tmp_path, *, size_gib, memory, moe = True: real(
            tmp_path, size_gib = size_gib, memory = [(0, free_mib, 32_000)], moe = moe
        ),
    )
    _backend, cmd = _spilled_mtp_moe(tmp_path)
    assert _flag(cmd, "--spec-type") == spec, cmd
    assert _flag(cmd, "--spec-draft-n-max") == n_max, cmd
    assert placement._ubatch_values(cmd) == [ubatch], cmd
    assert placement._has_moe_cache(cmd), cmd


def test_studios_spill_rule_values():
    # RTX 5090 held to 16 GB, Qwen4 at 256K: a raise the cache serves at half its room still cost
    # decode (ub 1024 / 2048: -4% / -10%), and MTP 1 at a 32% priced share decoded 4% faster.
    assert lc._MOE_SPILL_CACHE_MIN_KEPT == 1 - lc._MOE_SPILL_UB_MAX_RESIDENT_LOSS
    assert lc._SPILLED_MOE_MTP_MIN_RESIDENT_SHARE <= 0.32
    assert lc._moe_cache_serves_raise_share(0.82, 0.42) is False
    assert lc._moe_cache_serves_raise_share(0.82, 0.75) is True


@pytest.mark.parametrize("spill_ub, ubatch", [("auto", "1536"), ("on", "2048")])
def test_a_raise_the_residency_rule_allows_still_keeps_a_spilled_mtp_head(
    tmp_path, _moe_cache_host, monkeypatch, spill_ub, ubatch
):
    # ~52% resident with the head; the full raise loses ~6% (inside the residency rule) but lands at
    # ~49%, under a 50% floor: Auto keeps the head and the smaller raise; a forced raise stays as asked.
    monkeypatch.setattr(lc, "_SPILLED_MOE_MTP_MIN_RESIDENT_SHARE", 0.5)
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", spill_ub)
    placement._ubatch_sized_compute_buffer(monkeypatch, 0.3)
    real = placement._moe_backend
    monkeypatch.setattr(
        placement,
        "_moe_backend",
        lambda tmp_path, *, size_gib, memory, moe = True: real(
            tmp_path, size_gib = size_gib, memory = [(0, 15_500, 32_000)], moe = moe
        ),
    )
    _backend, cmd = _spilled_mtp_moe(tmp_path)
    assert placement._ubatch_values(cmd) == [ubatch], cmd
    if spill_ub == "auto":
        assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
        assert _flag(cmd, "--spec-draft-n-max") == "1", cmd
