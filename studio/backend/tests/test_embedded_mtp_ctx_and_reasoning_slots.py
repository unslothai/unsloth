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
import test_spilled_moe_auto_context as spilled  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

GIB = 1024**3


def test_the_embedded_head_context_bound():
    pays = lc._embedded_mtp_pays_ctx
    floor = lc._FAST_MTP_MIN_CTX
    assert pays(206848, 185344)
    assert pays(98816, 84992)
    assert not pays(98816, 82944)
    assert not pays(8192, 4096)
    assert pays(floor + 4096, floor)
    assert pays(floor + 4096, floor - 256)
    trim_floor = lc._DRAFTER_TRIM_CTX_FLOOR
    assert pays(trim_floor + 4096, trim_floor)
    assert not pays(trim_floor + 4096, trim_floor - 256)
    assert not pays(8192, 7168)
    assert pays(8192, 8192)
    assert not pays(8192, 0)
    assert not pays(8192, 9000)


def _embedded_qwen35(
    tmp_path,
    monkeypatch,
    *,
    ctx_with: int,
    floor: int = 4096,
    mla = False,
):
    backend, gguf = placement._tight_embedded_mtp_backend(
        tmp_path, monkeypatch, architecture = "qwen35", floor = floor
    )
    read = backend._read_gguf_metadata

    def read_qwen35(path):
        read(path)
        backend._kv_lora_rank = 512 if mla else None

    backend._read_gguf_metadata = read_qwen35
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *a, **k: (
        8 * GIB if n_ctx > ctx_with else 4 * GIB
    )
    backend._fit_context_to_vram = lambda requested, *a, mtp_engaged = False, **k: (
        min(requested, ctx_with) if mtp_engaged else requested
    )
    return backend, gguf


def _spec(cmd):
    return spilled._last_value(cmd, "--spec-type")


@pytest.mark.parametrize(
    "ctx_with, floor, kept",
    [
        (7168, 4096, True),
        (6912, 4096, False),
        (7168, 8192, False),
    ],
)
def test_a_dense_embedded_head_pays_a_bounded_context(tmp_path, monkeypatch, ctx_with, floor, kept):
    backend, gguf = _embedded_qwen35(tmp_path, monkeypatch, ctx_with = ctx_with, floor = floor)
    cmd = placement._launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 1)["cmd"]
    if kept:
        assert _spec(cmd) == "draft-mtp", cmd
        assert spilled._last_value(cmd, "-c") == str(ctx_with), cmd
        assert backend.spec_fallback_reason != "drafter_no_vram"
    else:
        assert "draft-mtp" not in cmd, cmd
        assert spilled._last_value(cmd, "-c") == "8192", cmd
        assert backend.spec_fallback_reason == "drafter_no_vram"


def test_an_mla_head_off_the_fast_list_still_drops(tmp_path, monkeypatch):
    # Within the bound, but MLA heads keep their own rule (fast list only).
    backend, gguf = _embedded_qwen35(tmp_path, monkeypatch, ctx_with = 7168, mla = True)
    monkeypatch.setenv("UNSLOTH_MLA_MTP_ENABLED", "1")
    cmd = placement._launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 1)["cmd"]
    assert "draft-mtp" not in cmd, cmd
    assert backend.spec_fallback_reason == "drafter_no_vram"


def test_an_explicit_context_still_drops_the_head(tmp_path, monkeypatch):
    backend, gguf = _embedded_qwen35(tmp_path, monkeypatch, ctx_with = 7168)
    cmd = placement._launch_auto_8k(backend, gguf, n_ctx = 8192, n_parallel = 1)["cmd"]
    assert "draft-mtp" not in cmd, cmd
    assert spilled._last_value(cmd, "-c") == "8192", cmd


def test_default_slots_still_shrink_before_the_context(tmp_path):
    gb = GIB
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
            and base + gb + mtp_overhead_fn(ctx) > budget_mib * 1024**2
        ):
            ctx = ctx * 7 // 8 // 256 * 256
        return ctx

    backend._fit_context_to_vram = fit
    result = placement._launch_default_slots(backend, gguf)
    assert placement._launched(result, "--spec-type") == "draft-mtp"
    assert placement._launched(result, "--parallel") == "2"
    assert placement._launched(result, "-c") == "8192"


@pytest.mark.parametrize(
    "cands, goal, slots",
    [
        ([(2, 47872), (1, 53760)], 131072, 1),
        ([(3, 40000), (2, 53760), (1, 53760)], 131072, 2),
        ([(2, 140000), (1, 150000)], 131072, 2),
        ([(2, 47872), (1, 53760)], 0, 2),
    ],
)
def test_the_drafter_slot_cut_keeps_context_first(cands, goal, slots):
    assert lc._mtp_slot_pick(cands, goal) == slots


def test_the_context_first_slot_pick_has_a_switch():
    assert lc._MTP_SLOTS_CTX_FIRST_ENV == "UNSLOTH_MTP_SLOTS_CTX_FIRST"


def test_the_reasoning_slot_steps():
    assert lc._reasoning_floor_slot_steps(4) == [2, 1]
    assert lc._reasoning_floor_slot_steps(8) == [4, 2, 1]
    assert lc._reasoning_floor_slot_steps(3) == [1]
    assert lc._reasoning_floor_slot_steps(1) == []
    floor = lc._REASONING_SLOT_CTX_FLOOR
    assert lc._reasoning_floor_slots(4, 4 * floor) == 4
    assert lc._reasoning_floor_slots(4, 2 * floor) == 2
    assert lc._reasoning_floor_slots(4, 2 * floor - 256) == 1
    assert lc._reasoning_floor_slots(4, 8192) == 1
    assert lc._reasoning_floor_slots(1, 8192) == 1


def _spilled(
    tmp_path,
    *,
    moe = True,
    reasoning = True,
    from_default = True,
    n_ctx = 0,
    per_slot_gib = 1.0,
    host_gib = 64,
    n_parallel = 4,
):
    backend, gguf = placement._moe_backend(
        tmp_path, size_gib = 33, memory = [(0, 23_900, 24_576)], moe = moe
    )
    backend._context_length = 1048576
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, n_parallel = 1, **k: int(n) * 25 * 1024 + int(
        per_slot_gib * GIB
    ) * int(n_parallel or 1)
    backend._available_system_memory_mib = lambda: host_gib * 1024
    backend._gguf_tensor_scan = lambda _path: (
        "qwen35moe",
        dict(spilled._TABLE_TENSORS),
        int(20 * GIB) if moe else 0,
    )
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    caps["supports_kv_unified"] = True
    backend.probe_server_capabilities = lambda _binary = None: caps
    read = backend._read_gguf_metadata

    def read_reasoning(path):
        read(path)
        backend._supports_reasoning = reasoning

    backend._read_gguf_metadata = read_reasoning
    result = placement._launch(
        backend, gguf, n_ctx = n_ctx, n_parallel = n_parallel, n_parallel_from_default = from_default
    )
    return backend, result


@pytest.fixture
def _raise_caps_the_context(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", "off")
    # These cases price the reasoning floor against 4 default slots; the spilled MoE slot default
    # (test_moe_spill_default_slots.py) would serve 2 before the floor is reached.
    monkeypatch.setenv(lc._MOE_SPILL_SLOTS_ENV, "off")
    monkeypatch.setattr(lc, "_MOE_SPILL_PARTIAL_N_UBATCHES", ())
    placement._ubatch_sized_compute_buffer(monkeypatch, 1.5)


def test_a_reasoning_moe_drops_slots_before_the_raise_cuts_its_context(
    tmp_path, _moe_cache_host, _raise_caps_the_context
):
    (tmp_path / "plain").mkdir()
    (tmp_path / "reasoning").mkdir()
    _, plain = _spilled(tmp_path / "plain", reasoning = False)
    assert placement._launched(plain, "--parallel") == "4"
    plain_ctx = int(placement._launched(plain, "-c"))
    assert plain_ctx // 4 < lc._REASONING_SLOT_CTX_FLOOR

    backend, result = _spilled(tmp_path / "reasoning")
    ctx = int(placement._launched(result, "-c"))
    assert placement._launched(result, "--parallel") == "2", result["cmd"]
    assert ctx > plain_ctx and ctx // 2 >= lc._REASONING_SLOT_CTX_FLOOR
    assert placement._ubatch_values(result["cmd"]) == ["2048"]
    assert backend._slots_cut_for_host_ram is True
    assert backend._requested_n_parallel == 4


def test_a_smaller_or_no_raise_keeps_the_floor_before_slots_drop(
    tmp_path, _moe_cache_host, _raise_caps_the_context
):
    (tmp_path / "plain").mkdir()
    (tmp_path / "reasoning").mkdir()
    _, plain = _spilled(tmp_path / "plain", reasoning = False, per_slot_gib = 0.5)
    _, result = _spilled(tmp_path / "reasoning", per_slot_gib = 0.5)
    assert placement._launched(plain, "--parallel") == "4"
    assert placement._ubatch_values(plain["cmd"]) == ["2048"]
    assert int(placement._launched(plain, "-c")) // 4 < lc._REASONING_SLOT_CTX_FLOOR
    assert placement._launched(result, "--parallel") == "4", result["cmd"]
    assert int(placement._launched(result, "-c")) // 4 >= lc._REASONING_SLOT_CTX_FLOOR
    assert placement._ubatch_values(result["cmd"]) != ["2048"]


@pytest.mark.parametrize("moe", [True, False], ids = ["moe", "dense"])
def test_a_user_set_slot_count_is_never_touched(tmp_path, _moe_cache_host, moe):
    _, result = _spilled(tmp_path, moe = moe, from_default = False, per_slot_gib = 3.0)
    assert placement._launched(result, "--parallel") == "4", result["cmd"]


@pytest.mark.parametrize(
    "reasoning, host_gib, ctx, slots",
    [
        (True, 64, lc._REASONING_SLOT_CTX_FLOOR, "1"),
        (True, 4, lc._AUTO_OFFLOAD_CTX, "1"),
        (False, 64, lc._AUTO_OFFLOAD_CTX, "4"),
    ],
    ids = ["reasoning_fits", "reasoning_no_ram", "plain"],
)
def test_a_dense_spill_reaches_the_reasoning_floor_when_host_ram_holds_it(
    tmp_path, _moe_cache_host, monkeypatch, capsys, reasoning, host_gib, ctx, slots
):
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: host_gib * 1024)
    )
    backend, result = _spilled(tmp_path, moe = False, reasoning = reasoning, host_gib = host_gib)
    assert placement._launched(result, "-c") == str(ctx), result["cmd"]
    assert placement._launched(result, "--parallel") == slots, result["cmd"]
    assert backend._slots_cut_for_host_ram is reasoning
    limited = "a smaller quant" in capsys.readouterr().out.lower()
    assert limited is (reasoning and host_gib < 8)


def test_a_slot_cut_keeps_the_host_approved_floor(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_KV_STEP", "off")
    monkeypatch.setattr(lc, "_SPILLED_MOE_CTX_SHARE", 0.01)
    (tmp_path / "default").mkdir()
    (tmp_path / "one").mkdir()
    _, cut = _spilled(tmp_path / "default", per_slot_gib = 0.0)
    _, one = _spilled(tmp_path / "one", per_slot_gib = 0.0, n_parallel = 1, from_default = False)

    assert placement._launched(one, "-c") == str(lc._REASONING_SLOT_CTX_FLOOR), one["cmd"]
    assert placement._launched(cut, "--parallel") == "1", cut["cmd"]
    assert placement._launched(cut, "-c") == placement._launched(one, "-c"), cut["cmd"]


def test_an_explicit_context_keeps_the_default_slots(tmp_path, _moe_cache_host):
    _, result = _spilled(tmp_path, moe = False, n_ctx = 16384)
    assert placement._launched(result, "-c") == "16384", result["cmd"]
    assert placement._launched(result, "--parallel") == "4", result["cmd"]


def test_a_resident_reasoning_model_keeps_its_slots(tmp_path):
    backend, gguf, _sidecar = placement._tight_vram_backend(tmp_path, drafter_gb = 0.0)
    read = backend._read_gguf_metadata

    def read_reasoning(path):
        read(path)
        backend._supports_reasoning = True

    backend._read_gguf_metadata = read_reasoning
    caps = {**backend.probe_server_capabilities(), "supports_kv_unified": True}
    backend.probe_server_capabilities = lambda _binary = None: caps
    result = placement._launch_default_slots(backend, gguf)
    assert placement._launched(result, "--parallel") == "4", result["cmd"]


def _plan(result):
    cmd = result["cmd"]
    return (
        placement._launched(result, "--parallel"),
        placement._launched(result, "-c"),
        placement._ubatch_values(cmd),
    )


@pytest.mark.parametrize("per_slot_gib", [1.0, 3.0], ids = ["two_slots", "one_slot"])
def test_a_user_set_count_gets_the_plan_the_default_cut_lands_on(
    tmp_path, _moe_cache_host, _raise_caps_the_context, per_slot_gib
):
    (tmp_path / "default").mkdir()
    (tmp_path / "user").mkdir()
    _, cut = _spilled(tmp_path / "default", per_slot_gib = per_slot_gib)
    slots = int(placement._launched(cut, "--parallel"))
    assert slots < 4
    backend, user = _spilled_at(tmp_path / "user", slots, per_slot_gib = per_slot_gib)
    assert _plan(user) == _plan(cut), (user["cmd"], cut["cmd"])


@pytest.mark.parametrize("reasoning", [True, False])
def test_the_raise_never_caps_a_reasoning_context_under_the_floor(
    tmp_path, _moe_cache_host, _raise_caps_the_context, reasoning
):
    _, result = _spilled(tmp_path, reasoning = reasoning, from_default = False)
    slots, ctx, ubatch = _plan(result)
    assert slots == "4"
    if reasoning:
        assert int(ctx) // 4 >= lc._REASONING_SLOT_CTX_FLOOR or ubatch == [], result["cmd"]
    else:
        assert ubatch == ["2048"] and int(ctx) // 4 < lc._REASONING_SLOT_CTX_FLOOR


def _spilled_at(tmp_path, slots, **kwargs):
    orig = placement._launch

    def launch(backend, gguf, **load_kwargs):
        load_kwargs.update(n_parallel = slots, n_parallel_from_default = False)
        return orig(backend, gguf, **load_kwargs)

    placement._launch = launch
    try:
        return _spilled(tmp_path, **kwargs)
    finally:
        placement._launch = orig


_KV_PER_TOKEN = 60 * 1024


def _drafter_file_backend(
    tmp_path,
    *,
    card_mib = 24_576,
    native = 262144,
    drafter_gib = 0.3,
    drafter_per_token = 2 * 1024,
    kind = "dspark",
):
    backend, gguf = placement._backend(tmp_path, vulkan = False, memory = [(0, card_mib, card_mib)])
    name = "dspark-model-Q8_0.gguf" if kind == "dspark" else "mtp-gemma-4-26B-A4B-it.gguf"
    sidecar = tmp_path / name
    sidecar.write_bytes(b"draft")
    backend._get_gguf_size_bytes = lambda path: (
        int(drafter_gib * GIB) if str(path) == str(sidecar) else 10 * GIB
    )

    def read_metadata(_path):
        backend._nextn_predict_layers = 0
        backend._context_length = native

    backend._read_gguf_metadata = read_metadata
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * _KV_PER_TOKEN
    backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
    backend._estimate_compute_buffer_bytes = lambda **k: 1
    backend._mtp_draft_kv_bytes = lambda *a, **k: 0
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *a, **k: int(
        drafter_gib * GIB + int(n_ctx) * drafter_per_token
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
        room = budget_mib * 1024**2 - base
        per = _KV_PER_TOKEN + (drafter_per_token if mtp_engaged else 0)
        room -= int(drafter_gib * GIB) if mtp_engaged else 0
        return max(0, min(int(requested), int(room // per) // 256 * 256))

    backend._fit_context_to_vram = fit
    backend._select_gpus = lambda *a, **k: ([0], False)
    backend._select_gpus_split_aware = lambda *a, **k: ([0], False)
    caps = {
        "supports_dspark": True,
        "mtp_token": "draft-mtp",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    backend.probe_server_capabilities = lambda _binary = None: caps
    drafter = (
        {"dspark_draft_path": str(sidecar)}
        if kind == "dspark"
        else {"mtp_draft_path": str(sidecar), "model_identifier": "unsloth/gemma-4-26B-A4B-it-GGUF"}
    )
    return backend, gguf, drafter


def _drafter_kept(backend, result, kind):
    spec = spilled._last_value(result["cmd"], "--spec-type")
    return spec == ("draft-dspark" if kind == "dspark" else "draft-mtp")


@pytest.mark.parametrize("kind", ["dspark", "mtp_sidecar"])
def test_a_drafter_file_pays_a_bounded_context(tmp_path, kind):
    (tmp_path / "alone").mkdir()
    (tmp_path / "drafter").mkdir()
    alone, gguf, _ = _drafter_file_backend(tmp_path / "alone", kind = kind)
    plain = placement._launch_auto_8k(alone, gguf, n_ctx = 0, n_parallel = 1)
    ctx_alone = int(placement._launched(plain, "-c"))
    backend, gguf, drafter = _drafter_file_backend(tmp_path / "drafter", kind = kind)
    result = placement._launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 1, **drafter)
    ctx = int(placement._launched(result, "-c"))
    assert _drafter_kept(backend, result, kind), result["cmd"]
    assert backend.spec_fallback_reason != "drafter_no_vram"
    assert ctx_alone < 262144
    assert ctx_alone * (1 - lc._EMBEDDED_MTP_CTX_LOSS_MAX) <= ctx < ctx_alone


def test_the_drafter_file_context_floor():
    pays = lc._drafter_file_pays_ctx
    floor = lc._FAST_MTP_MIN_CTX
    assert pays(171008, 108288)
    assert pays(floor + 4096, floor)
    assert pays(floor + 4096, floor - 256)
    assert not pays(floor + 4096, int(floor * 0.8))
    trim_floor = lc._DRAFTER_TRIM_CTX_FLOOR
    assert pays(trim_floor + 4096, trim_floor)
    assert not pays(trim_floor + 4096, trim_floor - 256)
    assert pays(8192, 8192) and not pays(8192, 7168)
    assert not pays(8192, 0)


@pytest.mark.parametrize("kind", ["dspark", "mtp_sidecar"])
def test_a_drafter_file_pays_any_share_down_to_the_floor(tmp_path, kind):
    (tmp_path / "alone").mkdir()
    (tmp_path / "drafter").mkdir()
    alone, gguf, _ = _drafter_file_backend(tmp_path / "alone", drafter_gib = 3.0, kind = kind)
    ctx_alone = int(
        placement._launched(placement._launch_auto_8k(alone, gguf, n_ctx = 0, n_parallel = 1), "-c")
    )
    backend, gguf, drafter = _drafter_file_backend(tmp_path / "drafter", drafter_gib = 3.0, kind = kind)
    result = placement._launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 1, **drafter)
    ctx = int(placement._launched(result, "-c"))
    assert _drafter_kept(backend, result, kind), result["cmd"]
    assert lc._FAST_MTP_MIN_CTX <= ctx < ctx_alone * (1 - lc._EMBEDDED_MTP_CTX_LOSS_MAX)


@pytest.mark.parametrize("kind", ["dspark", "mtp_sidecar"])
def test_a_drafter_file_is_still_dropped_under_64k(tmp_path, kind):
    backend, gguf, drafter = _drafter_file_backend(
        tmp_path, native = 73728, card_mib = 14_000, kind = kind
    )
    result = placement._launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 1, **drafter)
    assert not _drafter_kept(backend, result, kind), result["cmd"]
    assert backend.spec_fallback_reason == "drafter_no_vram"


@pytest.mark.parametrize("kind", ["dspark", "mtp_sidecar"])
def test_a_bigger_card_never_loses_a_drafter_a_smaller_one_keeps(tmp_path, kind):
    kept = {}
    for gib in (16, 24, 32):
        (tmp_path / str(gib)).mkdir()
        backend, gguf, drafter = _drafter_file_backend(
            tmp_path / str(gib), card_mib = gib * 1024, kind = kind
        )
        result = placement._launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 1, **drafter)
        kept[gib] = _drafter_kept(backend, result, kind)
    assert kept[16], kept
    assert kept == {16: True, 24: True, 32: True}


@pytest.mark.parametrize("gate", ["head_dims", "flash_off"])
def test_the_drafter_slot_reach_prices_no_type_the_kv_step_cannot_pick(tmp_path, gate):
    gb = GIB
    backend, gguf = placement._per_slot_mtp_backend(tmp_path, gb_per_slot = 2.0)
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *a, _np = None, n_parallel = None, **k: int(
        2.0 * gb * int(_np or n_parallel or 1) * n_ctx / 8192
    )
    if gate == "head_dims":
        backend._kv_step_head_dims_ok = lambda: False
    types = []

    def fit(
        requested,
        budget_mib,
        base,
        cache_type_kv = None,
        *a,
        mtp_engaged = False,
        mtp_overhead_fn = None,
        **k,
    ):
        types.append(cache_type_kv)
        ctx = requested
        while (
            mtp_engaged
            and mtp_overhead_fn is not None
            and ctx > 256
            and base + gb + mtp_overhead_fn(ctx) > budget_mib * 1024**2
        ):
            ctx = ctx * 7 // 8 // 256 * 256
        return ctx

    backend._fit_context_to_vram = fit
    kw = {"extra_args": ["--flash-attn", "off"]} if gate == "flash_off" else {}
    placement._launch_default_slots(backend, gguf, **kw)
    assert types, "fit never priced"
    assert not {"q8_0", "q4_0"} & set(types), types


def test_the_drafter_slot_reach_prices_compute_scratch_at_its_kv_type(tmp_path):
    gb = GIB
    backend, gguf = placement._per_slot_mtp_backend(tmp_path, gb_per_slot = 2.0)
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *a, _np = None, n_parallel = None, **k: int(
        2.0 * gb * int(_np or n_parallel or 1) * n_ctx / 8192
    )
    backend._kv_step_head_dims_ok = lambda: True
    cc_types = []
    real_cc = backend._compute_buffer_ctx_bytes

    def cc(ctx, ub, kv, *a, **k):
        cc_types.append(kv)
        return real_cc(ctx, ub, kv, *a, **k)

    backend._compute_buffer_ctx_bytes = cc
    pairs = []

    def fit(
        requested,
        budget_mib,
        base,
        cache_type_kv = None,
        *a,
        mtp_engaged = False,
        mtp_overhead_fn = None,
        compute_ctx_bytes_fn = None,
        **k,
    ):
        if compute_ctx_bytes_fn is not None:
            cc_types.clear()
            compute_ctx_bytes_fn(requested)
            pairs.append((cache_type_kv, tuple(cc_types)))
        ctx = requested
        while (
            mtp_engaged
            and mtp_overhead_fn is not None
            and ctx > 256
            and base + gb + mtp_overhead_fn(ctx) > budget_mib * 1024**2
        ):
            ctx = ctx * 7 // 8 // 256 * 256
        return ctx

    backend._fit_context_to_vram = fit
    placement._launch_default_slots(backend, gguf)
    stepped = [p for p in pairs if p[0] in ("q8_0", "q4_0")]
    assert stepped, sorted({str(p) for p in pairs})
    assert all(set(cc) == {kv} for kv, cc in stepped), stepped


@pytest.mark.parametrize(
    "cands, near, kept",
    [
        # 24 GB Qwen3.8-27B: 2 slots at 139264 vs one slot's 143104 (-2.7%).
        ([(1, 143104, 159232, 159232)], [(2, 139264, 159232, 159232)], [2, 1]),
        # Within 5% of one slot: 3 slots too.
        (
            [(1, 262144, 262144, 262144)],
            [(3, 256000, 262144, 262144), (2, 261120, 262144, 262144)],
            [3, 2, 1],
        ),
        # 2 slots cost 11%: never offered.
        ([(1, 217088, 217088, 331264)], [(2, 193792, 217088, 331264)], [1]),
        # No one-slot row: nothing to measure against.
        ([], [(2, 251648, 262144, 262144)], []),
        # A strict row is never duplicated.
        ([(2, 262144, 262144, 262144), (1, 262144, 262144, 262144)], [(2, 1, 1, 1)], [2, 1]),
    ],
)
def test_near_slot_rows_join_within_the_share_of_one_slot(cands, near, kept):
    assert [row[0] for row in lc._mtp_slot_near_admit(cands, near)] == kept


def test_the_near_slot_rule_has_a_switch_and_a_share():
    assert lc._MTP_SLOT_NEAR_ENV == "UNSLOTH_MTP_SLOT_NEAR"
    assert lc._MTP_SLOT_NEAR_CTX_SHARE == 0.05
    assert lc._MTP_SLOT_NEAR_CTX_SHARE < lc._MTP_SLOT_CTX_TRIM


def test_the_slot_pick_share_defaults_to_the_strict_pick():
    cands = [(2, 7936), (1, 8192)]
    assert lc._mtp_slot_pick(cands, 8192) == 1
    assert lc._mtp_slot_pick(cands, 8192, 0.0) == 1
    assert lc._mtp_slot_pick(cands, 8192, lc._MTP_SLOT_NEAR_CTX_SHARE) == 2
    assert lc._mtp_slot_pick([(2, 7680), (1, 8192)], 8192, lc._MTP_SLOT_NEAR_CTX_SHARE) == 1


def _ctx_trimming_slot_backend(
    tmp_path,
    gb_per_slot,
    *,
    qwen38 = True,
):
    gb = GIB
    backend, gguf = placement._per_slot_mtp_backend(tmp_path, gb_per_slot = gb_per_slot)
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *a, _np = None, n_parallel = None, **k: int(
        gb_per_slot * gb * int(_np or n_parallel or 1) * n_ctx / 8192
    )
    backend._is_qwen38_gqa6_model = lambda _path = None: qwen38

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
            and base + gb + mtp_overhead_fn(ctx) > budget_mib * 1024**2
        ):
            ctx -= 256
        return ctx

    backend._fit_context_to_vram = fit
    return backend, gguf


def _slots_ctx(result):
    return placement._launched(result, "--parallel"), placement._launched(result, "-c")


@pytest.mark.parametrize(
    "switch, gb_per_slot, want",
    [
        # Two slots hold the drafter at 7936 of 8192 (-3.1%): Qwen3.8 keeps them by default.
        (None, 2.9, ("2", "7936")),
        ("on", 2.9, ("2", "7936")),
        # Kill switch: the old pick, one slot at the full context.
        ("0", 2.9, ("1", "8192")),
        ("off", 2.9, ("1", "8192")),
        # Two slots at 7680 (-6.25%) are past the share: one slot either way.
        (None, 3.0, ("1", "8192")),
        # Two slots at the full context: the strict rule already takes them.
        (None, 2.0, ("2", "8192")),
        ("0", 2.0, ("2", "8192")),
    ],
)
def test_qwen38_keeps_a_near_slot_for_a_small_context_cost(
    tmp_path, monkeypatch, switch, gb_per_slot, want
):
    if switch is None:
        monkeypatch.delenv("UNSLOTH_MTP_SLOT_NEAR", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_MTP_SLOT_NEAR", switch)
    backend, gguf = _ctx_trimming_slot_backend(tmp_path, gb_per_slot)
    result = placement._launch_default_slots(backend, gguf)
    assert placement._launched(result, "--spec-type") == "draft-mtp"
    assert _slots_ctx(result) == want


@pytest.mark.parametrize("switch", [None, "on", "0"])
def test_the_near_slot_rule_leaves_other_models_alone(tmp_path, monkeypatch, switch):
    # Gemma-4 (and every non-Qwen3.8 model) keeps the strict pick even with the switch on.
    if switch is None:
        monkeypatch.delenv("UNSLOTH_MTP_SLOT_NEAR", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_MTP_SLOT_NEAR", switch)
    backend, gguf = _ctx_trimming_slot_backend(tmp_path, 2.9, qwen38 = False)
    result = placement._launch_default_slots(backend, gguf)
    assert placement._launched(result, "--spec-type") == "draft-mtp"
    assert _slots_ctx(result) == ("1", "8192")


def test_the_near_slot_rule_leaves_a_user_context_alone(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_MTP_SLOT_NEAR", raising = False)
    backend, gguf = _ctx_trimming_slot_backend(tmp_path, 2.9)
    on = placement._launch_auto_8k(
        backend, gguf, n_ctx = 8192, n_parallel = 4, n_parallel_from_default = True
    )
    monkeypatch.setenv("UNSLOTH_MTP_SLOT_NEAR", "0")
    backend, gguf = _ctx_trimming_slot_backend(tmp_path, 2.9)
    off = placement._launch_auto_8k(
        backend, gguf, n_ctx = 8192, n_parallel = 4, n_parallel_from_default = True
    )
    assert _slots_ctx(on) == _slots_ctx(off)


_NEAR_PINS = ("GGML_CUDA_FA_Q8_VERIFY6", "LLAMA_KV_ROWS_DISABLE")


@pytest.mark.parametrize(
    "switch, kv, slots, pins",
    [
        # q8_0 KV at 2 slots: the dense unified mask so the VERIFY6 kernel still runs.
        (None, "q8_0", "2", {"GGML_CUDA_FA_Q8_VERIFY6": "1", "LLAMA_KV_ROWS_DISABLE": "1"}),
        # f16 KV: 2 slots, no pins.
        (None, None, "2", {}),
        # Kill switch: one slot, the existing one-slot VERIFY6 pin only.
        ("0", "q8_0", "1", {"GGML_CUDA_FA_Q8_VERIFY6": "1"}),
        ("0", None, "1", {}),
    ],
)
def test_qwen38_near_slot_launch_env(tmp_path, monkeypatch, switch, kv, slots, pins):
    for name in _NEAR_PINS:
        monkeypatch.delenv(name, raising = False)
    if switch is None:
        monkeypatch.delenv("UNSLOTH_MTP_SLOT_NEAR", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_MTP_SLOT_NEAR", switch)
    backend, gguf = _ctx_trimming_slot_backend(tmp_path, 2.9)
    result = placement._launch_default_slots(backend, gguf, cache_type_kv = kv)
    assert placement._launched(result, "--parallel") == slots
    assert placement._launched(result, "--cache-type-k") == kv
    assert {k: v for k, v in result["env"].items() if k in _NEAR_PINS} == pins


def test_other_models_get_no_near_slot_launch_env(tmp_path, monkeypatch):
    for name in _NEAR_PINS:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_MTP_SLOT_NEAR", "on")
    backend, gguf = _ctx_trimming_slot_backend(tmp_path, 2.9, qwen38 = False)
    result = placement._launch_default_slots(backend, gguf, cache_type_kv = "q8_0")
    assert placement._launched(result, "--parallel") == "1"
    assert not any(k in result["env"] for k in _NEAR_PINS)


@pytest.mark.parametrize("gpu", ["rocm", "vulkan", "metal"])
def test_the_near_slot_rule_is_cuda_only(tmp_path, monkeypatch, gpu):
    monkeypatch.delenv("UNSLOTH_MTP_SLOT_NEAR", raising = False)
    backend, gguf = _ctx_trimming_slot_backend(tmp_path, 2.9)
    backend._mtp_draft_gpu_backend = lambda _binary = None: gpu
    result = placement._launch_default_slots(backend, gguf)
    assert _slots_ctx(result) == ("1", "8192")
