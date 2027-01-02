# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS = str(Path(__file__).resolve().parent)
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

import test_metal_explicit_context_guard as guard  # noqa: E402
from core.inference import llama_cpp as L  # noqa: E402


# 4-chat Auto MiB, text / projector: base, experts, host, draft, snapshot; prices at 256/8192/32768/65536.
_PROFILES = {
    "gemma-4-26B-A4B": (
        (10424, 8326, 0, 476, 200, (10956, 11969, 12473, 13145)),
        (12182, 8326, 0, 476, 200, (12714, 13886, 14445, 15225)),
    ),
    "gemma-4-E2B": (
        (1589, 0, 1804, 129, 6, (1723, 1804, 1972, 2196)),
        (2905, 0, 1804, 129, 6, (3039, 3120, 3288, 3512)),
    ),
    "Inkling-2-Mini": (
        (13107, 11634, 304, 1305, 160, (14517, 15644, 16916, 18612)),
        (13960, 11634, 304, 1305, 160, (15370, 16497, 17769, 19465)),
    ),
    "Muse-Glimmer-1.5-30B": (
        (14422, 0, 721, 0, 78, (14652, 15063, 15418, 15866)),
        (19566, 0, 721, 0, 78, (19796, 20207, 20562, 21010)),
    ),
    "NemoChonk-Nano-95B-A7B": (
        (26076, 22224, 0, 4184, 54, (30462, 30564, 30882, 31306)),
        (30583, 22224, 0, 4184, 54, (34968, 35071, 35389, 35813)),
    ),
    "Qwen3.8-Flash-Next": (
        (36252, 31850, 27466, 4041, 112, (40731, 41018, 42000, 43336)),
        (37459, 31850, 27466, 4041, 112, (41938, 42225, 43207, 44543)),
    ),
    "DeepSeek-V4.1-Flash-1214": (
        (117200, 109890, 105472, 8257, 8, (127502, 127824, 128674, 129806)),
        (118496, 109890, 105472, 8257, 8, (128799, 129121, 129970, 131102)),
    ),
    "Qwen4-35B-A3B": (
        (24283, 20928, 10987, 80, 63, (24602, 24851, 25658, 26834)),
        (25483, 20928, 10987, 80, 63, (25803, 26052, 26859, 28035)),
    ),
}
# Free MiB (min, max per profile) where an 8,192+ start follows a longer one; no split-trial steps.
_OPEN_AT_8192 = {
    ("gemma-4-26B-A4B", False): (14208, 14464),
    ("gemma-4-26B-A4B", True): (16384, 21504),
    ("Inkling-2-Mini", False): (16896, 19456),
    ("Inkling-2-Mini", True): (17920, 20480),
    ("Muse-Glimmer-1.5-30B", False): (17792, 17920),
    ("Muse-Glimmer-1.5-30B", True): (23808, 23936),
    ("NemoChonk-Nano-95B-A7B", False): (35968, 36096),
    ("NemoChonk-Nano-95B-A7B", True): (41344, 41472),
}
_WORKING_SET = {16: 10922, 18: 12288, 24: 16384, 32: 21845, 36: 27648, 48: 36864, 64: 49152}
_CTX = (256, 8192, 32768, 65536)


def _curve(costs):
    def price(c):
        for i in (1, 2, 3):
            if c <= _CTX[i] or i == 3:
                t = (c - _CTX[i - 1]) / (_CTX[i] - _CTX[i - 1])
                return costs[i - 1] + (costs[i] - costs[i - 1]) * t
        raise AssertionError(c)

    return price


def _start(base, experts, draft, costs, budget, ceiling):
    price = _curve(costs)
    if experts and base > budget:
        split = L._spilled_moe_auto_ctx(
            8192,
            ceiling,
            budget,
            base - experts,
            lambda c: price(c) - base,
            lambda c: price(c) - base - draft,
        )
        if split > 8192:
            return split, True
    if price(256) > budget:
        return 8192, False
    lo, hi = 1, ceiling // 256
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if price(mid * 256) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo * 256, False


@pytest.mark.parametrize("edge", [8192, 32768])
@pytest.mark.parametrize("name", _PROFILES)
@pytest.mark.parametrize("pictures", [False, True])
def test_more_available_memory_keeps_context(monkeypatch, name, pictures, edge):
    monkeypatch.setattr(L, "_METAL_CONTEXT_EDGE", edge)
    base, experts, host_weights, draft, ckpt, costs = _PROFILES[name][pictures]
    plain = base - (224 if draft else 0)
    ceiling = L._apple_auto_ctx_cap(name == "Qwen4-35B-A3B")
    ink = name == "Inkling-2-Mini"
    if ink:
        alone = ((13278, 14330, 15482, 17018), (14131, 15183, 16335, 17871))[pictures]
    else:
        alone = tuple(max(plain, v - base - draft + plain) for v in costs)
    price = _curve(alone)

    def layout(n, q8):
        scale = 34 / 64 if q8 else 1
        return lambda c: plain + (price(c) - plain) * scale, 2, ckpt

    open_steps = set()
    for gib, rec in _WORKING_SET.items():
        highest = {}
        for av in range(2048, gib * 1024 - 3072 + 1, 128):
            budget = int(min(av, rec) * L._APPLE_UNIFIED_MEMORY_FRACTION)
            if ink and (14968 if pictures else 14115) <= budget < costs[1]:
                before, split = _start(plain, experts, 0, alone, budget, ceiling)
            else:
                before, split = _start(base, experts, draft, costs, budget, ceiling)
            plan = L._metal_short_context(
                before,
                ceiling,
                4,
                budget = min(budget, int(0.95 * (rec - 768))),
                host = av - host_weights - max(1024, gib * 32),
                pressure = 1,
                fewer = True,
                q8 = True,
                layout = layout,
            )
            after = plan.ctx if plan else before
            assert after >= max(8192, before), (gib, av, before, plan)
            if before >= edge:
                assert plan is None
            old = highest.get(split, 0)
            if 4 * after < 3 * old:
                assert before >= edge, (gib, av, split, old, before, plan)
                open_steps.add((gib, av))
            highest[split] = max(old, after)
    places = [av for _gib, av in open_steps]
    named = _OPEN_AT_8192.get((name, pictures)) if edge == 8192 else None
    assert ((min(places), max(places)) if places else None) == named, sorted(open_steps)


def choose(**overrides):
    opts = dict(
        current = 1792,
        ceiling = 65536,
        slots = 4,
        budget = 11500,
        host = 12000,
        pressure = 1,
        fewer = True,
        q8 = True,
        layout = lambda n, q: (lambda c: 10000 + 100 * n + c / (32 if q else 16), 2, 100),
    )
    return L._metal_short_context(**{**opts, **overrides})


def test_selection_order_and_reserves():
    assert choose(budget = 13000, host = 25000) == (32768, 4, False, 2, 8192, False)
    assert choose(budget = 12300, host = 25000).slots == 2
    assert choose(budget = 12200, host = 25000).slots == 1
    two = choose(budget = 12300, host = 20600)
    assert (two.ctx, two.slots, two.q8, two.cache) == (32768, 2, False, 7952)
    assert choose(budget = 12200, host = 20600).slots == 1
    one = choose(budget = 12200, host = 13000)
    assert (one.ctx, one.slots, one.q8) == (32768, 1, False)
    plan = choose()
    assert (plan.ctx, plan.slots, plan.q8) == (32768, 4, True)
    assert plan.cache >= 256 and plan.checkpoints < 2
    assert 11424 + plan.cache + plan.checkpoints * 400 <= 12000
    for host, cache, copies in ((12464, 640, 1), (12463, 639, 1), (12900, 676, 2), (12000, 576, 0)):
        plan = choose(host = host)
        assert (plan.cache, plan.checkpoints) == (cache, copies), host
    small = lambda n, q: (lambda c: 10000 + 100 * n + c / (32 if q else 16), 24, 25)
    for left, cache, copies in (
        (2024, 724, 13),
        (1140, 640, 5),
        (1100, 600, 5),
        (756, 256, 5),
        (656, 256, 4),
    ):
        plan = choose(host = 11424 + left, layout = small)
        assert (plan.cache, plan.checkpoints) == (cache, copies), left
    assert choose(q8 = False, fewer = False).slots == 4
    assert choose(ceiling = 4096).ctx == 4096
    assert choose(current = 65536) is None
    assert choose(budget = 10).ctx == 8192


def _gemma_12b(n, q):
    need = {1: (8927, 8349), 2: (9320, 8593), 4: (10108, 9080)}[n][q]
    return (lambda c: need - (32768 - c) * (0.02 if q else 0.04)), 2, 170 if q else 320


@pytest.mark.parametrize(
    "host, before, now",
    [
        (11900, (2, False, 2), (2, False, 3)),
        (11300, (2, False, 2), (2, False, 2)),
        (10700, (2, False, 1), (2, False, 1)),
        (20000, (2, False, 2), (2, False, 3)),
    ],
)
def test_a_third_rewind_point_where_there_is_room(host, before, now):
    def start(points):
        plan = choose(current = 3328, budget = 9400, host = host, layout = _gemma_12b, points = points)
        assert plan.ctx == 32768 and plan.cache >= 256
        return plan.slots, plan.q8, plan.checkpoints

    assert start(3) == now
    assert start(0) == before


def test_q8_needs_a_metal_kernel():
    assert L._metal_q8_shape(512, 512)
    assert L._metal_q8_shape(192, 128)
    assert not L._metal_q8_shape(None, None)
    assert not L._metal_q8_shape(160, 160)
    assert not L._metal_q8_shape(256, 128)


@pytest.mark.parametrize("pressure", [None, 0, 2, 4])
def test_unknown_or_high_pressure_only_gets_the_floor(pressure):
    assert choose(pressure = pressure) == (8192, 4, False, -1, -1, False)


@pytest.mark.parametrize("ctx", [8192, 8448, 16384, 32512])
def test_a_start_from_8192_tokens_up_stays_as_it_is(ctx):
    assert L._METAL_CONTEXT_EDGE == 8192
    assert choose(current = ctx) is None


def test_split_is_last_and_must_fit_physical_memory():
    assert not choose(split = lambda: pytest.fail("no split needed")).split
    assert choose(budget = 10000, host = 25000, split = lambda: 65536).split
    assert not choose(budget = 10000, split = lambda: 65536).split


def _launch_beside_little_memory(
    tmp_path,
    monkeypatch,
    typed,
    pressure = 1,
    launches = None,
    starts = None,
    extra_args = None,
    **by_hand,
):
    from utils.hardware import hardware

    monkeypatch.setattr(L, "_apple_sysctl", lambda *a, **k: pressure)
    monkeypatch.setattr(hardware, "_metal_recommended_working_set_bytes", lambda: 16384 << 20)
    cls = L.LlamaCppBackend
    original = cls.probe_server_capabilities.__func__
    monkeypatch.setattr(
        cls,
        "probe_server_capabilities",
        classmethod(
            lambda cls, binary = None: {
                **original(cls, binary),
                "supports_cache_ram": True,
                "supports_fit_target": True,
                "ctx_checkpoints_flag": "--ctx-checkpoints",
            }
        ),
    )
    backend = cls()
    backend._estimate_compute_buffer_bytes = lambda **kwargs: 1 << 20
    backend._host_ram_budget_mib = lambda: 13312
    if starts is not None:
        load = cls.load_model

        def load_model(self, *args, **kwargs):
            self._wait_for_health = lambda timeout, **_kw: starts(launches[-1])
            return load(self, *args, **kwargs)

        monkeypatch.setattr(cls, "load_model", load_model)
    return guard._launch(
        tmp_path,
        monkeypatch,
        n_ctx = typed,
        real_fit = True,
        backend = backend,
        budget_bytes = 11315 << 20,
        wired_bytes = 14835 << 20,
        weights_bytes = 11312 << 20,
        kv_per_token = 1024,
        launches = launches,
        extra_args = extra_args,
        **{"n_parallel_from_default": True, **by_hand},
    )


@pytest.mark.parametrize(
    "typed, enabled, expected",
    [(0, True, 8192), (0, False, 2048), (512, True, 512), (1792, True, 1792)],
)
def test_real_launch_respects_typed_context(tmp_path, monkeypatch, typed, enabled, expected):
    monkeypatch.setattr(L, "_METAL_CONTEXT", enabled)
    launch = _launch_beside_little_memory(tmp_path, monkeypatch, typed)
    assert guard._ctx_values(launch["cmd"])[-1] == str(expected)


@pytest.mark.parametrize(
    "typed, longer",
    [(["--metrics"], True), (["--cache-ram", "8192"], False), (["--cache-ram=8192"], False)],
)
def test_a_typed_size_for_saved_chats_keeps_todays_plan(tmp_path, monkeypatch, typed, longer):
    plan = L._MetalContext(8192, 1, False, 2, 256)
    monkeypatch.setattr(L, "_metal_short_context", lambda *a, **k: plan)
    cmd = _launch_beside_little_memory(tmp_path, monkeypatch, 0, extra_args = typed)["cmd"]
    size = L._last_flag_value(cmd, L._CACHE_RAM_FLAGS)
    assert (guard._ctx_values(cmd)[-1], size) == (("8192", "256") if longer else ("2048", "8192"))


@pytest.mark.parametrize(
    "by_hand, points",
    [
        ({}, 3),
        ({"n_parallel": 2, "n_parallel_from_default": False}, 0),
        ({"n_ubatch": 512}, 0),
        ({"speculative_type": "off"}, 0),
    ],
)
def test_only_automatic_starts_ask_for_three_points(tmp_path, monkeypatch, by_hand, points):
    asked = []
    monkeypatch.setattr(L, "_metal_short_context", lambda *a, **k: asked.append(k["points"]))
    _launch_beside_little_memory(tmp_path, monkeypatch, 0, **by_hand)
    assert asked == [points]


# Muse Glimmer UD-Q4_K_XL with pictures, 24 GB free, four chats set by hand: rewind points per chat (16 / 8 bit) and RAM.
@pytest.mark.parametrize(
    "points, host", [((7, 14), 23040), ((15, 29), 21504)], ids = ["48 GB", "96 GB"]
)
@pytest.mark.parametrize(
    "arch, by_default, want",
    [
        ("muse-glimmer", False, ("8192", None)),
        ("muse-glimmer", True, ("26880", "q8_0")),
        ("gemma4", False, ("26880", "q8_0")),
    ],
)
def test_muse_stays_at_16_bit_when_the_chats_are_set_by_hand(
    tmp_path, monkeypatch, points, host, arch, by_default, want
):
    full, half = _curve((20517, 20928, 21284, 21800)), _curve((20511, 20733, 20937, 21200))
    chosen = L._metal_short_context

    def layout(n, quant):
        return (half if quant else full), points[quant], 41.4 if quant else 78

    def choose_by_these(*_a, q8, **_k):
        return chosen(
            7424, 65536, 4, budget = 20889, host = host, pressure = 1, fewer = False, q8 = q8, layout = layout
        )

    monkeypatch.setattr(L, "_metal_short_context", choose_by_these)
    monkeypatch.setattr(L, "_metal_q8_shape", lambda *a: True)
    monkeypatch.setattr(L.LlamaCppBackend, "_kv_step_head_dims_ok", lambda self: True)
    # A property: the load clears what it read from the last model.
    model = property(lambda self: arch, lambda self, value: None)
    monkeypatch.setattr(L.LlamaCppBackend, "_architecture", model, raising = False)
    cmd = _launch_beside_little_memory(
        tmp_path, monkeypatch, 0, n_parallel = 4, n_parallel_from_default = by_default
    )["cmd"]
    assert (guard._ctx_values(cmd)[-1], L._last_flag_value(cmd, {"--cache-type-k"})) == want


@pytest.mark.parametrize("planned, by_ram, want", [(3, 2, 3), (1, 2, 1), (5, 2, 3), (3, 8, 3)])
def test_the_launch_gets_the_planned_rewind_points(tmp_path, monkeypatch, planned, by_ram, want):
    plan = L._MetalContext(8192, 1, False, planned, 463)
    monkeypatch.setattr(L, "_metal_short_context", lambda *a, **k: plan)
    monkeypatch.setattr(L.LlamaCppBackend, "_bounded_ctx_checkpoints", lambda *a, **k: by_ram)
    cmd = _launch_beside_little_memory(tmp_path, monkeypatch, 0)["cmd"]
    assert L._last_flag_value(cmd, {"--ctx-checkpoints"}) == str(want)


@pytest.mark.parametrize("pressure", [1, 4])
def test_a_failed_start_at_the_floor_falls_back_to_todays(tmp_path, monkeypatch, pressure):
    launches = []
    _launch_beside_little_memory(
        tmp_path,
        monkeypatch,
        0,
        pressure,
        launches,
        starts = lambda cmd: guard._ctx_values(cmd)[-1] == "2048",
    )
    assert [guard._ctx_values(cmd)[-1] for cmd in launches] == ["8192", "2048"]


@pytest.mark.parametrize("ctx", [32768, 33024, 49152, 65536, 131072, 262144])
def test_a_long_start_is_never_replanned_even_in_the_split_trial(ctx):
    def unexpected(*args):
        pytest.fail("Keep the original context, chats, drafter and both cache types")

    assert choose(current = ctx, ceiling = 262144, layout = unexpected, split = unexpected) is None


@pytest.mark.parametrize(
    "first, longer, cancelled, plans",
    [
        (RuntimeError("out of memory"), True, False, ["longer", "today"]),
        (False, True, False, ["longer", "today"]),
        (True, True, False, ["longer"]),
        (RuntimeError("out of memory"), False, False, ["today"]),
        (RuntimeError("out of memory"), True, True, ["longer"]),
        (L._AsAutoFacts(None), True, False, ["longer"]),
    ],
)
def test_a_failed_longer_start_falls_back_to_todays(first, longer, cancelled, plans):
    backend = SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())
    seen = []

    @L._plan_again_without_metal_context
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        state = L._METAL_CONTEXT_PLAN
        state.used = longer and not state.off
        seen.append("longer" if state.used else "today")
        if state.off:
            return True
        if cancelled:
            self._cancel_event.set()
        if isinstance(first, Exception):
            raise first
        return first

    if len(plans) == 1 and isinstance(first, Exception):
        with pytest.raises(type(first)):
            load(backend, None)
    else:
        assert load(backend, None) is True
    assert seen == plans
    assert not L._METAL_CONTEXT_PLAN.used and not L._METAL_CONTEXT_PLAN.off
