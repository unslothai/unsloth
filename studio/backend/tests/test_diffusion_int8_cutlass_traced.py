# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Compiled sm75 fp16 no-bias native W8A8 Linears run CUTLASS through an opaque op only when armed at load from a
shipped verdict (others keep _int_mm and race at idle). CPU: fake CUDA tensors; card, probe, store, kernel stubbed."""

from __future__ import annotations

import contextlib

import pytest

torch = pytest.importorskip("torch")

from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: E402
from torch.func import functional_call  # noqa: E402

from core.inference import diffusion_int8_cutlass as cut  # noqa: E402
from core.inference import diffusion_native_quant as nq  # noqa: E402


@pytest.fixture(autouse = True)
def fresh(monkeypatch):
    monkeypatch.delenv(cut.TRACED_ENV, raising = False)
    monkeypatch.delenv(cut.CUTLASS_ENV, raising = False)
    monkeypatch.setitem(cut._TRACED, "cards", {})
    monkeypatch.setattr(cut, "_TRACED_FALLBACK", [0, 0])
    monkeypatch.setattr(cut, "_NATIVE_PLAN", {})
    monkeypatch.setattr(cut, "_TRACED_PLAN", {})
    monkeypatch.setattr(cut, "_NATIVE_DEFERRED", {})
    monkeypatch.setattr(nq, "_CUT16_CALLS", [0])
    yield


def _layer(
    bias = False,
    rot = 256,
    dtype = torch.float16,
):
    torch.manual_seed(0)
    lin = torch.nn.Linear(512, 128, bias = bias).to(dtype)
    return nq.native_linear_class()(lin, "int8", act_int8 = True, rot_group = rot)


def _trace(
    layer,
    monkeypatch,
    rows = 1104,
    dtype = torch.float16,
):
    monkeypatch.setattr(nq, "_thread_compiling", lambda: True)
    graphs = []

    def backend(gm, _example):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    with FakeTensorMode(allow_non_fake_inputs = True):
        tensors = [*layer.named_parameters(), *layer.named_buffers()]
        bufs = {n: torch.empty(b.shape, dtype = b.dtype, device = "cuda") for n, b in tensors}
        x = torch.empty(rows, 512, dtype = dtype, device = "cuda")
        fn = torch.compile(
            lambda p, x_: functional_call(layer, p, (x_,)), backend = backend, fullgraph = True
        )
        out = fn(bufs, x)
    torch._dynamo.reset()
    targets = [n.target for g in graphs for n in g.graph.nodes if n.op == "call_function"]
    return out, graphs, targets


def test_the_op_registers_once_with_a_fake_shape():
    op = cut.traced_op()
    assert op is not None, cut._TRACED["op_error"]
    assert cut.traced_op() is op
    with FakeTensorMode():
        out = op(
            torch.empty(4176, 3072, dtype = torch.int8, device = "cuda"),
            torch.empty(4176, 1, dtype = torch.float32, device = "cuda"),
            torch.empty(9216, 3072, dtype = torch.int8, device = "cuda"),
            torch.empty(9216, dtype = torch.float32, device = "cuda"),
        )
    assert (
        tuple(out.shape) == (4176, 9216)
        and out.dtype == torch.float16
        and out.device.type == "cuda"
    )


def test_the_op_passes_opcheck_on_cpu():
    op = cut.traced_op()
    g = torch.Generator().manual_seed(0)
    xq = torch.randint(-127, 128, (40, 64), generator = g, dtype = torch.int8)
    xs = torch.rand(40, 1, generator = g) * 0.02 + 1e-4
    wq = torch.randint(-127, 128, (48, 64), generator = g, dtype = torch.int8)
    ws = torch.rand(48, generator = g) * 0.002 + 1e-5
    _cpu_int_mm_or_skip()
    want = cut.reference_native(xq, wq, xs.reshape(-1), ws, torch.float16)
    assert torch.equal(op(xq, xs, wq, ws), want)
    torch.library.opcheck(op, (xq, xs, wq, ws))


def test_a_compiled_forward_keeps_the_cutlass_op(monkeypatch):
    assert cut.traced_op() is not None
    layer = _layer()
    layer._cut16_traced = True
    out, graphs, targets = _trace(layer, monkeypatch)
    assert len(graphs) == 1
    assert cut._TRACED["op"] in targets
    assert torch._int_mm not in targets
    assert tuple(out.shape) == (1104, 128) and out.dtype == torch.float16


def test_an_unarmed_linear_keeps_int_mm(monkeypatch):
    assert cut.traced_op() is not None
    cut._TRACED["cards"][0] = True  # another Linear on the card is armed: this one is not
    _out, graphs, targets = _trace(_layer(), monkeypatch)
    assert len(graphs) == 1
    assert cut._TRACED["op"] not in targets and torch._int_mm in targets


@pytest.mark.parametrize("bias,dtype", [(True, torch.float16), (False, torch.float32)])
def test_bias_or_non_fp16_keeps_int_mm(monkeypatch, bias, dtype):
    assert cut.traced_op() is not None
    layer = _layer(bias = bias, dtype = dtype)
    layer._cut16_traced = True
    _out, _graphs, targets = _trace(layer, monkeypatch, dtype = dtype)
    assert cut._TRACED["op"] not in targets


class _Cuda:
    is_cuda = True
    device = torch.device("cuda", 0)

    def __init__(self, *shape):
        self.shape = shape


def test_run_time_serves_the_plan_tile_and_never_races(monkeypatch):
    launched = []

    def no_race(*a):
        raise AssertionError("the op never races on a render")

    monkeypatch.setattr(cut, "native_prepare_or_defer", no_race)
    monkeypatch.setattr(cut, "native_prepare", no_race)
    monkeypatch.setattr(cut, "_traced_tile", lambda xq, w, xs, ws: 3)
    monkeypatch.setattr(
        cut,
        "native_gemm",
        lambda xq, w, xs, ws, t: launched.append(t) or torch.zeros(xq.shape[0], w.shape[0]),
    )
    out = cut._traced_run(_Cuda(4176, 3072), _Cuda(4176, 1), _Cuda(9216, 3072), _Cuda(9216))
    assert tuple(out.shape) == (4176, 9216) and launched == [3]
    assert nq._CUT16_CALLS[0] == 1 and cut._TRACED_FALLBACK == [0, 0]


def test_run_time_without_a_tile_runs_the_compiled_epilogue(monkeypatch):
    monkeypatch.setattr(cut, "_traced_tile", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ran = []
    monkeypatch.setattr(
        nq, "served_native_mm", lambda index: lambda xq, xs, w, ws: ran.append(index) or "compiled"
    )
    assert cut._traced_run(_Cuda(64, 32), _Cuda(64, 1), _Cuda(48, 32), _Cuda(48)) == "compiled"
    assert ran == [0] and cut._TRACED_FALLBACK == [1, 0] and nq._CUT16_CALLS[0] == 0
    # inside a capture the compiled function may not be warm: the eager maths
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(cut, "native_mm", lambda *a: "eager")
    assert cut._traced_run(_Cuda(64, 32), _Cuda(64, 1), _Cuda(48, 32), _Cuda(48)) == "eager"
    assert cut._TRACED_FALLBACK == [1, 1]
    assert nq.fused_w8a8_state()["cutlass16_traced_fallback"] == [1, 1]


def test_a_failed_launch_drops_the_plan_and_falls_back(monkeypatch):
    monkeypatch.setattr(cut, "_traced_tile", lambda *a: 3)
    cut._TRACED_PLAN[(0, 48, 32)] = {512: 3}
    cut._NATIVE_PLAN[(0, 48, 32)] = {512: 1}

    def boom(*a):
        raise RuntimeError("ui8_gemm tile 3: launch failed")

    monkeypatch.setattr(cut, "native_gemm", boom)
    monkeypatch.setattr(cut, "_traced_fallback", lambda *a: "fallback")
    assert cut._traced_run(_Cuda(64, 32), _Cuda(64, 1), _Cuda(48, 32), _Cuda(48)) == "fallback"
    assert cut._TRACED_PLAN == {} and cut._NATIVE_PLAN == {(0, 48, 32): {512: 1}}


_WON = {m: 2 for m in cut._NATIVE_RACE_M}


@pytest.fixture(autouse = True)
def raced(monkeypatch):
    """The path of a card whose fixed tiles are not usable (test_diffusion_int8_cutlass_native_settled has the other)."""
    monkeypatch.setenv(cut.NATIVE_SETTLED_ENV, "0")


@pytest.fixture
def card(monkeypatch):
    state = {
        "cap": (7, 5),
        "probed": (1, 2),
        "shipped": {},
        "local": {},
        "kind": "compiled",
        "allowed": True,
        "probes": 0,
    }
    scheduled: list = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: state["cap"])
    monkeypatch.setattr(cut, "library", lambda: object())
    monkeypatch.setattr(cut, "native_served_kind", lambda index: state["kind"])
    monkeypatch.setattr(cut, "shipped_native_verdict", lambda index, key: state["shipped"].get(key))
    monkeypatch.setattr(
        cut, "_native_cache_get", lambda index, key, kind = None: state["local"].get(key)
    )

    def probed(index):
        state["probes"] += 1
        return state["probed"]

    def no_race(*a, **k):
        raise AssertionError("install never races")

    monkeypatch.setattr(cut, "probed_tiles", probed)
    monkeypatch.setattr(cut, "native_prepare", no_race)
    monkeypatch.setattr(cut, "race", no_race)
    from core.inference import diffusion_int8_cutlass_defer as defer

    monkeypatch.setattr(defer, "allowed", lambda: state["allowed"])
    monkeypatch.setattr(defer, "current_owner", lambda: 7)
    monkeypatch.setattr(
        defer, "schedule", lambda index, units, logger, **kw: scheduled.append((index, units, kw))
    )
    state["scheduled"] = scheduled
    return state


def _ship(
    state,
    n,
    k,
    entry = None,
):
    state["shipped"][(0, n, k)] = dict(_WON if entry is None else entry)


def test_install_arms_only_linears_with_a_shipped_verdict(card):
    a, b, other = _layer(), _layer(), _layer()
    other.weight_q = torch.zeros(64, 512, dtype = torch.int8)
    _ship(card, 128, 512)
    dit = torch.nn.Sequential(a, b, other, torch.nn.Linear(4, 4))
    assert cut.install_traced(dit, device = torch.device("cuda", 0)) == 2
    assert a._cut16_traced and b._cut16_traced and not other._cut16_traced
    assert cut._TRACED_PLAN[(0, 128, 512)] == _WON and (0, 64, 512) not in cut._TRACED_PLAN
    assert not cut._NATIVE_PLAN
    assert cut.traced_enabled_for(0)
    [(index, units, kw)] = card["scheduled"]
    assert index == 0 and len(units) == 1 and kw["drain"] is False and kw["promote_after"] == 0
    assert cut._NATIVE_DEFERRED == {(0, 64, 512): 7}


def test_a_local_verdict_never_arms(card):
    card["local"][(0, 128, 512)] = dict(_WON)
    layer = _layer()
    assert cut.install_traced(torch.nn.Sequential(layer), device = torch.device("cuda", 0)) == 0
    assert layer._cut16_traced is False and not cut._TRACED_PLAN and not cut._TRACED["cards"]
    assert card["probes"] == 0
    assert [len(u) for _i, u, _k in card["scheduled"]] == [1]
    cut.install_traced(torch.nn.Sequential(_layer()), device = torch.device("cuda", 0))
    assert len(card["scheduled"]) == 1


@pytest.mark.parametrize("why", ["unprobed tile", "eager served"])
def test_a_shipped_verdict_this_card_cannot_serve_keeps_int_mm(card, why):
    _ship(card, 128, 512, {512: 1, 4096: 5} if why == "unprobed tile" else None)
    if why == "eager served":
        card["kind"] = "eager"
    layer = _layer()
    assert cut.install_traced(torch.nn.Sequential(layer), device = torch.device("cuda", 0)) == 0
    assert layer._cut16_traced is False and not cut._TRACED_PLAN
    assert len(card["scheduled"]) == 1


def test_outside_an_image_load_nothing_is_queued(card):
    card["allowed"] = False
    layer = _layer()
    assert cut.install_traced(torch.nn.Sequential(layer), device = torch.device("cuda", 0)) == 0
    assert not card["scheduled"] and not cut._NATIVE_DEFERRED
    _ship(card, 128, 512)
    assert cut.install_traced(torch.nn.Sequential(layer), device = torch.device("cuda", 0)) == 1


def test_shipped_verdicts_map_by_tile_geometry(monkeypatch):
    t4 = cut._SHIPPED_NATIVE["Tesla T4"]
    real = [
        (128, 256, 64, 64, 64, 64, 2, 1),
        (256, 128, 64, 64, 64, 64, 2, 1),
        (128, 128, 64, 64, 64, 64, 2, 1),
        (64, 128, 64, 32, 64, 64, 2, 1),
        (128, 256, 64, 64, 64, 64, 2, 4),
        (128, 128, 64, 64, 64, 64, 2, 4),
        (64, 64, 64, 32, 32, 64, 2, 1),
    ]
    monkeypatch.setattr(cut, "tiles", lambda fam: tuple(real))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: "Tesla T4")
    assert set(t4) == {(12288, 4096), (4096, 12288)}
    assert cut.shipped_native_verdict(0, (0, 12288, 4096)) == {4096: 4}
    assert cut.shipped_native_verdict(0, (0, 4096, 12288)) == {4096: 4}
    assert cut.shipped_native_verdict(0, (0, 4096, 4096)) is None
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: "NVIDIA L4")
    assert cut.shipped_native_verdict(0, (0, 12288, 4096)) is None
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: "Tesla T4")
    monkeypatch.setattr(cut, "tiles", lambda fam: tuple(real[:4]))
    assert cut.shipped_native_verdict(0, (0, 12288, 4096)) is None
    monkeypatch.setattr(cut, "tiles", lambda fam: tuple(reversed(real)))
    assert cut.shipped_native_verdict(0, (0, 12288, 4096)) == {4096: 2}


def test_a_shipped_verdict_needs_its_large_point(monkeypatch):
    monkeypatch.setattr(cut, "tiles", lambda fam: ((1, 2, 3, 4, 5, 6, 7, 8),))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: "Card")
    monkeypatch.setitem(cut._SHIPPED_NATIVE, "Card", {(64, 512): {512: (1, 2, 3, 4, 5, 6, 7, 8)}})
    assert cut.shipped_native_verdict(0, (0, 64, 512)) is None
    monkeypatch.setitem(cut._SHIPPED_NATIVE, "Card", {(64, 512): {4096: (1, 2, 3, 4, 5, 6, 7, 8)}})
    assert cut.shipped_native_verdict(0, (0, 64, 512)) == {4096: 0}


@pytest.mark.parametrize(
    "why", ["sm89", "no library", "switched off", "cutlass off", "bias", "bf16", "cpu"]
)
def test_install_leaves_the_card_unarmed(card, monkeypatch, why):
    layers = [_layer(), _layer()]
    _ship(card, 128, 512)
    device = torch.device("cuda", 0)
    if why == "sm89":
        card["cap"] = (8, 9)
    elif why == "no library":
        monkeypatch.setattr(cut, "library", lambda: None)
    elif why == "switched off":
        monkeypatch.setenv(cut.TRACED_ENV, "0")
    elif why == "cutlass off":
        monkeypatch.setenv(cut.CUTLASS_ENV, "0")
    elif why == "bias":
        layers = [_layer(bias = True)]
    elif why == "bf16":
        layers = [_layer(dtype = torch.bfloat16)]
    elif why == "cpu":
        device = torch.device("cpu")
    assert cut.install_traced(torch.nn.Sequential(*layers), device = device) == 0
    assert not cut._TRACED["cards"] and not card["scheduled"]
    assert not any(getattr(m, "_cut16_traced", False) for m in layers)


def test_the_idle_unit_races_a_stand_in_and_stores_the_verdict(monkeypatch):
    raced = []
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(torch, "Generator", lambda device = None: torch.default_generator)
    real_randint = torch.randint
    monkeypatch.setattr(
        torch,
        "randint",
        lambda lo, hi, size, generator = None, dtype = None, device = None: real_randint(
            lo, hi, size, dtype = dtype
        ),
    )
    from core.inference import diffusion_cuda_graph as cg

    monkeypatch.setattr(cg, "hold_device_off_capture", lambda card: contextlib.nullcontext(True))

    def prepare(w, dt, bias):
        raced.append((tuple(w.shape), w.dtype, dt, bias))
        cut._NATIVE_PLAN[(0, 64, 512)] = {512: None, 4096: 2}

    monkeypatch.setattr(cut, "native_prepare", prepare)
    cut._NATIVE_DEFERRED[(0, 64, 512)] = 7
    # stored for the next load only: no winner reported, so no graph refresh
    assert cut._traced_defer_unit((0, 64, 512)) == 0
    assert raced == [((64, 512), torch.int8, torch.float16, False)] and not cut._NATIVE_DEFERRED
    assert (0, 64, 512) not in cut._NATIVE_PLAN
    assert cut._traced_defer_unit((0, 64, 512)) == 0 and len(raced) == 1
    # an eager plan already in the process survives the idle race
    cut._NATIVE_PLAN[(0, 64, 512)] = {512: 1, 4096: 1}
    cut._NATIVE_DEFERRED[(0, 64, 512)] = 7
    assert cut._traced_defer_unit((0, 64, 512)) == 0 and len(raced) == 2
    assert cut._NATIVE_PLAN[(0, 64, 512)] == {512: 1, 4096: 1}


def test_the_idle_unit_gives_way_to_a_render(monkeypatch):
    """Gives way to a render as the other idle units do (#21548)."""
    from core.inference import diffusion_cuda_graph as cg
    from core.inference import diffusion_int8_cutlass_defer as defer

    class _Stop:
        fired = False

        def __call__(self):
            return self.fired

    stop = _Stop()
    monkeypatch.setattr(defer, "unit_stop", lambda: stop)
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(torch, "Generator", lambda device = None: torch.default_generator)
    real_randint = torch.randint
    monkeypatch.setattr(
        torch,
        "randint",
        lambda lo, hi, size, generator = None, dtype = None, device = None: real_randint(
            lo, hi, size, dtype = dtype
        ),
    )
    monkeypatch.setattr(cg, "hold_device_off_capture", lambda card: contextlib.nullcontext(True))
    seen = []

    def prepare(w, dt, bias):
        seen.append(getattr(cut._RACE_STOP, "fn", None))
        cut._NATIVE_PLAN[(0, 64, 512)] = {}
        stop.fired = True

    monkeypatch.setattr(cut, "native_prepare", prepare)
    cut._NATIVE_DEFERRED[(0, 64, 512)] = 7
    assert cut._traced_defer_unit((0, 64, 512)) is False
    assert seen == [stop]
    assert (0, 64, 512) not in cut._NATIVE_PLAN and cut._NATIVE_DEFERRED == {(0, 64, 512): 7}


def test_arming_leaves_an_eager_plan_alone(card):
    cut._NATIVE_PLAN[(0, 128, 512)] = {512: 1, 4096: 1}
    _ship(card, 128, 512)
    assert cut.install_traced(torch.nn.Sequential(_layer()), device = torch.device("cuda", 0)) == 1
    assert cut._NATIVE_PLAN[(0, 128, 512)] == {512: 1, 4096: 1}
    assert cut._TRACED_PLAN[(0, 128, 512)] == _WON


@pytest.mark.parametrize("t4_first", [True, False])
def test_a_split_denoiser_arms_each_linear_by_its_own_card(card, monkeypatch, t4_first):
    caps = {0: (7, 5), 1: (8, 9)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: caps[index])
    _ship(card, 128, 512)
    t4, l4 = _layer(), _layer()
    for m, i in ((t4, 0), (l4, 1)):
        # CPU-only torch cannot build cuda tensors, fake or not: a stand-in with the device and shape
        shape = m._buffers.pop("weight_q").shape
        m.weight_q = type("_W", (), {"device": torch.device("cuda", i), "shape": shape})()
    order = (t4, l4) if t4_first else (l4, t4)
    assert cut.install_traced(torch.nn.Sequential(*order)) == 1
    assert t4._cut16_traced and not l4._cut16_traced
    assert set(cut._TRACED_PLAN) == {(0, 128, 512)} and set(cut._TRACED["cards"]) == {0}


def test_the_op_reads_only_armed_entries(monkeypatch):
    monkeypatch.setattr(cut, "eligible", lambda *a: True)
    w, xs, ws = _Cuda(48, 32), torch.ones(4176, 1), torch.ones(48)
    cut._NATIVE_PLAN[(0, 48, 32)] = {512: 1, 4096: 1}
    assert cut._traced_tile(_Cuda(4176, 32), w, xs, ws) is None
    cut._TRACED_PLAN[(0, 48, 32)] = {4096: 4}
    assert cut._traced_tile(_Cuda(4176, 32), w, xs, ws) == 4
    assert cut._traced_tile(_Cuda(600, 32), w, xs[:600], ws) is None


def _cpu_int_mm_or_skip():
    try:
        torch._int_mm(torch.zeros(32, 8, dtype = torch.int8), torch.zeros(8, 8, dtype = torch.int8))
    except RuntimeError as exc:
        pytest.skip(f"this CPU build has no int8 _int_mm: {exc}")


def test_the_fallback_asks_the_operand_card_about_capture(monkeypatch):
    cards = []

    class _Dev:
        def __init__(self, d):
            cards.append(torch.device(d).index)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(torch.cuda, "device", _Dev)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(cut, "native_mm", lambda *a: "eager")
    x = _Cuda(64, 32)
    x.device = torch.device("cuda", 1)
    assert cut._traced_fallback(x, _Cuda(64, 1), _Cuda(48, 32), _Cuda(48)) == "eager"
    assert cards == [1] and cut._TRACED_FALLBACK == [0, 1]
