# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")

from core.inference import diffusion_convrot_quant as rotq  # noqa: E402
from core.inference import diffusion_flux3_step_kernels as step  # noqa: E402
from core.inference import diffusion_flux_convrot_fused as fused  # noqa: E402
from core.inference import diffusion_int8_fused as int8_fused  # noqa: E402
from core.inference import diffusion_int8_gemm as gemm  # noqa: E402
from core.inference import diffusion_int8_lora_columns as cols  # noqa: E402
from core.inference import diffusion_lora_addmm as addmm  # noqa: E402
from core.inference.diffusion_multigpu import _mirror_scales  # noqa: E402

BF = torch.bfloat16
K = 512
STRENGTH = 0.8
QKV = ("to_q", "to_k", "to_v")
REAL_MEASURED, REAL_CARDS = cols._measured, int8_fused.resident_cuda_cards


def _quant(x):
    return step._row_quant(step._rotate(x.float()))


class Weight:
    def __init__(
        self,
        weight,
        group = 256,
    ):
        w = cols._rotated(weight.detach(), group)
        self.scale = (w.abs().amax(1, keepdim = True) / 127.5).float()
        self.qdata = (w / self.scale).round().clamp(-128, 127).to(torch.int8)


def _base_forward(self, x):
    q, xs = _quant(x.reshape(-1, x.shape[-1]))
    w = self.__dict__[gemm._REC][3]
    y = gemm._OP_HANDLE(q, w.qdata, xs, w.scale.reshape(-1), None)
    return y.reshape(*x.shape[:-1], y.shape[-1])


def _swap(linear):
    w = Weight(linear.weight)
    linear.weight = None
    linear.__dict__["weight"] = w
    del linear._parameters["weight"]
    fwd = types.MethodType(gemm._linear_forward, linear)
    linear.__dict__.update(
        {gemm._REC: ("v2", 256, True, w, True), gemm._MARK: None, gemm._FWD: fwd, "forward": fwd}
    )


def _attn(
    targets = ("to_q", "to_k", "to_v"),
    names = ("style",),
    rank = 16,
    n = 256,
    size = 0.002,
    own = None,
):
    from peft import LoraConfig, inject_adapter_in_model

    torch.manual_seed(0)
    m = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v", "to_out"):
        setattr(m, name, torch.nn.Linear(K, n, bias = False))
    own = {name: (rank, targets) for name in names} | (own or {})
    for name, (r, where) in own.items():
        inject_adapter_in_model(LoraConfig(r = r, lora_alpha = r, target_modules = list(where)), m, name)
    targets = {t for _r, where in own.values() for t in where}
    layers = {t: getattr(m, t) for t in ("to_q", "to_k", "to_v", "to_out")}
    for t, layer in layers.items():
        if t in targets:
            mine = [n for n in own if t in own[n][1]]
            layer.set_adapter(mine)
            for name in mine:
                layer.lora_A[name].to(BF)
                layer.lora_B[name].to(BF)
                torch.nn.init.normal_(layer.lora_B[name].weight, std = size)
                layer.scaling[name] = torch.tensor(STRENGTH)
        _swap(layer.base_layer if t in targets else layer)
    return m


@pytest.fixture(autouse = True)
def cpu(monkeypatch):
    from peft.tuners.lora.layer import Linear

    monkeypatch.setattr(Linear, "forward", Linear.forward)
    assert addmm.install()
    gemm.resolve_peft_forward()
    monkeypatch.setattr(cols, "on_card", lambda _x: True)
    monkeypatch.setattr(cols, "_measured", lambda _i: True)
    monkeypatch.setattr(gemm, "_linear_forward", _base_forward)
    monkeypatch.setattr(cols, "_HANDLE", cols._op())
    monkeypatch.setattr(cols, "_QUANT_HANDLE", cols._quant_op())
    monkeypatch.setattr(rotq, "_rotq_run", lambda x, group, v2, v2d = None, tail = 0: _quant(x))
    monkeypatch.setattr(gemm, "_MIN_ROWS", 1)
    monkeypatch.setattr(cols, "WIDE_K", {})
    monkeypatch.setattr(cols, "_WIDE_HELD", {})
    monkeypatch.setattr(gemm, "_LORA_WIDE_K", cols.WIDE_K)
    monkeypatch.setattr(gemm, "_OP_HANDLE", gemm.reference)
    monkeypatch.setattr(
        rotq,
        "convrot_act_quant",
        lambda x, group, v2, exact = False, columns = None: (
            _quant(x) if columns is None else cols.quant(-1, x, None, None, group, v2, columns)
        ),
    )
    monkeypatch.setattr("core.inference.diffusion_int8_fused.resident_cuda_cards", lambda _t: (0,))
    yield
    torch._dynamo.reset()


def _x(rows = 80):
    return torch.randn(1, rows, K, generator = torch.Generator().manual_seed(3)).to(BF)


def _exact(
    m,
    x,
    names,
    strength = STRENGTH,
    parts = ("to_q", "to_k", "to_v"),
):
    q, xs = _quant(x[0])
    out = []
    for p in parts:
        layer = getattr(m, p)
        base = gemm.lora_base(layer)
        w = base.weight
        y = (q.double() @ w.qdata.double().T) * xs.double()[:, None] * w.scale.double().T
        for name in names if base is not layer else ():
            y += strength * (
                x[0].double()
                @ layer.lora_A[name].weight.double().T
                @ layer.lora_B[name].weight.double().T
            )
        out.append(y)
    return out


def _separate(m, x, parts):
    q, xs = _quant(x[0])
    out = []
    for p in parts:
        layer = getattr(m, p)
        w = gemm.lora_base(layer).weight
        y = gemm.reference(q, w.qdata, xs, w.scale.reshape(-1), None)[None]
        off = gemm.lora_base(layer) is layer or layer.disable_adapters
        out.append(y if off else addmm.add_adapters(layer, x, y))
    return out


def _err(ys, exact):
    a, b = torch.cat([y[0].double() for y in ys], 1), torch.cat(exact, 1)
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("names", [("style",), ("style", "detail")])
@pytest.mark.parametrize("targets", [("to_q", "to_k", "to_v"), ("to_k",)])
def test_the_sum_is_closer_to_the_exact_one_than_separate_products(names, targets):
    m, x = _attn(targets, names), _x()
    linears = (m.to_q, m.to_k, m.to_v)
    with torch.no_grad():
        exact = _exact(m, x, names)
        before = _separate(m, x, ("to_q", "to_k", "to_v"))
        assert cols.install(m) == len(targets)
        after = gemm.shared_rotq_linears(x, linears)
    assert cols.group_of(linears) is not None
    assert _err(after, exact) <= _err(before, exact)
    assert _err(after, exact) < 0.0025  # one bf16 rounding is 0.0017


def test_a_single_layer_takes_its_columns_through_the_wrapper():
    m, x = _attn(("to_out",)), _x()
    with torch.no_grad():
        exact = _exact(m, x, ("style",), parts = ("to_out",))
        before, seen = _separate(m, x, ("to_out",)), cols.CALLS[0]
        assert cols.install(m) == 1
        after = m.to_out(x)
    assert cols.CALLS[0] == seen + 1
    assert _err([after], exact) <= _err(before, exact)


def test_a_new_strength_is_read_at_run_time_and_zero_is_the_plain_layer():
    m, x = _attn(), _x()
    linears = (m.to_q, m.to_k, m.to_v)
    pinned = [layer.scaling for layer in linears]
    with torch.no_grad():
        cols.install(m)
        graphs = []
        run = torch.compile(
            lambda t: gemm.shared_rotq_linears(t, linears),
            backend = lambda gm, _e: graphs.append(gm) or gm,
            fullgraph = True,
        )
        run(x)
        for scaling in pinned:
            scaling["style"].fill_(0.3)
        assert _err(run(x), _exact(m, x, ("style",), 0.3)) < 0.0025
        assert len(graphs) == 1
        for layer in linears:
            layer.__dict__["_disable_adapters"] = True
        plain = [layer(x) for layer in linears]
        assert all(map(torch.equal, plain, _separate(m, x, QKV)))
    assert (
        max(
            float(y.double().sub(e.to(BF).double()).abs().max())
            for y, e in zip(plain, _exact(m, x, ()))
        )
        < 0.1
    )


def _close_rows(
    m,
    cos,
    rank = 16,
):
    x = _x()[0].float()
    x /= x.norm(dim = 1, keepdim = True)
    for i in range(len(x)):
        a = getattr(m, QKV[i % 3]).lora_A["style"].weight[i % rank].float()
        x[i] = cos * a / a.norm() + (1 - cos * cos) ** 0.5 * x[i]
    return (x[None] * K**0.5).to(BF)


def _pinned(
    m,
    monkeypatch,
    base = 1.0,
):
    from core.inference import diffusion

    m.modules_ = [getattr(m, t) for t in QKV]
    pipe = types.SimpleNamespace(transformer = m)
    monkeypatch.setattr(diffusion, "denoiser_modules", lambda _pipe: (("transformer", m),))
    setattr(
        pipe,
        diffusion._PINNED_LORA_SCALES_ATTR,
        tuple((layer, "style", (base, 1)) for layer in m.modules_),
    )
    return lambda strength: diffusion._set_pinned_lora_scales(pipe, {"style": strength})


@pytest.mark.parametrize("raised", [1.5, 2.0])
@pytest.mark.parametrize("cos", [0.35, 0.45])
def test_a_strength_raised_in_place_is_not_cut_off(monkeypatch, cos, raised):
    m = _attn()
    linears, x = tuple(getattr(m, t) for t in QKV), _close_rows(m, cos)
    set_strength = _pinned(m, monkeypatch)
    with torch.no_grad():
        assert cols.install(m) == 3
        group = cols.group_of(linears)
        held = [t.data_ptr() for t in (*group.args, group.scales, *group.wide)]
        first = [y.clone() for y in gemm.shared_rotq_linears(x, linears)]
        assert set_strength(raised)
        up = gemm.shared_rotq_linears(x, linears)
        assert _err(up, _exact(m, x, ("style",), raised)) < 0.003
        fresh = _attn()
        for t in QKV:
            getattr(fresh, t).scaling["style"].fill_(raised)
        cols.install(fresh)
        assert cols.group_of(tuple(getattr(fresh, t) for t in QKV)).copies == group.copies
        loaded = gemm.shared_rotq_linears(x, tuple(getattr(fresh, t) for t in QKV))
        assert all(map(torch.equal, up, loaded))
        assert set_strength(STRENGTH)
        assert all(map(torch.equal, first, gemm.shared_rotq_linears(x, linears)))
    assert held == [t.data_ptr() for t in (*group.args, group.scales, *group.wide)]


def _trade(
    m,
    other,
    rank,
    targets = QKV,
    name = "style",
):
    new = {}
    for t in QKV:
        layer, its = getattr(m, t), getattr(other, t)
        if name not in layer.lora_A:
            continue
        a = torch.zeros_like(layer.lora_A[name].weight)
        b = torch.zeros_like(layer.lora_B[name].weight)
        mine = rank if t in targets else 0
        if mine:
            a[:mine], b[:, :mine] = its.lora_A[name].weight, its.lora_B[name].weight
        new[id(layer), name] = (a, b, 1.0, mine)
    return new


def _put_factors(m, new):
    for (key, name), (a, b, _base, _rank) in new.items():
        layer = next(getattr(m, t) for t in QKV if id(getattr(m, t)) == key)
        layer.lora_A[name].weight.copy_(a)
        layer.lora_B[name].weight.copy_(b)


def _put(
    m,
    new,
    weights = {"style": 1.0, "other": 1.0},
):
    _put_factors(m, new)
    return cols.refit(m, {key: row[3] for key, row in new.items()}, weights)


@pytest.mark.parametrize(
    "names, had, size, targets, rank, split",
    [
        (("style",), 16, 0.002, QKV, 16, (1, 1)),
        (("style",), 16, 0.002, QKV, 6, (1, 3)),
        (("style",), 16, 0.002, ("to_q",), 16, (1, 4)),
        (("style",), 8, 0.02, QKV, 8, (2, 2)),
        (("style",), 8, 0.02, ("to_k",), 3, (2, 4)),
        (("style", "other"), 16, 0.002, QKV, 6, (1, 1)),
        (("style", "other"), 16, 0.002, ("to_k",), 6, (1, 1)),
    ],
)
def test_another_lora_in_the_same_tensors_gets_the_columns_of_a_fresh_load(
    names, had, size, targets, rank, split
):
    m, x = _attn(names = names, size = size, rank = had), _x()
    linears = tuple(getattr(m, t) for t in QKV)
    with torch.no_grad():
        cols.install(m)
        group = cols.group_of(linears)
        held = [t.data_ptr() for t in (*group.args, group.scales, *group.wide)]
        first = [y.clone() for y in gemm.shared_rotq_linears(x, linears)]
        fresh = _attn(names = names, rank = had, own = {"style": (rank, targets)})
        torch.manual_seed(7)
        for t in targets:
            torch.nn.init.normal_(getattr(fresh, t).lora_B["style"].weight, std = 0.002)
        for t in QKV:
            for name in names[1:]:
                for side in ("lora_A", "lora_B"):
                    its = getattr(getattr(m, t), side)[name].weight
                    getattr(getattr(fresh, t), side)[name].weight.copy_(its)
        new = _trade(m, fresh, rank, targets)
        assert cols.can_take(m, new, dict.fromkeys(names, 1.0))
        assert _put(m, new) == 3
        got = gemm.shared_rotq_linears(x, linears)
        cols.install(fresh)
        want = tuple(getattr(fresh, t) for t in QKV)
        its = cols.group_of(want)
        assert its is not None and its.width <= group.width and group.split == its.copies
        assert all(map(torch.equal, got, gemm.shared_rotq_linears(x, want)))
        assert not torch.equal(torch.cat(got), torch.cat(first))
        assert (group.copies, group.split) == split
        if len(names) == 1:
            copy = _attn(names = names, rank = had)
            _put_factors(
                copy,
                {
                    (id(getattr(copy, t)), n): row
                    for t in QKV
                    for (k, n), row in new.items()
                    if k == id(getattr(m, t))
                },
            )
            assert cols.rebuild_replica(m, copy) == 3
            assert all(
                map(
                    torch.equal,
                    cols.group_of(tuple(getattr(copy, t) for t in QKV)).args,
                    group.args,
                )
            )
        assert cols.refit(m) == 0
    assert held == [t.data_ptr() for t in (*group.args, group.scales, *group.wide)]


@pytest.mark.parametrize("size, split", [(0.002, 1), (0.006, 2), (0.012, None)])
def test_a_lora_at_a_high_strength_is_split_as_a_load_at_that_strength(monkeypatch, size, split):
    # 0.013: two copies with room to spare; the random factors differ between torch versions
    m, x = _attn(size = 0.013), _x()
    linears, fresh = tuple(getattr(m, t) for t in QKV), _attn(size = size)
    set_strength = _pinned(m, monkeypatch)
    with torch.no_grad():
        cols.install(m)
        group, new = cols.group_of(linears), _trade(m, fresh, 16)
        for t in QKV:
            getattr(fresh, t).scaling["style"].fill_(2.0)
        cols.install(fresh)
        want = tuple(getattr(fresh, t) for t in QKV)
        its = cols.group_of(want)
        assert (its and its.copies) == split
        assert cols.can_take(m, new, {"style": 2.0}) == bool(split)
        if split:
            assert set_strength(0.0)
            _put(m, new, {"style": 2.0})
            assert set_strength(2.0) and group.split == split
            got = gemm.shared_rotq_linears(x, linears)
            assert all(map(torch.equal, got, gemm.shared_rotq_linears(x, want)))


def test_a_lora_that_needs_more_columns_than_the_loaded_one_has_does_not_fit():
    m, strong = _attn(), _attn(size = 0.03)
    with torch.no_grad():
        cols.install(m)
        assert not cols.can_take(m, _trade(m, strong, 16), {"style": 1.0})
        for t in QKV:
            getattr(strong, t).lora_B["style"].weight.mul_(1e4)
        assert not cols.can_take(m, _trade(m, strong, 16), {"style": 1.0})


def test_columns_that_cannot_be_made_again_give_way_to_the_separate_pass(monkeypatch):
    m = _attn()
    x, set_strength = _close_rows(m, 0.45), _pinned(m, monkeypatch)
    real, calls = cols.quantize, []

    def full(*args, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise torch.OutOfMemoryError("no memory")
        return real(*args, **kw)

    with torch.no_grad():
        cols.install(m)
        monkeypatch.setattr(cols, "quantize", full)
        assert not set_strength(2.0) and len(calls) == 2
        for t in QKV:
            getattr(m, t).scaling["style"] = 2.0
        linears = tuple(getattr(m, t) for t in QKV)
        assert cols.group_of(linears) is None
        assert _err([layer(x) for layer in linears], _exact(m, x, ("style",), 2.0)) < 0.003
    assert not set_strength(1.0)


@pytest.mark.parametrize("rslora", [False, True])
def test_a_strength_up_to_the_loads_own_writes_no_column(monkeypatch, rslora):
    m = _attn(rank = 9)
    set_strength = _pinned(m, monkeypatch, 1 / 9**0.5 if rslora else 1.0)
    if rslora:
        for t in QKV:
            layer = getattr(m, t)
            layer.use_rslora["style"], layer.lora_alpha["style"] = True, 1
            layer.scaling["style"].fill_(STRENGTH / 9**0.5)
    with torch.no_grad():
        cols.install(m)
        group = cols.group_of(tuple(getattr(m, t) for t in QKV))
        before = [w._version for w in group.wide]
        for strength in (0.3, 1.0, 0.0):
            assert set_strength(strength)
        assert before == [w._version for w in group.wide]


def test_every_weight_stays_readable_at_its_own_width():
    m = _attn()
    before = [
        gemm.lora_base(getattr(m, t)).weight.qdata.clone()
        for t in ("to_q", "to_k", "to_v", "to_out")
    ]
    with torch.no_grad():
        cols.install(m)
    after = [gemm.lora_base(getattr(m, t)).weight.qdata for t in ("to_q", "to_k", "to_v", "to_out")]
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert cols.REC not in m.to_out.__dict__ and after[0].stride(0) == K + 64
    assert cols.WIDE_K == {K + 64: K}


@pytest.mark.parametrize("wide", [False, True])
def test_a_widened_gemm_runs_the_tile_its_own_width_won(monkeypatch, wide):
    """The race code (the key of the shipped tables) sees the layer's own weight, the kernel the widened operands."""
    from core.inference import diffusion_int8_cutlass as cut

    index, seen = None, {"race": [], "tile": []}
    if wide:
        cols.WIDE_K[K + 64] = K
    k = K + 64 if wide else K
    a, w = torch.ones(8, k, dtype = torch.int8), torch.ones(256, k, dtype = torch.int8)
    xs, ws = torch.ones(8), torch.ones(256)
    key = gemm._cut_key(256, K, xs.dtype, ws.dtype, False)
    monkeypatch.setattr(gemm, "_CUT_PLAN", {index: {key: {8: 3}}})
    monkeypatch.setattr(gemm, "_CUT_FAMILY", {index: 80})
    monkeypatch.setattr(gemm, "_CUT_MIX", {index: {}})
    monkeypatch.setattr(gemm, "_CUT_DEFER_KEYS", {index: {key}})
    monkeypatch.setattr(cut, "slot", lambda _m, entry: entry[8])
    monkeypatch.setattr(cut, "eligible", lambda *_a: True)
    monkeypatch.setattr(gemm, "_note_rows", lambda *_a: None)
    for name in ("_defer_note_rows", "_live_row_race"):
        monkeypatch.setattr(
            gemm, name, lambda _i, a_, w_, *_r: seen["race"].append((a_.shape[1], w_.shape[1]))
        )
    monkeypatch.setattr(
        gemm,
        "_count_step_call",
        lambda _m, a_, w_, *_r: seen["race"].append((a_.shape[1], w_.shape[1])),
    )
    launched = []
    monkeypatch.setattr(
        cut, "launch", lambda a_, w_, *r: launched.append((a_ is a, w_ is w, r[4])) or "cutlass"
    )
    assert gemm._run(a, w, xs, ws, None) == "cutlass"
    assert launched == [(True, True, 3)]
    assert seen["race"] == [(K, K)] * 3
    monkeypatch.setattr(gemm, "_CUT_PLAN", {})
    monkeypatch.setattr(gemm, "_DEVICE_CFG", {index: "default"})
    monkeypatch.setattr(gemm, "_SHAPE_MIN_M", 1)
    monkeypatch.setattr(gemm, "_DEVICE_TILES", {index: ((1, 512, K, K, "own"),)})
    monkeypatch.setattr(gemm, "_aligned", lambda *_a: True)
    monkeypatch.setattr(gemm, "_launch", lambda a_, w_, _x, _s, _b, cfg: (a_ is a, w_ is w, cfg))
    assert gemm._run(a, w, xs, ws, None) == (True, True, "own")


def test_the_fused_quant_kernels_are_called_as_before_without_columns(monkeypatch):
    monkeypatch.undo()
    calls = []
    note = lambda *a, **kw: calls.append((len(a), kw))  # noqa: E731
    monkeypatch.setattr(rotq, "_h16_launch", note)
    monkeypatch.setattr(rotq, "_h16x_launch", note)
    monkeypatch.setattr(rotq, "_h16_ok", lambda *_a: True)
    monkeypatch.setattr(rotq, "producer_layout_ok", lambda *_a: True)
    monkeypatch.setattr(rotq, "_PRODUCER_DEVICE", {None: True})
    x = torch.zeros(4, 256, dtype = BF)
    rotq._rotq_run(x, 256, True, x)
    rotq._producer_run(None, x, x, 256, True)
    rotq._rotq_run(x, 256, True, x, tail = 64)
    rotq._producer_run(None, x, x, 256, True, tail = 64)
    assert calls == [(3, {}), (4, {"act": 0}), (3, {"tail": 64}), (4, {"act": 0, "tail": 64})]


@pytest.mark.parametrize("change", ["dora", "dropout", "float", "off", "env"])
def test_an_adapter_the_columns_cannot_hold_keeps_its_own_products(monkeypatch, change):
    m, x = _attn(), _x()
    if change == "dora":
        m.to_k.use_dora["style"] = True
    elif change == "dropout":
        m.to_k.lora_dropout["style"] = torch.nn.Dropout(0.1)
    elif change == "float":
        m.to_k.scaling["style"] = 0.8
    elif change == "env":
        monkeypatch.setenv(cols.ENV, "0")
    else:
        m.to_k.lora_B["style"].weight.data.mul_(1e6)
    with torch.no_grad():
        n = cols.install(m)
        assert (n == 0) if change == "env" else (cols.REC not in m.to_k.__dict__)
        assert cols.group_of((m.to_q, m.to_k, m.to_v)) is None
        if change == "float":
            got = _separate(m, x, ("to_q",))
            assert _err(got, _exact(m, x, ("style",), parts = ("to_q",))) < 0.004


def test_a_strong_adapter_takes_more_columns_and_does_not_saturate():
    m, x = _attn(rank = 8, size = 0.02), _x()
    with torch.no_grad():
        assert cols.install(m) == 3
        group = cols.group_of((m.to_q, m.to_k, m.to_v))
        assert group.copies > 1
        codes, _xs = _quant(x[0])
        assert int(cols.widen(codes, group)[:, K:].abs().max()) < 127


@pytest.mark.parametrize("kind", ["Flux3ModeTransformerBlock", "Flux3SingleTransformerBlock"])
@pytest.mark.parametrize("could_merge", [True, False])
def test_the_step_kernels_run_on_the_widened_weights(monkeypatch, kind, could_merge):
    from core.inference import diffusion_int8_attention as i8a

    lin = lambda i, o: torch.nn.Linear(i, o, bias = False)  # noqa: E731

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(step.DIM, elementwise_affine = False, eps = 1e-6)
            self.attn, self.ff = torch.nn.Module(), torch.nn.Module()
            for name in ("to_q", "to_k", "to_v"):
                setattr(self.attn, name, lin(step.DIM, step.DIM))
            self.attn.to_out = torch.nn.ModuleList([lin(step.DIM, step.DIM)])
            self.attn.norm_q, self.attn.norm_k = (torch.nn.RMSNorm(128, eps = 1e-6) for _ in "qk")
            self.attn.heads = step.DIM // step.HEAD
            self.attn.processor = types.SimpleNamespace(
                _unsloth_route = lambda tokens, device = None: ("int8", True),
                _unsloth_int8_sinks = False,
            )
            self.ff.linear_in, self.ff.linear_out = lin(step.DIM, 512), lin(256, step.DIM)

    from peft import LoraConfig, inject_adapter_in_model

    Block.__name__ = kind
    block = Block()
    targets = ["to_q", "to_k", "to_v", "to_out.0", "linear_in", "linear_out"]
    inject_adapter_in_model(LoraConfig(r = 32, lora_alpha = 32, target_modules = targets), block, "style")
    for layer in [x for x in block.modules() if isinstance(x.__dict__.get("scaling"), dict)]:
        layer.lora_A.to(BF)
        layer.lora_B.to(BF)
        layer.scaling["style"] = torch.tensor(STRENGTH)
        _swap(layer.base_layer)

    class Flux3Transformer2DModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = block

    model = Flux3Transformer2DModel()
    monkeypatch.setattr(step, "levers", lambda _i: step.LEVERS)
    monkeypatch.setattr(step, "_check", lambda *_a: True)
    monkeypatch.setattr(step, "_card", lambda _x: True)
    parts = (block.attn.to_q, block.attn.to_k, block.attn.to_v)
    with torch.no_grad():
        block.attn.__dict__[fused._QKV_ATTR] = (
            *parts,
            gemm.merge_payloads([p.base_layer for p in parts]),
        )
        assert step.install(model) == 1
        if (
            not could_merge
        ):  # a first start: a race that waits for the first image held this block's weights
            block.attn.__dict__.pop(fused._QKV_ATTR)
            block.__dict__.pop(step.REC_QKV)
            block.__dict__[step.REC] = ("pre", "gate")
            other = torch.nn.Module()
            other.__dict__[step.REC] = step.LEVERS
            monkeypatch.setattr(
                step, "_layers", lambda b, real = step._layers: real(b) if b is block else (b,)
            )
            model.other = other
        assert cols.install(model) == 6
        assert len(block.attn.to_q.__dict__[cols.REC].layers) == 4
        assert block.attn.to_q.__dict__[cols.REC].merged is not None
        assert block.__dict__[step.REC] == step.LEVERS
        assert block.__dict__[step.REC_QKV][1].numel() == 3 * step.DIM
        seen, joined = {}, []

        def pre(c, x, *_a):
            rows = x.shape[0] + (0 if c is None else c.shape[0])
            return torch.zeros(rows, step.DIM, dtype = torch.int8), torch.ones(rows)

        def qkv(codes, _xs, w, ws, *_a):
            seen["qkv"] = (tuple(codes.shape), tuple(w.shape), w.is_contiguous())
            joined[:] = w, ws
            return torch.zeros(codes.shape[0], 3 * step.DIM, dtype = BF)

        def gate(codes, _xs, w, *_a):
            seen["gate"] = (tuple(codes.shape), tuple(w.shape), w.is_contiguous())
            return torch.zeros(codes.shape[0], 256, dtype = BF)

        monkeypatch.setattr(step, "_PRE_OP", pre)
        monkeypatch.setattr(step, "_QKV_OP", qkv)
        monkeypatch.setattr(step, "_GATE_OP", gate)
        monkeypatch.setattr(i8a, "int8_attention_call", lambda q, *_a: q)
        x, ctx = (torch.zeros(1, n, step.DIM, dtype = BF) for n in (12, 5))
        mod = torch.zeros(1, 1, 3 * step.DIM, dtype = BF)
        for off in (False, True):
            for layer in [
                x_ for x_ in block.modules() if isinstance(x_.__dict__.get("scaling"), dict)
            ]:
                layer.__dict__["_disable_adapters"] = off
            text = () if "Mode" in kind else (ctx, mod)
            args = (text[0], x, text[1]) if text else (None, x, None)
            assert step.run(block, *args, mod, (None, None)) is not None
            wide, rows = step.DIM + 128, 17 if text else 12
            assert seen == {
                "qkv": ((rows, wide), (3 * step.DIM, wide), True),
                "gate": ((rows, wide), (512, wide), True),
            }
            seen.clear()

        want = block.__dict__.pop(step.REC_QKV)
        assert step.run(block, *args, mod, (None, None)) is not None
        assert joined[0] is not want[0] and all(torch.equal(a, b) for a, b in zip(joined, want))


def test_a_strength_that_is_no_longer_a_tensor_leaves_the_columns():
    m, x = _attn(), _x()
    with torch.no_grad():
        cols.install(m)
        assert cols.forward(m.to_q, x) is not None
        m.to_q.scaling["style"] = 0.5
        assert cols.forward(m.to_q, x) is None
        assert cols.group_of((m.to_q, m.to_k, m.to_v)) is None


def test_a_copy_on_another_card_builds_its_own_columns():
    import copy

    m, x = _attn(), _x()
    with torch.no_grad():
        cols.install(m)
        assert cols.is_replica_record(cols.REC, m.to_q.__dict__[cols.REC])
        replica = _attn()
        for t in ("to_q", "to_k", "to_v"):
            w = gemm.lora_base(getattr(replica, t)).weight
            w.qdata = copy.deepcopy(gemm.lora_base(getattr(m, t)).weight.qdata)
            assert not w.qdata.is_contiguous()
        cols.before_replica_rebuild(m, replica)
        assert all(
            gemm.lora_base(getattr(replica, t)).weight.qdata.is_contiguous()
            for t in ("to_q", "to_k", "to_v")
        )
        assert cols.rebuild_replica(m, replica) == 3
        assert replica.to_q.__dict__[cols.REC] is not m.to_q.__dict__[cols.REC]
        before = cols.forward(replica.to_q, x)
        assert torch.equal(before, cols.forward(m.to_q, x))
        for t in QKV:
            getattr(m, t).scaling["style"].fill_(0.3)
            assert not _mirror_scales(getattr(replica, t).scaling, getattr(m, t).scaling)
        after = cols.forward(replica.to_q, x)
        assert torch.equal(after, cols.forward(m.to_q, x)) and not torch.equal(after, before)
    assert cols.rebuild_replica(_attn(), _attn()) == 0


@pytest.mark.parametrize("failing", [1, 2])
def test_a_copy_without_memory_for_its_columns_still_adds_the_lora(monkeypatch, failing):
    m, replica, x = _attn(), _attn(), _x()
    real, calls = cols._factors, []

    def full(*args, **kw):
        calls.append(1)
        if len(calls) == failing:
            raise torch.OutOfMemoryError("no memory")
        return real(*args, **kw)

    with torch.no_grad():
        cols.install(m)
        monkeypatch.setattr(cols, "_factors", full)
        cols.rebuild_replica(m, replica)
        assert len(calls) == failing
        layers = [getattr(replica, t) for t in QKV]
        assert _err([layer(x) for layer in layers], _exact(m, x, ("style",))) < 0.003
        assert all(cols.REC not in layer.__dict__ for layer in layers)


def _size_for(strength):
    for size in torch.linspace(0.002, 0.04, 39).tolist():
        need = []
        for s in (1.0, strength):
            m = _attn(rank = 8, size = size)
            for t in QKV:
                getattr(m, t).scaling["style"].fill_(s)
            cols.install(m)
            group = m.to_q.__dict__.get(cols.REC)
            need.append(group and group.copies)
        if need[0] and need[0] != need[1]:
            return size
    raise AssertionError("no such LoRA")


def test_a_copy_built_after_the_strength_was_raised_has_the_same_columns(monkeypatch):
    with torch.no_grad():
        size = _size_for(2.0)
        m, replica = _attn(rank = 8, size = size), _attn(rank = 8, size = size)
        set_strength, x = _pinned(m, monkeypatch), _close_rows(m, 0.45, 8)
        cols.install(m)
        assert set_strength(2.0)
        for t in QKV:
            getattr(replica, t).scaling["style"].fill_(2.0)
        assert cols.rebuild_replica(m, replica) == 3
        mine, its = (n.to_q.__dict__[cols.REC] for n in (m, replica))
        assert its.copies == mine.copies and all(map(torch.equal, its.args, mine.args))
        assert all(map(torch.equal, its.wide, mine.wide))
        assert torch.equal(cols.forward(replica.to_q, x), cols.forward(m.to_q, x))


def test_at_strength_zero_only_the_kernels_that_need_the_wide_weight_see_it(monkeypatch):
    m, x = _attn((*QKV, "to_out")), _x()
    widths = []
    monkeypatch.setattr(
        gemm,
        "_OP_HANDLE",
        lambda a, w, *r: widths.append((a.shape[1], w.shape[1])) or gemm.reference(a, w, *r),
    )
    with torch.no_grad():
        cols.install(m)
        assert cols.active_group((m.to_out,)) is cols.group_of((m.to_out,)) is not None
        m.to_out(x)
        assert widths == [(K + 64, K + 64)]
        for t in (*QKV, "to_out"):
            getattr(m, t).__dict__["_disable_adapters"] = True
        assert cols.active_group((m.to_out,)) is None and cols.group_of((m.to_out,)) is not None
        assert cols.forward(m.to_out, x) is None
        widths.clear()
        plain = m.to_out(x)
        assert widths == [(K, K)]
        assert torch.equal(plain, _separate(m, x, ("to_out",))[0])


@pytest.mark.parametrize("rank, held", [(16, True), (32, True), (48, False)])
def test_a_rank_past_a_quarter_of_the_width_stays_as_it_was(rank, held):
    m = _attn(rank = rank)
    before = [gemm.lora_base(getattr(m, t)).weight.qdata for t in QKV]
    with torch.no_grad():
        assert cols.install(m) == (3 if held else 0)
    after = [gemm.lora_base(getattr(m, t)).weight.qdata for t in QKV]
    assert all((a is b) != held for a, b in zip(before, after))


@pytest.mark.parametrize("change", ["bias", "float16", "lokr"])
def test_other_adapters_and_float16_cards_keep_their_own_path(change):
    from peft import LoKrConfig, inject_adapter_in_model

    if change == "lokr":
        m = torch.nn.Module()
        for t in QKV:
            setattr(m, t, torch.nn.Linear(K, 256, bias = False))
        inject_adapter_in_model(LoKrConfig(r = 8, target_modules = list(QKV)), m, "style")
        for t in QKV:
            _swap(getattr(m, t).base_layer)
    else:
        m = _attn()
        if change == "bias":
            m.to_k.lora_bias["style"] = True
        else:
            gemm.lora_base(m.to_k).__dict__[gemm._F16] = True
    with torch.no_grad():
        assert cols.install(m) == 0
    assert not any(cols.REC in x.__dict__ for x in m.modules())


def test_only_measured_nvidia_cards_take_it_and_never_radeon(monkeypatch):
    monkeypatch.setattr(cols, "_measured", REAL_MEASURED)
    for cap, env, want in (
        ((8, 9), "", 3),
        ((8, 6), "", 0),
        ((12, 0), "", 0),
        ((12, 0), "1", 3),
        ((8, 9), "0", 0),
    ):
        monkeypatch.setenv(cols.ENV, env)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i, cap = cap: cap)
        with torch.no_grad():
            assert cols.install(_attn()) == want, (cap, env)
    monkeypatch.setenv(cols.ENV, "1")
    monkeypatch.setattr("core.inference.diffusion_int8_fused.resident_cuda_cards", REAL_CARDS)
    monkeypatch.setattr("core.inference.diffusion_int8_fused.is_rocm_torch", lambda _t: True)
    monkeypatch.setattr(gemm, "_split_cards", lambda _t: ())
    with torch.no_grad():
        assert cols.install(_attn()) == 0


def test_the_width_map_ends_with_the_model():
    import gc

    first, second = _attn(), _attn()
    with torch.no_grad():
        cols.install(first)
        cols.install(second)
    assert cols.WIDE_K == {K + 64: K}
    del first
    gc.collect()
    assert cols.WIDE_K == {K + 64: K}
    del second
    gc.collect()
    assert cols.WIDE_K == {}


@pytest.mark.parametrize("n", [2, 3])
def test_a_linear_fused_over_several_layers_reads_the_widened_weight(n):
    m = _attn()
    parts = [getattr(m, t) for t in QKV[:n]]
    codes = torch.cat([gemm.lora_base(p).weight.qdata for p in parts])
    lin = types.SimpleNamespace(weight = types.SimpleNamespace(qdata = codes.clone()))
    if n == 2:
        named = (("w1", parts[0]), ("w3", parts[1]), ("w2", m.to_out))
        m.__dict__[int8_fused._SWIGLU_ATTR] = (lin, named, "w2", 256, 0, 256, 256, 256)
    else:
        m.__dict__["_unsloth_fused_qkv"] = (lin, *parts)
    with torch.no_grad():
        assert cols.install(m) == 3
    assert torch.equal(lin.weight.qdata, codes)
    where = lin.weight.qdata.untyped_storage().data_ptr()
    assert all(gemm.lora_base(p).weight.qdata.untyped_storage().data_ptr() == where for p in parts)
    assert _err(gemm.shared_rotq_linears(_x(), _qkv(m)), _exact(m, _x(), ("style",))) < 0.01


def _qkv(m):
    return tuple(getattr(m, t) for t in QKV)


@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_a_broken_adapter_or_no_memory_keeps_the_path_of_before(monkeypatch, bad):
    m = _attn()
    with torch.no_grad():
        m.to_q.lora_B["style"].weight[0, 0] = float(bad)
        assert cols.install(m) == 0
        assert cols.REC not in m.to_q.__dict__
    m = _attn((*QKV, "to_out"))
    real, calls = cols.make_group, []

    def full(*a):
        calls.append(1)
        if len(calls) > 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*a)

    monkeypatch.setattr(cols, "make_group", full)
    with torch.no_grad():
        assert cols.install(m) == 3
    assert cols.REC in m.to_q.__dict__ and cols.REC not in m.to_out.__dict__


def test_an_eager_load_keeps_its_bit_identical_routes():
    m = _attn()
    for t in QKV:
        gemm.lora_base(getattr(m, t)).__dict__[gemm._EXACT] = True
    with torch.no_grad():
        assert cols.install(m) == 0


@pytest.mark.parametrize("raised", [1.5, 2.0])
def test_a_raised_strength_reaches_the_columns_on_the_second_card(monkeypatch, raised):
    from core.inference import diffusion_multigpu as mg

    m, replica = _attn(), _attn()
    set_strength, x = _pinned(m, monkeypatch), _close_rows(m, 0.45)
    pipe = types.SimpleNamespace()
    router = types.SimpleNamespace(
        replica = replica,
        module_ref = lambda: m,
        fingerprint = None,
        warm_primary = {1},
        warm_replica = {1},
        stats = {},
    )
    monkeypatch.setattr(mg, "_CFG_ROUTERS", types.SimpleNamespace(get = lambda _pipe: router))
    with torch.no_grad():
        cols.install(m)
        assert cols.rebuild_replica(m, replica) == 3
        its = replica.to_q.__dict__[cols.REC]
        for strength in (raised, 0.3, raised):
            assert set_strength(strength)
            assert mg.mirror_cfg_replica_adapter_scales(pipe)
            assert replica.to_q.__dict__[cols.REC] is its
            assert all(map(torch.equal, its.wide, m.to_q.__dict__[cols.REC].wide))
            for t in QKV:
                assert torch.equal(
                    cols.forward(getattr(replica, t), x), cols.forward(getattr(m, t), x)
                )
    assert router.warm_replica == {1}


@pytest.mark.parametrize("rank, targets", [(16, QKV), (6, QKV), (16, ("to_k",))])
def test_another_lora_reaches_the_columns_on_the_second_card(rank, targets):
    from core.inference import diffusion_lora_slot as slot
    m, replica, other, x = _attn(), _attn(), _attn(rank = rank, own = {"style": (rank, targets)}), _x()
    with torch.no_grad():
        cols.install(m)
        assert cols.rebuild_replica(m, replica) == 3
        its = replica.to_q.__dict__[cols.REC]
        held = [t.data_ptr() for t in (*its.args, its.scales, *its.wide)]
        for t in targets:
            torch.nn.init.normal_(getattr(other, t).lora_B["style"].weight, std = 0.002)
        before = cols.forward(replica.to_k, x).clone()
        new = _trade(m, other, rank, targets)
        layers = {id(getattr(m, t)): getattr(m, t) for t in QKV}
        rows = [(layers[key], a, b, (base, 1), n) for (key, _s), (a, b, base, n) in new.items()]
        planned, weights = [("style", {"transformer": rows})], {"style": 1.0, "other": 1.0}
        _put(m, new)
        assert slot.write_copy(m, replica, planned, weights)
        assert replica.to_q.__dict__[cols.REC] is its
        assert held == [t.data_ptr() for t in (*its.args, its.scales, *its.wide)]
        assert all(map(torch.equal, its.args, m.to_q.__dict__[cols.REC].args))
        assert all(map(torch.equal, its.wide, m.to_q.__dict__[cols.REC].wide))
        for t in QKV:
            assert torch.equal(cols.forward(getattr(replica, t), x), cols.forward(getattr(m, t), x))
        assert not torch.equal(before, cols.forward(replica.to_k, x))
