# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

IL = pytest.importorskip("unsloth.kernels.int8_lora")
FL = pytest.importorskip("unsloth.kernels.fp8_lora")
from unsloth.models import float8_training as f8t  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(autouse = True)
def _cpu_kernel(monkeypatch):
    def quantize(x, out = None):
        codes = IL.quantize_weight(x)
        return codes if out is None else tuple(o.copy_(c) for o, c in zip(out, codes))

    monkeypatch.setattr(IL, "quantize_rotated_rows", quantize)
    monkeypatch.setattr(IL, "_STREAM_SCRATCH", {})


def _linear(
    rows = 256,
    cols = 128,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    layer = torch.nn.Linear(cols, rows, bias = False, dtype = torch.bfloat16)
    layer.weight.data = torch.randn(rows, cols, generator = g).bfloat16()
    layer.weight.requires_grad_(False)
    return layer


class _Swapper:
    def __init__(self, layers, indices):
        self.layers, self.indices = layers, indices
        self.blocks = [types.SimpleNamespace(home = CPU, follower = None) for _ in indices]
        self.host = {i: [m.weight.data for m in self.linears(i)] for i in indices}
        for i in indices:
            self.leave(i)

    def linears(self, i):
        return [m for m in self.layers[i].modules() if isinstance(m, torch.nn.Linear)]

    def follow(self, i, follower):
        self.blocks[self.indices.index(i)].follower = follower
        return CPU

    def host_copy(self, i, param):
        for m, w in zip(self.linears(i), self.host[i]):
            if m.weight is param:
                return w

    def enter(self, i):
        for m, w in zip(self.linears(i), self.host[i]):
            m.weight.data = w.clone()
        follower = self.blocks[self.indices.index(i)].follower
        if follower is not None:
            follower.arrived()

    def leave(self, i):
        follower = self.blocks[self.indices.index(i)].follower
        if follower is not None:
            follower.left()
        for m in self.linears(i):
            m.weight.data = torch.empty(0, dtype = torch.bfloat16)


def _streamed(*layers):
    for layer in layers:
        IL.attach_int8_streamed_base(layer, CPU)
    swapper = _Swapper(torch.nn.ModuleList([torch.nn.ModuleList(layers)]), [0])
    swapper.follow(0, IL.StreamedCodes(layers, swapper, 0))
    return [layer.__dict__["_unsloth_fp8_lora"] for layer in layers], swapper


def _same_codes(q, s, wq, ws):
    close = torch.allclose(s, ws, rtol = 1e-5) and (q.int() - wq.int()).abs().max() <= 1
    return close and (q != wq).float().mean() < 1e-3


@pytest.mark.parametrize("rows", [96, 128, 129, 256, 1000])
def test_codes_are_written_over_the_weight_without_reading_a_changed_row(rows):
    weight = _linear(rows, 256).weight.data
    wq, ws = IL.quantize_weight(weight)
    got = weight.clone()
    q, s = IL._codes_in_place(got)
    assert _same_codes(q, s, wq, ws)
    start, size = got.data_ptr(), got.nbytes
    assert q.data_ptr() == start and s.data_ptr() + s.nbytes <= start + size


def test_codes_live_only_while_the_layer_is_there():
    layers = [_linear(), _linear(384, 256, 1)]
    want = [IL.quantize_weight(layer.weight) for layer in layers]
    states, swapper = _streamed(*layers)
    assert not any(s.ready or s.wq.numel() for s in states)
    for _ in range(2):
        swapper.enter(0)
        swapper.blocks[0].follower.arrived()
        for layer, state, host, (wq, ws) in zip(layers, states, swapper.host[0], want):
            assert state.ready and _same_codes(state.wq, state.ws, wq, ws)
            assert layer.weight.data_ptr() == host.data_ptr()
        swapper.leave(0)
        assert not any(s.ready or s.wq.numel() or s.offloaded for s in states)
    assert [s.quantizations for s in states] == [2, 2]


def test_codes_made_while_decoding_serve_a_training_step():
    layer = _linear()
    (state,), swapper = _streamed(layer)
    IL._STREAM_SCRATCH.clear()
    with torch.inference_mode():
        swapper.enter(0)
    assert state.ready
    swapper.leave(0)
    swapper.blocks[0].follower.left()
    swapper.enter(0)
    swapper.blocks[0].follower.arrived()
    tensors = [state.wq, state.ws, *(t for made in IL._STREAM_SCRATCH.values() for t in made)]
    assert not any(t.is_inference() for t in tensors)
    a = torch.ones(128, requires_grad = True)
    x = a.bfloat16() * torch.randn(4, 128).bfloat16()
    y = x @ IL.dequantize_weight(state.wq, state.ws, torch.bfloat16).t()
    y.float().sum().backward()
    assert a.grad is not None


def test_a_layer_kept_on_the_card_for_generate_runs_in_16_bit():
    layer = _linear()
    (state,), swapper = _streamed(layer)
    layer.weight.data = swapper.host[0][0].clone()
    x = torch.randn(4, 128).bfloat16()
    assert not state._use_fp8(x) and not state.offloaded
    assert torch.equal(state.matmul(x, layer.weight), x @ layer.weight.t())


def test_the_weight_in_host_ram_is_never_written():
    layers = [_linear()]
    (state,), swapper = _streamed(*layers)
    swapper.enter(0)
    host = swapper.host[0][0]
    want = host.clone()
    state.left()
    assert not state.arrived(layers[0].weight, host) and not state.ready
    assert torch.equal(host, want)


def test_new_weights_are_used_at_once():
    layer = _linear()
    (state,), swapper = _streamed(layer)
    swapper.enter(0)
    new = _linear(seed = 5).weight.data
    swapper.host[0][0].copy_(new)
    FL._fp8_requantize_after_load(layer, None)
    assert state.ready and torch.equal(state.wq, IL.quantize_weight(new)[0])
    assert torch.equal(layer.weight, new)


@pytest.mark.parametrize("bring_back", [FL.restore_fp8_lora_master, FL.detach_fp8_lora_base])
def test_a_merge_finds_the_16_bit_weight_on_the_card(bring_back):
    layer = _linear()
    want, x = layer.weight.data.clone(), torch.randn(64, 128).bfloat16()
    (state,), swapper = _streamed(layer)
    swapper.enter(0)
    place = state.place
    bring_back(layer)
    assert not state.ready and not state.offloaded
    assert torch.equal(layer.weight, want) and layer.weight.data_ptr() == place.data_ptr()
    assert torch.equal(layer(x), torch.nn.functional.linear(x, want))


def test_a_weight_that_does_not_stream_from_ram_stays_16_bit(monkeypatch):
    layer = _linear()
    want, x = layer.weight.data.clone(), torch.randn(64, 128).bfloat16()
    (state,), swapper = _streamed(layer)
    monkeypatch.setattr(swapper, "host_copy", lambda i, param: None)
    monkeypatch.setattr(IL, "int8_lora_fwd", lambda *a, **k: pytest.fail("int8 without codes"))
    swapper.enter(0)
    assert not state.ready and torch.equal(layer(x), torch.nn.functional.linear(x, want))


# PyTorch's own error, and what the driver reports.
@pytest.mark.parametrize(
    "error", [torch.cuda.OutOfMemoryError("no room"), RuntimeError("CUDA error: out of memory")]
)
def test_a_full_card_runs_the_layer_in_16_bit(monkeypatch, error):
    layer = _linear(1000)
    want, x = layer.weight.data.clone(), torch.randn(64, 128).bfloat16()
    (state,), swapper = _streamed(layer)
    real, calls = IL.quantize_rotated_rows, []

    def full(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise error
        return real(*a, **k)

    with monkeypatch.context() as patch:
        patch.setattr(IL, "quantize_rotated_rows", full)
        swapper.enter(0)
    assert len(calls) == 3 and not state.ready and torch.equal(layer.weight, want)
    assert torch.equal(layer(x), torch.nn.functional.linear(x, want))
    swapper.leave(0)
    swapper.enter(0)
    assert state.ready


def test_a_detached_layer_is_an_ordinary_linear_again():
    a, b = _linear(seed = 1), _linear(seed = 2)
    (sa, sb), swapper = _streamed(a, b)
    weight = a.weight
    FL.detach_fp8_lora_base(a)
    assert (
        "_unsloth_fp8_lora" not in a.__dict__ and "forward" not in a.__dict__ and a.weight is weight
    )
    swapper.enter(0)
    assert sb.ready and not sa.ready


def test_a_failed_move_to_the_card_leaves_streamed_layers_working(monkeypatch):
    streamed, resident = _linear(seed = 1), _linear(seed = 2)
    (state,), swapper = _streamed(streamed)
    other = IL.attach_int8_lora_base(resident, offload = False)
    swapper.enter(0)

    def full(module):
        raise torch.cuda.OutOfMemoryError("no room")

    monkeypatch.setattr(other, "offloaded", True)
    monkeypatch.setattr(other, "restore", full)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        f8t._int8_masters_to_device((streamed, resident))
    assert state.ready and streamed.weight.data_ptr() == swapper.host[0][0].data_ptr()


class _Lora(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_layer = base
        self.lora_A = torch.nn.ModuleDict()

    @property
    def weight(self):
        return self.base_layer.weight


@pytest.mark.parametrize("switch, streamed", [(None, False), ("1", True), ("0", False)])
def test_offloaded_layers_get_the_int8_base(monkeypatch, switch, streamed):
    class Layer(torch.nn.Module):
        def __init__(self, k):
            super().__init__()
            self.q_proj, self.o_proj = _Lora(_linear(seed = k)), _Lora(_linear(384, 256, k + 9))

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(Layer(k) for k in range(3))
    want = {
        n: IL.quantize_weight(m.weight)[0]
        for n, m in model.named_modules()
        if type(m) is torch.nn.Linear
    }
    swapper = _Swapper(model.layers, [1, 2])
    model.layers.__dict__["_unsloth_block_swap"] = swapper
    if switch is None:
        monkeypatch.delenv("UNSLOTH_INT8_LORA_STREAMED", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_INT8_LORA_STREAMED", switch)
    monkeypatch.setattr(f8t, "_fp8_lora_request", lambda model: "int8_lora_rotated")
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_operators", lambda model: None)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_loss", lambda model: None)
    monkeypatch.setattr(IL, "_device_refusal", lambda device: None)
    f8t.enable_fp8_lora(model, allow_cpu = True)
    states = {n: m.__dict__.get("_unsloth_fp8_lora") for n, m in model.named_modules() if n in want}
    assert type(states["layers.0.q_proj.base_layer"]) is IL.Int8LoRABaseState
    assert [
        type(states[f"layers.{k}.{p}.base_layer"]) is IL.Int8StreamedBaseState
        for k in (1, 2)
        for p in ("q_proj", "o_proj")
    ] == [streamed] * 4
    if not streamed:
        assert states["layers.1.q_proj.base_layer"] is None and swapper.blocks[0].follower is None
        return
    swapper.enter(1)
    for name, state in states.items():
        if name.startswith("layers.1."):
            assert torch.equal(state.wq, want[name])
        elif name.startswith("layers.2."):
            assert not state.ready
    swapper.leave(1)
    f8t.restore_fp8_lora_for_inference(model)
    swapper.enter(1)
    assert not any("_unsloth_fp8_lora" in m.__dict__ for m in model.modules())


class _ReadsRaw(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.o_proj = _Lora(_linear(128, seed = 90)), _Lora(_linear(128, seed = 91))

    def forward(self, x):
        return self.o_proj.base_layer(x) + x @ self.q_proj.weight.t()


def test_every_streamed_layer_of_a_chain_runs_int8(monkeypatch):
    class Layer(torch.nn.Module):
        def __init__(self, k):
            super().__init__()
            self.q_proj, self.o_proj = (_Lora(_linear(128, seed = 2 * k + j)) for j in (0, 1))

        def forward(self, x):
            return self.o_proj.base_layer(self.q_proj.base_layer(x)) / 128

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([*(Layer(k) for k in range(4)), _ReadsRaw(), Layer(5)])
    model.layers[5].q_proj.use_dora = {"default": True}
    swapper = _Swapper(model.layers, list(range(6)))
    model.layers.__dict__["_unsloth_block_swap"] = swapper
    monkeypatch.setenv("UNSLOTH_INT8_LORA_STREAMED", "1")
    monkeypatch.setattr(f8t, "_fp8_lora_request", lambda model: "int8_lora_rotated")
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_operators", lambda model: None)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_loss", lambda model: None)
    monkeypatch.setattr(IL, "_device_refusal", lambda device: None)
    f8t.enable_fp8_lora(model, allow_cpu = True)
    in_16_bit = {
        name
        for name, m in model.named_modules()
        if type(m) is torch.nn.Linear and "_unsloth_fp8_lora" not in m.__dict__
    }
    assert in_16_bit == {"layers.4.q_proj.base_layer", "layers.5.q_proj.base_layer"}

    ran = {"fwd": 0, "dgrad": 0}

    def fwd(
        x,
        wq,
        ws,
        out = None,
    ):
        ran["fwd"] += 1
        return x @ IL.dequantize_weight(wq, ws, x.dtype).t()

    def dgrad(
        dy,
        wq,
        ws,
        wqt = None,
        out = None,
    ):
        ran["dgrad"] += 1
        return dy @ IL.dequantize_weight(wq, ws, dy.dtype)

    monkeypatch.setattr(IL, "int8_lora_fwd", fwd)
    monkeypatch.setattr(IL, "int8_lora_dgrad", dgrad)
    for step in (1, 2):
        x = torch.randn(8, 128).bfloat16().requires_grad_()
        h = x
        for k, layer in enumerate(model.layers):
            swapper.enter(k)
            h = layer(h)
        h.float().sum().backward()
        assert x.grad is not None
        for k in range(6):
            swapper.leave(k)
        assert ran == {"fwd": 10 * step, "dgrad": 10 * step}


@pytest.mark.parametrize(
    "tokens, steps, streamed",
    [(512, 9000, False), (1024, None, True), (1024, 200, False), (1024, 300, True)],
)
def test_streamed_layers_have_a_floor_of_their_own(monkeypatch, tokens, steps, streamed):
    resident, away = _linear(seed = 1), _linear(seed = 2)
    IL.attach_int8_lora_base(resident, offload = False)
    _, swapper = _streamed(away)
    away.__dict__["_unsloth_fused_lora_forward"] = object()
    model = torch.nn.ModuleList([resident, away])
    model.config = types.SimpleNamespace(hidden_size = 2048)
    model._unsloth_int8_lora_auto = True
    model.__dict__["_unsloth_fp8_lora_bases"] = (resident, away)
    monkeypatch.delenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", raising = False)
    floor = f8t.int8_lora_auto_min_tokens
    monkeypatch.setattr(
        f8t,
        "int8_lora_auto_min_tokens",
        lambda hidden, sms = None, device = None: 224 if sms == 28 else floor(hidden, sms, device),
    )
    monkeypatch.setattr(f8t, "_multiprocessor_count", lambda device: 28)
    monkeypatch.setattr(resident.__dict__["_unsloth_fp8_lora"], "device", torch.device("cuda", 0))
    monkeypatch.setattr(f8t, "_card_min_tokens", lambda device: 0)
    batch = {"input_ids": torch.zeros(1, tokens, dtype = torch.long)}
    trainer = types.SimpleNamespace(
        model = model, args = types.SimpleNamespace(gradient_accumulation_steps = 2)
    )
    if steps is not None:
        trainer.state = types.SimpleNamespace(max_steps = steps + 5, global_step = 5)
    f8t.note_longest_int8_batch(trainer)
    assert f8t.settle_int8_lora_auto(model, batch) == "int8"
    assert "_unsloth_fp8_lora" in resident.__dict__
    assert (
        ("_unsloth_fp8_lora" in away.__dict__)
        == streamed
        == ("_unsloth_fused_lora_forward" in away.__dict__)
    )
    assert model.__dict__["_unsloth_fp8_lora_bases"] == (
        (resident, away) if streamed else (resident,)
    )
    assert bool(model.__dict__.get(f8t._STREAMED_INT8_OFF)) != streamed
