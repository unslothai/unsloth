# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The int8 LoRA base of layers that offload_layers streams: codes made when the layer arrives, gone when it leaves."""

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
    monkeypatch.setattr(IL, "_CODE_BUFFERS", {})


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
    """The parts of BlockSwap that the int8 base uses, on the CPU."""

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
    return [layer.__dict__["_unsloth_fp8_lora"] for layer in layers], IL.StreamedCodes(layers)


def test_codes_live_only_while_the_layer_is_there():
    layers = [_linear(), _linear(384, 256, 1)]
    states, codes = _streamed(*layers)
    assert not any(s.ready or s.wq.numel() for s in states)
    for _ in range(2):
        codes.arrived()
        codes.arrived()  # a layer that stayed makes nothing again
        for layer, state in zip(layers, states):
            wq, ws = IL.quantize_weight(layer.weight)
            assert state.ready and torch.equal(state.wq, wq) and torch.equal(state.ws, ws)
        codes.left()
        assert not any(s.ready or s.wq.numel() for s in states)
    assert [s.quantizations for s in states] == [2, 2]
    assert [len(v) for v in IL._CODE_BUFFERS.values()] == [1]  # one buffer went round


def test_layers_on_the_card_together_never_share_codes():
    a, b = _linear(seed = 1), _linear(seed = 2)
    (sa,), ca = _streamed(a)
    (sb,), cb = _streamed(b)
    ca.arrived()
    want = sa.wq.clone()
    cb.arrived()
    assert torch.equal(sa.wq, want) and sa.wq.data_ptr() != sb.wq.data_ptr()


def test_stale_or_missing_codes_mean_16_bit(monkeypatch):
    layer = _linear()
    (state,), codes = _streamed(layer)
    x = torch.randn(64, 128).bfloat16()
    want = torch.nn.functional.linear(x, layer.weight)
    monkeypatch.setattr(IL, "int8_lora_fwd", lambda *a, **k: pytest.fail("int8 without codes"))
    assert torch.equal(layer(x), want)
    codes.arrived()
    assert state._use_fp8(x)
    FL._fp8_requantize_after_load(layer, None)  # new weights were loaded
    assert not state.ready and torch.equal(layer(x), want)
    codes.arrived()  # still on the card: made again from the new weights
    assert state.ready
    FL.restore_fp8_lora_master(layer)  # a merge may write the weight
    assert not state.ready


def test_a_full_card_runs_the_layer_in_16_bit(monkeypatch):
    layer = _linear()
    (state,), codes = _streamed(layer)

    def full(*a, **k):
        raise torch.cuda.OutOfMemoryError("no room")

    with monkeypatch.context() as patch:
        patch.setattr(IL, "quantize_rotated_rows", full)
        codes.arrived()
    assert not state.ready and codes.buffer is None
    codes.arrived()
    assert state.ready


def test_a_detached_layer_is_an_ordinary_linear_again():
    a, b = _linear(seed = 1), _linear(seed = 2)
    (sa, sb), codes = _streamed(a, b)
    weight = a.weight
    FL.detach_fp8_lora_base(a)
    assert (
        "_unsloth_fp8_lora" not in a.__dict__ and "forward" not in a.__dict__ and a.weight is weight
    )
    codes.arrived()
    assert sb.ready and not sa.ready


class _Lora(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_layer = base
        self.lora_A = torch.nn.ModuleDict()


@pytest.mark.parametrize("switch, streamed", [("1", True), ("0", False)])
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


@pytest.mark.parametrize(
    "tokens, steps, streamed",
    [(512, 9000, False), (1024, None, True), (1024, 30, False), (1024, 150, True)],
)
def test_streamed_layers_have_a_floor_of_their_own(monkeypatch, tokens, steps, streamed):
    resident, away = _linear(seed = 1), _linear(seed = 2)
    IL.attach_int8_lora_base(resident, offload = False)
    (state,), codes = _streamed(away)
    away.__dict__["_unsloth_fused_lora_forward"] = object()
    model = torch.nn.ModuleList([resident, away])
    model.config = types.SimpleNamespace(hidden_size = 2048)
    model._unsloth_int8_lora_auto = True
    model.__dict__["_unsloth_fp8_lora_bases"] = (resident, away)
    monkeypatch.delenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", raising = False)
    floor = f8t.int8_lora_auto_min_tokens
    # A small card: layers that stay on it win from 224 tokens on.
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
