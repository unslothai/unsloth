# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
hooks = pytest.importorskip("accelerate.hooks")

# By path: importing unsloth needs an accelerator.
_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_block_compile.py")
_SPEC = importlib.util.spec_from_file_location("_u_block_compile_device_map_packed", _PATH)
M = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = M  # torch.compile imports a traced module by name.
_SPEC.loader.exec_module(M)


pytestmark = pytest.mark.skipif(
    not M._torch_supported(), reason = "decoder layers are compiled from torch 2.7 on"
)


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    # Other test modules set these process-wide.
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)


_COMPILE = torch.compile


class _Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8)

    def forward(
        self,
        hidden_states,
        position_ids = None,
        packed_seq_lengths = None,
        max_length_q = None,
        **kwargs,
    ):
        return torch.tanh(self.proj(hidden_states)).cumsum(1)


class _HookedDecoderLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attention()
        self.norm = torch.nn.LayerNorm(8)

    def forward(
        self,
        hidden_states,
        attention_mask = None,
        **kwargs,
    ):
        return hidden_states + self.self_attn(self.norm(hidden_states), **kwargs)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_HookedDecoderLayer(), _HookedDecoderLayer()])


def _split_model(skip_keys):
    model = _Model().train()
    for module in model.layers.modules():
        if isinstance(module, torch.nn.ModuleList):
            continue
        hooks.add_hook_to_module(
            module, hooks.AlignDevicesHook(execution_device = "cpu", skip_keys = skip_keys)
        )
    return model


@pytest.fixture
def frames(monkeypatch):
    from torch._dynamo.testing import CompileCounter

    counter, real = CompileCounter(), torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real(fn, backend = counter, fullgraph = False, dynamic = None),
    )
    monkeypatch.setattr(M, "_CUDAGRAPH_MODE", "off")
    original = _HookedDecoderLayer.forward
    torch._dynamo.reset()
    yield counter
    _HookedDecoderLayer.forward = original
    torch._dynamo.reset()


def _install(model):
    with pytest.MonkeyPatch.context() as patch:
        # The install step wants a card; counting graphs does not.
        patch.setattr(torch.cuda, "is_available", lambda: True)
        return M.patch_block_compile(model)


def _step(layer, lengths):
    x = torch.randn(1, sum(lengths), 8, requires_grad = True)
    kwargs = dict(
        position_ids = torch.cat([torch.arange(n) for n in lengths])[None],
        packed_seq_lengths = torch.tensor(lengths, dtype = torch.int32),
        max_length_q = max(lengths),
        max_length_k = max(lengths),
    )
    out = layer(x, **kwargs)
    out.sum().backward()
    torch.testing.assert_close(out, _HookedDecoderLayer.forward.__wrapped__(layer, x, **kwargs))


@pytest.mark.parametrize(
    "skip_keys", [None, "past_key_values", ["past_key_values", "shared_kv_states"]]
)
def test_packed_rows_of_a_split_model_keep_one_graph(frames, skip_keys):
    model = _split_model(skip_keys)
    assert _install(model) == ["_HookedDecoderLayer"]
    _step(model.layers[0], [5, 4, 3])
    first = frames.frame_count
    for lengths in ([6, 6, 2, 2], [3, 3, 9], [7, 9]):
        _step(model.layers[0], lengths)
        _step(model.layers[1], lengths)
    assert frames.frame_count == first == 1


def test_the_hooks_keep_their_own_keys(frames):
    shared = ["past_key_values"]
    model = _split_model(shared)
    _install(model)
    _install(model)
    keys = model.layers[0].self_attn._hf_hook.skip_keys
    assert keys == ["past_key_values", "max_length_q", "max_length_k"]
    assert shared == ["past_key_values"]


def _plain_step(layer, rows, length):
    x = torch.randn(rows, length, 8, requires_grad = True)
    out = layer(x)
    out.sum().backward()
    torch.testing.assert_close(out, _HookedDecoderLayer.forward.__wrapped__(layer, x))


def _fused(self, hidden_states, **kwargs):
    return torch.tanh(self.proj(hidden_states)).cumsum(1)


@pytest.mark.parametrize("fused", [False, True], ids = ["class_forward", "fused_forward"])
def test_ordinary_rows_of_a_split_model_keep_one_graph(frames, fused):
    model = _split_model("past_key_values")
    for layer in model.layers if fused else ():
        layer.self_attn._old_forward = types.MethodType(_fused, layer.self_attn)
    _install(model)
    for length in (12, 16, 9):
        for layer in model.layers:
            _plain_step(layer, 2, length)
    assert frames.frame_count == 1


@pytest.fixture
def old_dynamo(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.13.0")


def _forwards(layer):
    slots = ("forward", "_old_forward", "_hf_hook")
    return {
        name: tuple(module.__dict__.get(slot) for slot in slots)
        for name, module in layer.named_modules()
    }


def test_only_hooks_with_nothing_to_move_leave_a_compiled_call(frames, old_dynamo):
    model = _split_model("past_key_values")
    layer, other = model.layers
    layer.norm._hf_hook.offload = True
    _install(model)
    before = _forwards(layer)
    taken = M._take_idle_hooks_out(layer)
    inside = _forwards(layer)
    M._put_idle_hooks_back(taken)
    assert {name for name in before if inside[name] != before[name]} == {
        "self_attn",
        "self_attn.proj",
    }
    assert inside["self_attn"] == inside["self_attn.proj"] == (None, None, None)
    assert _forwards(layer) == before and all(map(all, before.values()))
    other.self_attn._hf_hook.skip_keys = None
    M._note_idle_hooks([other])
    hooks.add_hook_to_module(other.self_attn.proj, hooks.AlignDevicesHook(execution_device = "cpu"))
    before = _forwards(other)
    taken = M._take_idle_hooks_out(other)
    inside = _forwards(other)
    M._put_idle_hooks_back(taken)
    assert {name for name in before if inside[name] != before[name]} == {"norm"}


def test_a_layer_with_a_part_on_another_card_keeps_every_hook(frames, old_dynamo):
    model = _split_model("past_key_values")
    layer = model.layers[0]
    layer.self_attn._hf_hook.execution_device = "cuda:1"
    layer.self_attn._hf_hook.io_same_device = True
    _install(model)
    assert M._take_idle_hooks_out(layer) == []


class _Rotary(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(4), persistent = False)


def test_a_part_without_weights_that_feeds_the_attention_from_another_card_keeps_every_hook(
    frames, old_dynamo
):
    model = _split_model("past_key_values")
    layer = model.layers[0]
    layer.rotary_emb = hooks.add_hook_to_module(_Rotary(), hooks.AlignDevicesHook())
    layer.rotary_emb._hf_hook.execution_device = "cuda:1"
    _install(model)
    assert M._take_idle_hooks_out(layer) == []


def test_every_layer_of_both_cards_steps_aside_as_dispatch_model_hooks_it(
    frames, old_dynamo, monkeypatch
):
    accelerate = pytest.importorskip("accelerate")
    # The cards are only numbers here: nothing moves.
    monkeypatch.setattr(hooks, "set_module_tensor_to_device", lambda *args, **kwargs: None)
    model = _Model().train()
    model.rotary_emb = _Rotary()
    device_map = {"layers.0": 0, "layers.1": 1, "rotary_emb": 1}
    accelerate.dispatch_model(model, device_map, skip_keys = "past_key_values")
    for layer in model.layers:
        layer.self_attn.rotary_emb = model.rotary_emb
    _install(model)
    for layer, card in zip(model.layers, (0, 1)):
        assert layer._hf_hook.execution_device == card
        before = _forwards(layer)
        taken = M._take_idle_hooks_out(layer)
        inside = _forwards(layer)
        M._put_idle_hooks_back(taken)
        aside = {name for name in before if inside[name] != before[name]} - {"self_attn.rotary_emb"}
        assert aside == {"self_attn", "self_attn.proj", "norm"}
        assert _forwards(layer) == before


def test_the_rotary_embedding_every_attention_shares_keeps_no_layer_from_it(frames, old_dynamo):
    model = _split_model("past_key_values")
    shared = torch.nn.Identity()
    hook = hooks.AlignDevicesHook(execution_device = "cpu")
    hooks.add_hook_to_module(shared, hook)
    hook.execution_device = "cuda:1"
    for layer in model.layers:
        layer.self_attn.rotary_emb = shared
    _install(model)
    for layer in model.layers:
        taken = M._take_idle_hooks_out(layer)
        assert taken and shared.__dict__["_hf_hook"] is hook
        M._put_idle_hooks_back(taken)
    for length in (4, 6):
        for layer in model.layers:
            _plain_step(layer, 2, length)
    assert frames.frame_count == 1


def test_the_hooked_forwards_are_back_after_a_failed_call(frames, old_dynamo):
    model = _split_model("past_key_values")
    _install(model)
    layer = model.layers[0]
    before = _forwards(layer)
    with pytest.raises(Exception):
        layer(torch.randn(1, 4, 7))
    assert _forwards(layer) == before


@pytest.mark.skipif(
    tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10),
    reason = "torch < 2.10 keeps PEFT's order under compile",
)
@pytest.mark.parametrize("reentrant", [None, True, False], ids = ["kept", "reentrant", "early_stop"])
def test_every_lora_of_a_split_model_is_still_added_first(frames, monkeypatch, reentrant):
    peft = pytest.importorskip("peft")
    if importlib.util.find_spec("unsloth_zoo") is None:
        pytest.skip("unsloth_zoo builds PEFT's compiled forward")
    import unsloth  # noqa: F401
    from peft.tuners.lora.layer import Linear as LoraLinear
    from torch.utils.checkpoint import checkpoint
    from unsloth_zoo.compiler import patch_lora_forwards

    monkeypatch.setattr(LoraLinear, "forward", LoraLinear.forward)
    patch_lora_forwards({})
    monkeypatch.setattr(torch, "__version__", "2.13.0")
    graphs = []

    def backend(graph, _):
        graphs.append(sum("addmm" in str(node.target) for node in graph.graph.nodes))
        return graph

    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: _COMPILE(fn, backend = backend))

    def outputs(split):
        torch._dynamo.reset()
        graphs.clear()
        torch.manual_seed(0)
        model = _split_model("past_key_values") if split else _Model().train()
        config = peft.LoraConfig(r = 4, target_modules = ["proj"], init_lora_weights = "gaussian")
        model = peft.get_peft_model(model, config, autocast_adapter_dtype = False)
        model.to(torch.bfloat16)
        layers = model.base_model.model.layers
        for layer in layers:
            torch.nn.init.normal_(layer.self_attn.proj.lora_B["default"].weight, std = 1e-3)
        _install(model)
        before = [_forwards(layer) for layer in layers]
        x = hidden = torch.randn(2, 16, 8, dtype = torch.bfloat16, requires_grad = True)
        for layer in layers:
            hidden = (
                layer(hidden)
                if reentrant is None
                else checkpoint(layer, hidden, use_reentrant = reentrant)
            )
        hidden.float().sum().backward()
        assert [_forwards(layer) for layer in layers] == before
        assert set(graphs) == {2}
        return hidden.detach(), x.grad

    one_card, split = outputs(False), outputs(True)
    assert all(map(torch.equal, one_card, split))


def test_a_compressed_tensors_layer_outside_the_card_runs_plain(monkeypatch):
    offload = pytest.importorskip("compressed_tensors.offload.module")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_HookedDecoderLayer, "forward", _HookedDecoderLayer.forward)
    model = _Model().train()
    offload.offload_module(model.layers[1].self_attn.proj, torch.device("cuda", 0), "cpu")
    M.reset_block_compile_stats()
    assert M.patch_block_compile(model) == ["_HookedDecoderLayer"]
    assert [x.__dict__.get("_unsloth_block_mode") == M._OFF for x in model.layers] == [False, True]
    assert M.get_block_compile_stats()["_HookedDecoderLayer"]["skipped"] == 1
