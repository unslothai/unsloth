# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys

import pytest
from packaging.version import Version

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
    for layer in model.layers:
        _step(layer, [5, 4, 3])
    first = frames.frame_count
    for lengths in ([6, 6, 2, 2], [3, 3, 9], [7, 9]):
        for layer in model.layers:
            _step(layer, lengths)
    # Below torch 2.14 the hooks' own function of every layer is a guard: one graph per layer.
    shared = Version(torch.__version__.split("+")[0]) >= Version("2.14")
    assert frames.frame_count == first == (1 if shared else len(model.layers))


def test_the_hooks_keep_their_own_keys(frames):
    shared = ["past_key_values"]
    model = _split_model(shared)
    _install(model)
    _install(model)
    keys = model.layers[0].self_attn._hf_hook.skip_keys
    assert keys == ["past_key_values", "max_length_q", "max_length_k"]
    assert shared == ["past_key_values"]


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
