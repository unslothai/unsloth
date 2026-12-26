# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A second model in one process runs its class's current forward under FSDP2, not the one the first model had."""

import types

import pytest
import torch

dist = pytest.importorskip("torch.distributed")
fsdp = pytest.importorskip("torch.distributed.fsdp")
if not dist.is_available() or not hasattr(fsdp, "fully_shard"):
    pytest.skip("torch has no FSDP2 fully_shard", allow_module_level = True)
layers = pytest.importorskip("transformers.modeling_layers")


@pytest.fixture
def mesh(tmp_path):
    from torch.distributed.device_mesh import init_device_mesh

    owned = not dist.is_initialized()
    if owned:
        store = tmp_path / "store"
        dist.init_process_group("gloo", init_method = f"file://{store}", rank = 0, world_size = 1)
    try:
        yield init_device_mesh("cpu", (1,), mesh_dim_names = ("dp_shard",))
    finally:
        if owned:
            dist.destroy_process_group()


def test_the_second_model_runs_the_current_forward(mesh):
    from unsloth.models.fsdp2_native import _fully_shard

    class Layer(layers.GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))

        def forward(self, x):
            return x * self.weight

    def run():
        layer = Layer()
        _fully_shard(fsdp.fully_shard, layer, mesh = mesh)
        return layer, layer(torch.ones(2)).tolist()

    stock = Layer.forward
    first, out = run()
    assert out == [1, 1]
    again, _ = run()
    assert type(again) is type(first)  # unchanged: torch's cached class stays
    Layer.forward = lambda self, x: x * self.weight + 5
    assert run()[1] == [6, 6]
    Layer.forward = stock
    assert run()[1] == [1, 1]


def test_the_second_model_through_accelerate(mesh):
    accelerator_module = pytest.importorskip("accelerate.accelerator")
    from accelerate.utils import FullyShardedDataParallelPlugin
    from unsloth.models import fsdp2

    class Layer(layers.GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(2, 2, bias = False)
            torch.nn.init.eye_(self.proj.weight)

        def forward(self, x):
            return self.proj(x)

    class Model(torch.nn.Module):
        _no_split_modules = ["Layer"]

        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer(), Layer()])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    accelerator = types.SimpleNamespace(
        state = types.SimpleNamespace(
            fsdp_plugin = FullyShardedDataParallelPlugin(
                fsdp_version = 2,
                auto_wrap_policy = "TRANSFORMER_BASED_WRAP",
                transformer_cls_names_to_wrap = ["Layer"],
            )
        ),
        torch_device_mesh = mesh,
        parallelism_config = types.SimpleNamespace(fsdp_dim_names = ("dp_shard",)),
        mixed_precision = "no",
        device = torch.device("cpu"),
        is_main_process = True,
    )
    assert fsdp2.install_fsdp2_prepare_hook()

    def run():
        model = accelerator_module.fsdp2_prepare_model(accelerator, Model())
        assert all(isinstance(layer, fsdp.FSDPModule) for layer in model.layers)
        return model(torch.ones(1, 2)).tolist()

    assert run() == [[1, 1]]
    Layer.forward = lambda self, x: self.proj(x) + 5
    assert run() == [[11, 11]]


def test_lora_layers_after_full_finetuning(mesh, monkeypatch):
    # On a GPU full finetuning runs transformers' layers and a LoRA load puts in Unsloth's, whose attention returns
    # three values; the second model stopped with "too many values to unpack (expected 2)".
    qwen3 = pytest.importorskip("transformers.models.qwen3.modeling_qwen3")
    from unsloth.models.fsdp2_native import _fully_shard
    from unsloth.models.llama import LlamaDecoderLayer_fast_forward
    from unsloth.models.qwen3 import Qwen3Attention_fast_forward

    config = qwen3.Qwen3Config(
        vocab_size = 32, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
    )  # fmt: skip
    config._attn_implementation = "sdpa"
    x = torch.randn(1, 5, 32, generator = torch.Generator().manual_seed(0))
    positions = torch.arange(5)[None]
    rotary = qwen3.Qwen3RotaryEmbedding(config)(x, positions)

    def run():
        torch.manual_seed(0)
        layer = qwen3.Qwen3DecoderLayer(config, 0)
        layer.self_attn.rotary_emb = (
            types.SimpleNamespace(  # our attention's table; its own class needs a GPU
                extend_rope_embedding = lambda *args, **kwargs: None,
                get_cached = lambda *args: tuple(t[0] for t in rotary),
            )
        )
        _fully_shard(fsdp.fully_shard, layer, mesh = mesh)
        out = layer(x, position_ids = positions, position_embeddings = rotary)
        return out[0] if isinstance(out, tuple) else out

    full = run()
    monkeypatch.setattr(qwen3.Qwen3Attention, "forward", Qwen3Attention_fast_forward)
    monkeypatch.setattr(qwen3.Qwen3DecoderLayer, "forward", LlamaDecoderLayer_fast_forward)
    torch.testing.assert_close(run().reshape(full.shape), full, atol = 1e-5, rtol = 0)
