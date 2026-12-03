# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""Dense export of a packed GGUF model whose layers offload_layers (BlockSwap) moved to the host.

An evicted weight is an empty placeholder and a resident one is a view of a slot the next layer's fetch reuses, so
the dense writer must fetch each layer back (once, not per tensor) and copy what it reads before letting it go.
CPU: a stand-in swap registered where unsloth_zoo's `swapped_weights_resident` finds live swaps, with BlockSwap's
evict / fetch semantics (empty placeholders, one reused slot per layer).
"""

import os

import numpy as np
import pytest
import torch
from torch import nn

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp

block_swap = pytest.importorskip("unsloth_zoo.block_swap")
_Q8_0 = ref.GGML_TYPE_IDS["Q8_0"]
_H, _E, _LAYERS = 64, 2, 3


def _q8_blocks(rows, cols, seed):
    elems, size = ref.GGML_BLOCK[_Q8_0]
    raw = np.random.default_rng(seed).integers(
        0, 256, size = (rows * cols // elems, size), dtype = np.uint8
    )
    raw[:, 0:2] = np.array([1e-2], dtype = np.float16).view(np.uint8)
    return torch.from_numpy(raw.reshape(rows, ref.row_bytes(_Q8_0, cols)).copy())


class _Experts(nn.Module):
    def __init__(self, seed):
        super().__init__()
        cls = gp.gguf_expert_param_class()
        blocks = _q8_blocks(_E * 2 * _H, _H, seed).reshape(_E, 2 * _H, -1)
        self.gate_up_proj = cls(blocks, ggml_type = _Q8_0, packed_cols = _H)


class _Layer(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.q_proj = gp.UnslothGGUFLinear.from_packed(
            _q8_blocks(_H, _H, seed), _Q8_0, _H, _H, compute_dtype = torch.bfloat16
        )
        self.norm = nn.Linear(_H, 1, bias = False, dtype = torch.bfloat16).requires_grad_(False)
        self.experts = _Experts(seed + 100)
        # A ModuleList inside the layer must not stop the layer from being fetched.
        self.sub = nn.ModuleList([_Experts(seed + 200)])


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import PretrainedConfig

        self.config = PretrainedConfig(tie_word_embeddings = False)
        self.layers = nn.ModuleList([_Layer(10 * i) for i in range(_LAYERS)])
        self.lm_head = nn.Linear(_H, 8, bias = False, dtype = torch.bfloat16).requires_grad_(False)


class _CpuBlock:
    def __init__(self, layer):
        self.params = list(layer.parameters())
        self.host = [p.data.clone() for p in self.params]
        self.slot = [torch.empty_like(h) for h in self.host]
        self.empties = [torch.empty(0, dtype = p.dtype) for p in self.params]
        self.resident = True

    def wait(self):
        pass

    def fetch(self):
        for p, s, h in zip(self.params, self.slot, self.host):
            s.copy_(h)
            p.data = s
        self.resident = True

    def evict(self):
        for p, e in zip(self.params, self.empties):
            p.data = e
        for s in self.slot:
            s.view(torch.uint8).fill_(123)  # the next layer's fetch reuses the slot
        self.resident = False


class _CpuSwap:
    def __init__(self, layers):
        self.blocks = [_CpuBlock(layer) for layer in layers]
        self.fetches = 0

    def _fetch(
        self,
        block,
        steal = False,
    ):
        if not block.resident:
            self.fetches += 1
            block.fetch()

    def _release(self, block):
        block.evict()


@pytest.fixture
def swapped():
    torch.manual_seed(0)
    model = _Model()
    want = dict(gp._base_state_items(model, torch.bfloat16))
    sw = _CpuSwap(model.layers)
    for b in sw.blocks:
        b.evict()
    block_swap._LIVE_SWAPS.add(sw)
    try:
        yield model, sw, want
    finally:
        block_swap._LIVE_SWAPS.discard(sw)


def _same(got, want):
    assert set(got) == set(want), sorted(set(got) ^ set(want))
    for key, value in want.items():
        assert torch.equal(got[key], value), key


def test_dense_items_fetch_each_offloaded_layer_once(swapped):
    model, sw, want = swapped
    assert "layers.0.q_proj.weight" in want and "layers.0.experts.gate_up_proj" in want
    got = dict(gp._base_state_items(model, torch.bfloat16))
    _same(got, want)
    assert sw.fetches == _LAYERS
    assert not any(b.resident for b in sw.blocks)  # released again


def test_write_gguf_dense_base_under_offload(swapped, tmp_path):
    from safetensors.torch import load_file

    model, sw, want = swapped
    gp.write_gguf_dense_base(model, tmp_path)
    got = {}
    for name in os.listdir(tmp_path):
        if name.endswith(".safetensors"):
            got.update(load_file(os.path.join(tmp_path, name)))
    _same(got, want)
    assert not any(b.resident for b in sw.blocks)


def test_densify_under_offload(swapped):
    model, sw, want = swapped
    assert gp.densify_gguf_packed_model(model, torch.bfloat16) == 3 * _LAYERS
    # The dense replacements are the model's own now; the unpacked weights stay offloaded.
    dense = {k: v for k, v in model.state_dict().items() if "q_proj" in k or "gate_up_proj" in k}
    _same(dense, {k: v for k, v in want.items() if k in dense})
    assert len(dense) == 3 * _LAYERS and sw.fetches == _LAYERS
