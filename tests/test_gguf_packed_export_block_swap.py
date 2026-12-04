# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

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
        index = {id(p): k for k, p in enumerate(self.params)}

        # Like BlockSwap's: a swapped weight reads as a plain copy of its host bytes.
        def hook(module, state_dict, prefix, local_metadata):
            for name, p in module.named_parameters(remove_duplicate = False):
                if id(p) in index and prefix + name in state_dict:
                    state_dict[prefix + name] = (
                        self.host[index[id(p)]].as_subclass(torch.Tensor).clone()
                    )

        layer._register_state_dict_hook(hook)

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
            s.view(torch.uint8).fill_(123)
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
    assert not any(b.resident for b in sw.blocks)
    assert got["lm_head.weight"].data_ptr() == model.lm_head.weight.data_ptr()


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


def test_densify_refused_under_offload(swapped):
    model, sw, want = swapped
    before = dict(model.named_parameters())
    with pytest.raises(ValueError, match = "offload_layers"):
        gp.densify_gguf_packed_model(model, torch.bfloat16)
    assert dict(model.named_parameters()).keys() == before.keys()
    assert all(p is before[k] for k, p in model.named_parameters())
    assert sw.fetches == 0
