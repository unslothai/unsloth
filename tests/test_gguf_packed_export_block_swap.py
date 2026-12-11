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


# ----------------------------------------------------------------------------------------------------------
# Disk-backed / compressed layers through BlockSwap's own state_dict hook: each layer is read once, by the
# resident fetch, not also by an up-front state_dict() that holds every layer's host copy through the export.
# ----------------------------------------------------------------------------------------------------------


class _Renamed(nn.Module):
    """A child whose own state_dict hook writes its weight under another key (like packed expert blocks)."""

    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = nn.Parameter(
            torch.randn(_H, _H, generator = g).to(torch.bfloat16), requires_grad = False
        )

        def rename(module, state_dict, prefix, local_metadata):
            state_dict[prefix + "w_blocks"] = state_dict.pop(prefix + "w")

        self._register_state_dict_hook(rename)


class _DiskLayer(_Layer):
    def __init__(self, seed):
        super().__init__(seed)
        self.norm_alias = self.norm  # a tied alias: one weight under two keys
        self.renamed = _Renamed(seed + 300)


class _DiskModel(_Model):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_DiskLayer(10 * i) for i in range(_LAYERS)])


class _DiskBlock:
    """BlockSwap's block on the disk tier, on the CPU: every host read (state_dict's host_views, the fetch)
    counts as one read of the layer from disk."""

    def __init__(self, layer, counter):
        self.params = list(dict.fromkeys(layer.parameters()))
        self.index = {id(p): k for k, p in enumerate(self.params)}
        self.saved = [p.data.clone() for p in self.params]
        self.sig = tuple((tuple(p.shape), p.dtype, "cpu", 0) for p in self.params)
        self.empties = [torch.empty(0, dtype = p.dtype) for p in self.params]
        self.host, self.disk, self.counter = None, object(), counter
        self.resident = True
        self.slot = [torch.empty_like(h) for h in self.saved]

    def compressed(self):
        return False

    def host_views(self, target = "cpu"):
        self.counter["host_views"] += 1
        self.counter["bytes"] += sum(t.numel() * t.element_size() for t in self.saved)
        return [t.clone() for t in self.saved]

    def wait(self):
        pass

    def fetch(self):
        self.counter["fetch"] += 1
        self.counter["bytes"] += sum(t.numel() * t.element_size() for t in self.saved)
        for p, s, h in zip(self.params, self.slot, self.saved):
            s.copy_(h)
            p.data = s
        self.resident = True

    def evict(self):
        for p, e in zip(self.params, self.empties):
            p.data = e
        for s in self.slot:
            s.view(torch.uint8).fill_(123)
        self.resident = False


def _disk_swap(layers, counter):
    class Swap(block_swap.BlockSwap):
        def _fetch(
            self,
            block,
            steal = False,
        ):
            if not block.resident:
                block.fetch()

        def _release(self, block):
            block.evict()

    sw = Swap.__new__(Swap)
    sw.blocks = [_DiskBlock(layer, counter) for layer in layers]
    sw.handles = []
    for i, layer in enumerate(layers):
        layer._register_state_dict_hook(sw._state_dict(i))
    for b in sw.blocks:
        b.evict()
    return sw


@pytest.fixture
def on_disk():
    if not hasattr(block_swap, "deferred_swapped_state_dict"):
        pytest.skip(reason = "unsloth_zoo without deferred_swapped_state_dict")
    torch.manual_seed(0)
    model = _DiskModel()
    want = dict(gp._base_state_items(model, torch.bfloat16))
    want = {k: v.clone() for k, v in want.items()}
    counter = {"host_views": 0, "fetch": 0, "bytes": 0}
    sw = _disk_swap(model.layers, counter)
    block_swap._LIVE_SWAPS.add(sw)
    try:
        yield model, sw, want, counter
    finally:
        block_swap._LIVE_SWAPS.discard(sw)
        block_swap._ADAPTER_SAVE.deferred = None


def _layer_bytes(sw):
    return sum(t.numel() * t.element_size() for t in sw.blocks[0].saved)


def test_disk_layers_are_read_once_by_the_dense_export(on_disk):
    model, sw, want, counter = on_disk
    assert {"layers.0.norm_alias.weight", "layers.0.renamed.w_blocks"} <= set(want)
    got = dict(gp._base_state_items(model, torch.bfloat16))
    _same(got, want)
    # Reads N, not 2N: no host_views() read up front, one fetch per disk layer.
    assert counter == {
        "host_views": 0,
        "fetch": _LAYERS,
        "bytes": _LAYERS * _layer_bytes(sw),
    }, counter
    assert not any(b.resident for b in sw.blocks)
    assert getattr(block_swap._ADAPTER_SAVE, "deferred", None) is None


def test_disk_layers_hold_no_host_copy_before_the_first_tensor(on_disk):
    model, sw, want, counter = on_disk
    items = gp._base_state_items(model, torch.bfloat16)
    name, value = next(items)
    # Only the first layer was read (by its fetch), not every layer's host copy.
    assert counter["host_views"] == 0 and counter["fetch"] == 1, counter
    items.close()
    assert not any(b.resident for b in sw.blocks)


def test_disk_layers_dense_base_shards_are_identical(on_disk, tmp_path):
    import json
    from safetensors.torch import load_file

    model, sw, want, counter = on_disk
    gp.write_gguf_dense_base(model, tmp_path, max_shard_bytes = 3 * _H * _H)
    index = json.load(open(tmp_path / "model.safetensors.index.json"))
    got = {}
    for name in sorted(set(index["weight_map"].values())):
        shard = load_file(os.path.join(tmp_path, name))
        assert all(index["weight_map"][k] == name for k in shard)
        got.update(shard)
    _same(got, want)
    for key, value in want.items():
        assert got[key].dtype == value.dtype and torch.equal(
            got[key].view(torch.uint8), value.contiguous().view(torch.uint8)
        ), key
    assert counter["host_views"] == 0 and counter["fetch"] == _LAYERS, counter
    assert not any(b.resident for b in sw.blocks)


def test_failed_shard_write_releases_the_layers_and_the_deferred_scope(
    on_disk, tmp_path, monkeypatch
):
    import safetensors.torch as st

    model, sw, want, counter = on_disk
    real, calls = st.save_file, [0]

    def failing(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise OSError("disk full")
        return real(*args, **kwargs)

    monkeypatch.setattr(st, "save_file", failing)
    with pytest.raises(OSError, match = "disk full"):
        gp.write_gguf_dense_base(model, tmp_path, max_shard_bytes = 3 * _H * _H)
    assert not any(b.resident for b in sw.blocks)
    assert getattr(block_swap._ADAPTER_SAVE, "deferred", None) is None
    assert counter["host_views"] == 0 and counter["fetch"] < _LAYERS + 1, counter
    # A plain state_dict() afterwards is the usual eager host copy, not stand-ins.
    sd = model.state_dict()
    assert all(not v.is_meta for v in sd.values())
    assert torch.equal(sd["layers.1.renamed.w_blocks"], want["layers.1.renamed.w_blocks"])
    monkeypatch.setattr(st, "save_file", real)
    counter.update(host_views = 0, fetch = 0, bytes = 0)
    got = dict(gp._base_state_items(model, torch.bfloat16))
    _same(got, want)
    assert counter["host_views"] == 0 and counter["fetch"] == _LAYERS, counter
