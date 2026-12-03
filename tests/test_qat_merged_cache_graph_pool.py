# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""No merged QAT-LoRA weight cache entry (and no NVFP4 flashinfer operand entry) is made during a cudagraph tree
warmup: block CUDA graphs warm up on the tree's stream, which allocates into the tree's private pool, and a cached
copy left there fails the step. CPU tests fake the tree manager; the CUDA test runs a real tree."""

import types

import pytest
import torch

from unsloth.kernels import dequant_cache as dc

TREE_STREAM = 0x7E5


def _fake_tree(
    monkeypatch,
    current_stream,
    manager = True,
):
    import torch._inductor.cudagraph_trees as trees

    tree = types.SimpleNamespace(stream = types.SimpleNamespace(cuda_stream = TREE_STREAM))
    monkeypatch.setattr(
        trees,
        "get_manager",
        lambda device_index, create_if_none_exists = True: tree if manager else None,
    )
    monkeypatch.setattr(dc, "_raw_stream", lambda index: current_stream)


@pytest.fixture
def armed(monkeypatch):
    from unsloth.models import _qat_lora_merged as qlm

    print("unsloth from", qlm.__file__)
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "1")  # cache from the first call, no memory limit
    monkeypatch.setitem(qlm._CACHE_STATE, "off", False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return qlm


_CUDA_W = types.SimpleNamespace(device = torch.device("cuda", 0))


def test_no_merged_weight_cache_on_the_cudagraph_tree_stream(monkeypatch, armed):
    _fake_tree(monkeypatch, TREE_STREAM)
    assert armed._cache_usable(_CUDA_W) is False


def test_other_streams_still_cache(monkeypatch, armed):
    _fake_tree(monkeypatch, TREE_STREAM + 1)
    assert armed._cache_usable(_CUDA_W) is True


def test_no_tree_manager_caches(monkeypatch, armed):
    _fake_tree(monkeypatch, TREE_STREAM, manager = False)
    assert armed._cache_usable(_CUDA_W) is True


def test_no_flashinfer_operand_entry_during_a_tree_warmup(monkeypatch):
    from unsloth.kernels import nvfp4

    monkeypatch.setattr(nvfp4, "_FLASHINFER_CACHE", {})
    monkeypatch.setattr(nvfp4, "_on_graph_tree_stream", lambda index: True, raising = False)
    scale = torch.zeros(128, 8, dtype = torch.float8_e4m3fn)
    packed = torch.zeros(128, 64, dtype = torch.uint8)
    gs = torch.ones(1)
    # A CPU stand-in for a CUDA scale: the tree check sits behind is_cuda.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.Tensor, "get_device", lambda self: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert nvfp4._flashinfer_operands(packed, scale, gs) is None
    assert nvfp4._FLASHINFER_CACHE == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
def test_a_real_tree_warmup_of_the_merged_op_leaves_the_pool_clean(monkeypatch):
    """The opaque merged-weight op inside a reduce-overhead region after the cache is armed: warmup, capture and
    replays run, and nothing is cached while the tree warms up."""
    from unsloth.models import _qat_lora_merged as qlm

    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "1")
    monkeypatch.setitem(qlm._CACHE_STATE, "off", False)
    qlm.clear_merged_weight_cache()
    W = torch.randn(256, 256, device = "cuda", dtype = torch.bfloat16)
    A = torch.randn(8, 256, device = "cuda", dtype = torch.bfloat16) * 0.1
    B = torch.randn(256, 8, device = "cuda", dtype = torch.bfloat16) * 0.1

    def f(x):
        return x @ qlm._merged_weight_op(W, A, B, 2.0).t()

    g = torch.compile(f, mode = "reduce-overhead")
    x = torch.randn(4, 256, device = "cuda", dtype = torch.bfloat16)
    want = f(x)  # eager: stores the entry outside any tree
    qlm.clear_merged_weight_cache()
    stores = qlm._CACHE_STATE["stores"]
    for _ in range(4):
        out = g(x)
        torch.cuda.synchronize()
    assert torch.equal(out, want)
    assert qlm._CACHE_STATE["stores"] == stores, "a cache entry was made inside the cudagraph tree"
    assert len(qlm._CACHE) == 0
