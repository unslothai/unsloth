# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The dequant cache must not admit a weight while a cudagraph tree warms up a function: the warmup runs on the
tree's own stream with every allocation of the thread in the tree's private pool, and a cached copy left there is
not an output of the graph, so torch fails the step ("Detected N tensor(s) in the cudagraph pool not tracked as
outputs"). Block CUDA graphs in auto mode turn on after the first optimizer step, when the cache already has a
budget, so default NF4 QLoRA training hit this. CPU tests fake the tree manager; the CUDA test runs a real tree."""

import inspect
import types

import pytest
import torch
from unsloth.kernels import dequant_cache as dc

GiB = 2**30
TREE_STREAM = 0x7E5


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    print("dequant_cache imported from", dc.__file__)
    monkeypatch.setattr(dc, "_MODE", "auto")
    monkeypatch.setattr(dc, "_DISABLED", False)
    monkeypatch.setattr(dc, "_auto_allowed", lambda: True)
    monkeypatch.setattr(dc, "_ACTIVE", 1, raising = False)
    monkeypatch.setattr(dc, "_foreign_bytes", lambda index: 0, raising = False)
    for name in ("_TRANSIENT", "_SEEN", "_CALLS", "_ROWS_SEEN", "_ROWS_NEW", "_CHECKED"):
        getattr(dc, name).clear()
    dc.clear_dequant_cache()
    dc.STATS.clear()
    yield
    dc.clear_dequant_cache()
    for name in ("_TRANSIENT", "_SEEN", "_ROWS_SEEN", "_ROWS_NEW", "_CHECKED"):
        getattr(dc, name).clear()


def _budget(
    monkeypatch,
    index,
    usable = 8 * GiB,
):
    stats = {"allocated_bytes.all.current": GiB, "allocated_bytes.all.peak": GiB}
    monkeypatch.setattr(dc, "_usable", lambda i: (usable, 16 * GiB, stats))
    dc._BUDGET[index] = usable
    dc._ROWS_SEEN[index] = 1 << 20


def _fake_tree(monkeypatch, current_stream):
    import torch._inductor.cudagraph_trees as trees

    manager = types.SimpleNamespace(stream = types.SimpleNamespace(cuda_stream = TREE_STREAM))
    monkeypatch.setattr(
        trees,
        "get_manager",
        lambda device_index, create_if_none_exists = True: manager,
    )
    monkeypatch.setattr(dc, "_raw_stream", lambda index: current_stream)


def _lookup_once(n = 64):
    W = torch.zeros(n, 1, dtype = torch.uint8)
    absmax = torch.ones(4)
    calls = []

    def decode(fresh):
        calls.append(fresh)
        return torch.full((8, 2 * n // 8), 1.0, dtype = torch.bfloat16)

    out = dc._lookup(W, absmax, decode, torch.bfloat16, rows = 4)
    return W, absmax, out, calls


def test_no_admission_on_the_cudagraph_tree_stream(monkeypatch):
    _fake_tree(monkeypatch, TREE_STREAM)
    _budget(monkeypatch, None)
    W, absmax, out, calls = _lookup_once()
    assert calls == [False], calls  # decoded, not admitted
    assert dc.cached_count() == 0
    assert dc.STATS["admits"] == 0 and dc.STATS["graph_pool"] == 1, dict(dc.STATS)


def test_other_streams_still_admit_and_hit(monkeypatch):
    _fake_tree(monkeypatch, TREE_STREAM + 1)
    _budget(monkeypatch, None)
    W, absmax, out, calls = _lookup_once()
    assert calls == [True] and dc.cached_count() == 1
    dense = dc._lookup(
        W, absmax, lambda fresh: pytest.fail("decoded on a hit"), torch.bfloat16, rows = 4
    )
    assert dense is out and dc.STATS["hits"] == 1 and dc.STATS["graph_pool"] == 0, dict(dc.STATS)


def test_no_tree_manager_admits(monkeypatch):
    import torch._inductor.cudagraph_trees as trees

    monkeypatch.setattr(trees, "get_manager", lambda device_index, create_if_none_exists = True: None)
    monkeypatch.setattr(dc, "_raw_stream", lambda index: TREE_STREAM)
    _budget(monkeypatch, None)
    _, _, _, calls = _lookup_once()
    assert calls == [True] and dc.cached_count() == 1


def test_torch_tree_contract():
    """What the check relies on: a per-device manager lookup that does not create one, the manager's own stream,
    and warmup allocating into the pool on that stream."""
    import torch._inductor.cudagraph_trees as trees

    assert "create_if_none_exists" in inspect.signature(trees.get_manager).parameters
    assert "self.stream" in inspect.getsource(trees.CUDAGraphTreeManager.__init__)
    assert "self.stream" in inspect.getsource(trees.CUDAWarmupNode.run)
    pool = inspect.getsource(trees._use_cuda_memory_pool_manager)
    assert "torch.cuda.stream(stream)" in pool and "AllocateCurrent" in pool


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
def test_traced_nf4_op_under_a_real_cudagraph_tree(monkeypatch):
    """unsloth::nf4_cached_matmul inside a cudagraph-tree compiled function, with a cache budget from the start
    (what block CUDA graphs auto meet after the first optimizer step): warmup, record and replay must run, outputs
    must equal eager, and the cache must still admit and hit eagerly afterwards."""
    bnb_functional = pytest.importorskip("bitsandbytes.functional")
    from unsloth.kernels import utils as kernel_utils

    if not (dc._HAS_OPS and getattr(kernel_utils, "_USE_NF4_KERNELS", False)):
        pytest.skip("traced NF4 op route unavailable")
    torch.manual_seed(0)
    dense = torch.randn(256, 128, device = "cuda", dtype = torch.bfloat16)
    packed, quant_state = bnb_functional.quantize_4bit(
        dense, quant_type = "nf4", compress_statistics = True
    )
    X = torch.randn(8, 128, device = "cuda", dtype = torch.bfloat16)
    index = X.device.index
    _budget(monkeypatch, index)

    def forward(x):
        return dc.nf4_matmul(x, packed, quant_state) * 2

    with torch.no_grad():
        dc._DISABLED = True
        eager = forward(X).clone()
        dc._DISABLED = False
        torch._dynamo.reset()
        compiled = torch.compile(forward, fullgraph = True, options = {"triton.cudagraphs": True})
        outs = [compiled(X).clone() for _ in range(4)]  # warmup, record, replays
        torch.cuda.synchronize()
        for out in outs:
            assert torch.equal(out, eager)
        assert dc.STATS["graph_pool"] >= 1 and dc.STATS["admits"] == 0, dict(dc.STATS)
        # Eager calls on the default stream still use the cache.
        first = forward(X)
        second = forward(X)
        assert torch.equal(first, eager) and torch.equal(second, eager)
        assert dc.STATS["admits"] == 1 and dc.STATS["hits"] >= 1, dict(dc.STATS)
    torch._dynamo.reset()
