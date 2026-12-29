# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One moment without free memory must not switch a decode graph or packed attention off for the session."""

import contextlib
import gc
import types
import weakref

import pytest

import unsloth  # noqa: F401  (must precede transformers)
import torch

pytest.importorskip("triton")

import unsloth.kernels.decode_attention as D
import unsloth.kernels.utils as U
import unsloth.models._decode_graphs as G
import unsloth.optimizers.muon as M
import unsloth.utils.attention_dispatch as A
import unsloth.utils.hf_packed_attention as H
from tests.test_decode_host_reads import _generate, _model
from tests.test_decode_padded_rollouts import _batch, graphs  # noqa: F401

KEY = (0, torch.bfloat16, 64, 8, 2, None)
CAPTURE = G._capture


# The second is what a card without a free byte gives: torch.AcceleratorError in torch 2.8 and later.
_ERRORS = [
    (torch.cuda.OutOfMemoryError, "CUDA out of memory. Tried to allocate 2.00 MiB"),
    (getattr(torch, "AcceleratorError", RuntimeError), "CUDA error: out of memory"),
]


@pytest.fixture(params = _ERRORS, ids = ["allocator", "driver"], autouse = True)
def error(request):
    global _error
    _error = request.param
    return request.param


def _raise():
    kind, message = _error
    try:
        raise kind(message)
    except TypeError:  # AcceleratorError wants an error code in some versions
        raise RuntimeError(message) from None


def _oom(*args, **kwargs):
    _raise()


def _fail():
    raise RuntimeError("simulated")


def _calls(model, batch, n):
    return [_generate(model, 20, **batch) for _ in range(n)]


def test_the_padded_graph_comes_back_after_an_oom(graphs, monkeypatch):  # noqa: F811
    model, _ = _model("qwen3", monkeypatch)
    batch = _batch(0, 4, 2)
    monkeypatch.setattr(G, "ENABLED", False)
    eager = _generate(model, 20, **batch)
    monkeypatch.setattr(G, "ENABLED", True)
    attend = D.decode_attention
    monkeypatch.setattr(D, "decode_attention", _oom)
    assert torch.equal(_generate(model, 20, **batch), eager)
    assert graphs.captured == [
        (3, False)
    ], graphs.captured  # this answer goes on with the other graph
    monkeypatch.setattr(D, "decode_attention", attend)
    assert all(torch.equal(out, eager) for out in _calls(model, batch, 3))
    stats = G.stats(model)
    assert stats["padded_off"] is None and stats["disabled"] is None, stats
    assert (
        graphs.captured[-1] == (3, True) and graphs.captured.count((3, True)) == 1
    ), graphs.captured


@pytest.mark.parametrize("pads", [(0, 4, 2), (0, 0)])
def test_the_plain_graph_comes_back_after_an_oom(pads, graphs, monkeypatch):  # noqa: F811
    model, _ = _model("qwen3", monkeypatch)
    batch = _batch(*pads)
    monkeypatch.setattr(G, "PADDED_GRAPH", False)
    monkeypatch.setattr(G, "ENABLED", False)
    eager = _generate(model, 20, **batch)
    monkeypatch.setattr(G, "ENABLED", True)
    capture = G._capture
    monkeypatch.setattr(G, "_capture", _oom)
    assert torch.equal(_generate(model, 20, **batch), eager)
    monkeypatch.setattr(G, "_capture", capture)
    assert all(torch.equal(out, eager) for out in _calls(model, batch, 3))
    assert G.stats(model)["disabled"] is None
    assert graphs.captured == [(len(pads), False)], graphs.captured


def test_a_card_that_stays_full_pays_for_few_tries(graphs, monkeypatch):  # noqa: F811
    model, _ = _model("qwen3", monkeypatch)
    monkeypatch.setattr(G, "ENABLED", True)
    monkeypatch.setattr(G, "PADDED_GRAPH", False)
    tries = []
    monkeypatch.setattr(G, "_capture", lambda *args: (tries.append(1), _oom()))
    _calls(model, _batch(0, 4, 2), 40)
    assert len(tries) == 6, len(tries)  # calls 1, 2, 4, 8, 16 and 32


def _full_card(probe, monkeypatch):
    monkeypatch.setattr(A, "_NO_MEMORY", {})
    monkeypatch.setattr(U, "_OPTIMIZER_STEPS", 0)
    asked = []

    def oom(*args, **kwargs):
        asked.append(U._OPTIMIZER_STEPS)
        _raise()

    if probe == "_varlen_in_graph_eager":
        monkeypatch.setattr(H, "_VARLEN_IN_GRAPH", {})
        monkeypatch.setattr(H, "_torch_varlen", oom)
        return H._varlen_in_graph_eager, KEY, H._VARLEN_IN_GRAPH, asked
    if probe == "_packed_efficient_ok_eager":
        monkeypatch.setenv(A._PACKED_EFFICIENT_ENV, "1")
        monkeypatch.setattr(A, "_EFFICIENT_OPS", object())
        monkeypatch.setattr(A, "_efficient_block_varlen", oom)
        monkeypatch.setattr(torch, "tensor", oom)
    monkeypatch.setattr(torch.cuda, "get_device_capability", oom)
    monkeypatch.setattr(torch, "Generator", oom)
    cache = {
        "_packed_varlen_ok_eager": "_PACKED_VARLEN_OK",
        "_packed_static_ok_eager": "_PACKED_STATIC_OK",
        "_packed_efficient_ok_eager": "_PACKED_EFFICIENT_OK",
    }[probe]
    monkeypatch.setattr(A, cache, {})
    key = KEY[:5] if probe == "_packed_efficient_ok_eager" else KEY
    return getattr(A, probe), key, getattr(A, cache), asked


PROBES = [
    "_packed_varlen_ok_eager",
    "_packed_static_ok_eager",
    "_packed_efficient_ok_eager",
    "_varlen_in_graph_eager",
]


@pytest.mark.parametrize("probe", PROBES)
def test_a_full_card_is_asked_in_few_steps_and_once_in_each(probe, monkeypatch):
    ask, key, cache, asked = _full_card(probe, monkeypatch)
    for step in range(200):
        monkeypatch.setattr(U, "_OPTIMIZER_STEPS", step)
        assert not any(ask(*key) for _ in range(8))  # 4 layers, forward and recompute
    assert asked == [0, 1, 3, 7, 15, 31, 63, 127, 191] and cache == {}, asked


def test_varlen_in_a_graph_is_asked_again_after_an_oom(monkeypatch):
    ask, key, cache, asked = _full_card("_varlen_in_graph_eager", monkeypatch)
    assert ask(*key) is False
    monkeypatch.setattr(H, "_varlen_in_graph_probe", lambda *args: True)
    assert ask(*key) is False  # the recompute of this step goes the way its forward went
    monkeypatch.setattr(U, "_OPTIMIZER_STEPS", 1)
    assert ask(*key) is True and list(cache.values()) == [True]
    monkeypatch.setattr(H, "_VARLEN_IN_GRAPH", {})
    monkeypatch.setattr(H, "_varlen_in_graph_probe", lambda *args: False)
    assert ask(*key) is False and list(H._VARLEN_IN_GRAPH.values()) == [False]


class _Cuda(torch.Tensor):
    is_cuda = True


@pytest.mark.parametrize("full", [0, 2])
def test_a_chain_of_compiled_layers_takes_flash_again(full, monkeypatch):
    from torch._dynamo.testing import CompileCounter

    heads, dim, steps, lengths = 4, 8, 12, [3, 5]
    total = sum(lengths)
    monkeypatch.setattr(A, "_NO_MEMORY", {})
    monkeypatch.setattr(U, "_OPTIMIZER_STEPS", 0)
    monkeypatch.setattr(H, "_VARLEN_IN_GRAPH", {})
    monkeypatch.setattr(H, "_BLOCK_PREP", {})
    monkeypatch.setattr(H, "_torch_varlen", lambda device: True)
    monkeypatch.setattr(H, "_sdpa_policy_requested", lambda *args: False)
    monkeypatch.setattr(H, "_static_window", lambda *args: None)
    monkeypatch.setattr(H, "_leaves_block", lambda *args: False)
    asked, ways = [], []

    def probe(*args):
        asked.append(U._OPTIMIZER_STEPS)
        return None if len(asked) <= full else True

    def stock(module, q, k, v, mask, **kwargs):
        return q.transpose(1, 2) * 0.5, None

    monkeypatch.setattr(H, "_varlen_in_graph_probe", probe)
    before = H._ORIG_SDPA[0]
    H._ORIG_SDPA[0] = stock
    monkeypatch.setattr(H, "_flash_varlen", lambda q, k, v, *args: q.transpose(1, 2) * 2.0)
    # The call that leaves the block: only the way out of the graph matters here.
    monkeypatch.setattr(
        H, "_sdpa_packed_varlen_eager",
        torch.compiler.disable(lambda module, q, *args, **kwargs: (q.transpose(1, 2) * 3.0, None)),
    )  # fmt: skip
    config = types.SimpleNamespace(
        _attn_implementation = "sdpa", num_attention_heads = heads, num_key_value_heads = heads
    )

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config, self.head_dim, self.is_causal = config, dim, True

    layers = [torch.nn.Module() for _ in range(4)]
    for layer in layers:
        layer.self_attn = Attention()
    counter = CompileCounter()

    @torch.compile(backend = counter)
    def block(q, mask, lengths, varlen):
        kwargs = {"packed_seq_lengths": lengths, H.BLOCK_VARLEN_KWARG: varlen}
        return H._sdpa_packed_varlen(layers[0].self_attn, q, q, q, mask, **kwargs)[0]

    try:
        torch._dynamo.reset()
        for step in range(steps):
            monkeypatch.setattr(U, "_OPTIMIZER_STEPS", step)
            packed = torch.tensor(lengths, dtype = torch.int32)
            mask = torch.block_diag(*[torch.ones(n, n).tril() for n in lengths]).bool()[None, None]
            hidden = torch.ones(1, total, heads * dim, dtype = torch.bfloat16).as_subclass(_Cuda)
            for layer in layers:
                varlen = H.block_varlen_kwargs(
                    layer, hidden, {"packed_seq_lengths": packed, "attention_mask": mask}
                )
                out = block(
                    torch.ones(1, heads, total, dim, dtype = torch.bfloat16), mask, packed, varlen
                )
                ways.append(float(out.flatten()[0]))
    finally:
        H._ORIG_SDPA[0] = before
        torch._dynamo.reset()
    slow = {0: 0, 2: 3}[full]  # out of memory in steps 0 and 1, asked again in step 3
    assert ways == [3.0] * (4 * slow) + [2.0] * (4 * (steps - slow)), ways
    assert asked == ([0, 1, 3] if full else [0]), asked
    assert counter.frame_count <= (3 if full else 1), counter.frame_count


@pytest.mark.parametrize("memory", [True, False])
def test_muon_fused_update_comes_back_after_an_oom(memory, monkeypatch):
    calls, full, broken = [], [True], []

    def apply_(p, out, keep, alpha):
        calls.append(step)
        if full[0] and calls.count(step) == 2:
            _raise() if memory else _fail()
        p.mul_(1.0 if keep is None else keep).add_(out, alpha = alpha)

    monkeypatch.setattr(M, "_FUSED_APPLY_BROKEN", broken)
    monkeypatch.setattr(M, "_FUSED_APPLY_WAIT", [0, 0])
    monkeypatch.setattr(M, "_FUSED_APPLY_MIN_NUMEL", 1)
    monkeypatch.setattr(M, "_capturing", lambda device: False)
    monkeypatch.setattr(M, "_apply_kernel", lambda: types.SimpleNamespace(apply_ = apply_))
    ok = M._fused_apply_ok
    step = 0

    def run(fused):
        nonlocal step
        monkeypatch.setattr(
            M,
            "_fused_apply_ok",
            lambda device, targets: fused and ok(torch.device("cuda"), targets),
        )
        generator = torch.Generator().manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(32, 16, generator = generator)) for _ in range(3)]
        optimizer = M.UnslothMuon([{"params": params, "use_muon": True}], lr = 1e-2)
        for step in range(1, 41):
            full[0] = step <= 20
            for p in params:
                p.grad = torch.randn(p.shape, generator = generator)
            optimizer.step()
        return params

    for want, got in zip(run(False), run(True)):
        torch.testing.assert_close(got, want)
    # Two calls in a step that fails, three in each step after the last wait.
    failed = [1, 1, 2, 2, 4, 4, 8, 8, 16, 16]
    back = [n for n in range(32, 41) for _ in range(3)]
    assert calls == (failed + back if memory else [1, 1]), calls
    assert len(broken) == (not memory)


def test_a_failed_recording_leaves_nothing_behind(graphs, monkeypatch):  # noqa: F811
    """The real _capture() on stand-ins for CUDA graphs: 20 failures in a row keep no graph, pool or buffer."""
    live, resets, segments = weakref.WeakSet(), [], []

    class Graph:
        def __init__(self):
            live.add(self)

        def capture_begin(self, **kwargs):
            segments.append(1)
            self.memory = torch.zeros(1 << 16)
            if len(segments) % 2 == 0:
                _raise()

        def capture_end(self):
            pass

    stream = types.SimpleNamespace(
        device = types.SimpleNamespace(index = 0),
        wait_stream = lambda other: None,
        synchronize = lambda: None,
    )
    model, _ = _model("qwen3", monkeypatch)
    monkeypatch.setattr(G, "ENABLED", True)
    monkeypatch.setattr(G, "PADDED_GRAPH", False)
    monkeypatch.setattr(G, "_capture", CAPTURE)
    monkeypatch.setattr(
        G, "capture_stream", lambda claim, device = None: (live.add(claim), stream)[1]
    )
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, 1))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device = None: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(G, "_reset_rng_capture_flag", lambda device: resets.append(len(live)))

    def tensors():
        return sum(
            t.untyped_storage().nbytes()
            for t in gc.get_objects()
            if type(t) in (torch.Tensor, torch.nn.Parameter)
        )

    batch, sizes = _batch(0, 4, 2), []
    gc.collect()
    gc.disable()
    try:
        for _ in range(21):
            G._state(model).no_memory.clear()  # without the waits, every call tries
            _generate(model, 20, **batch)
            sizes.append(tensors())
    finally:
        gc.enable()
    state = G._state(model)
    assert len(resets) == 21 and set(resets) == {0}, resets  # freed before the reset needs memory
    assert not live and not state.graphs and state.pool is None
    assert sizes[-1] == sizes[0], sizes
