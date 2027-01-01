# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import types

import pytest
import torch

from unsloth.models import _block_compile as B
from unsloth.models import _gdn_op

bf16, fp32 = torch.bfloat16, torch.float32


class _Cuda(torch.Tensor):
    device = property(lambda self: torch.device("cuda", 0))


@contextlib.contextmanager
def _autocast(dtype, enabled = True):
    """torch.autocast("cuda") switches itself off on a host without a card."""
    before = torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")
    torch.set_autocast_enabled("cuda", enabled)
    torch.set_autocast_dtype("cuda", dtype)
    try:
        yield
    finally:
        torch.set_autocast_enabled("cuda", before[0])
        torch.set_autocast_dtype("cuda", before[1])


def _inputs(dtype = fp32):
    make = lambda *shape: torch.randn(*shape, dtype = dtype).as_subclass(_Cuda)
    return (
        make(1, 6, 2, 4),
        make(1, 6, 2, 4),
        make(1, 6, 2, 4),
        make(1, 6, 2).float(),
        make(1, 6, 2),
    )


@pytest.fixture
def run(monkeypatch):
    seen = []

    def op(
        q,
        k,
        v,
        g,
        beta,
        scale,
        cu_seqlens = None,
    ):
        seen.append(("op", tuple(t.dtype for t in (q, k, v, g, beta))))
        return (v * 2,)

    def kernel(q, k, v, g, beta, **kwargs):
        seen.append(("kernel", tuple(t.dtype for t in (q, k, v, g, beta))))
        return v * 2, None

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        torch.ops, "unsloth", types.SimpleNamespace(qwen3_5_gdn_chunk_v2 = op), raising = False
    )
    for name, value in (("_GDN_OP", True), ("_GDN_DENSE", True), ("_GDN_VARLEN", True)):
        monkeypatch.setattr(B, name, [value])
    monkeypatch.setattr(B, "_GDN_FP32_FAULTS", [frozenset()])
    monkeypatch.setattr(B, "_GDN_NO_BF16", [frozenset()])
    monkeypatch.setattr(B, "_count_at_trace", lambda fn: None)
    adapter = B._gdn_chunk_adapter(kernel)

    def call(*args, **kwargs):
        q, k, v, g, beta = args
        return adapter(q, k, v, g = g, beta = beta, use_qk_l2norm_in_kernel = True, **kwargs)[0]

    call.seen = seen
    return call


LOWERED, EXACT = (bf16, bf16, bf16, fp32, bf16), (fp32,) * 5


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("faults", [False, True])
def test_float32_inputs_take_the_bf16_op_under_bf16_autocast(run, monkeypatch, packed, faults):
    monkeypatch.setattr(B, "_GDN_FP32_FAULTS", [frozenset({0} if faults else ())])
    q, k, v, g, beta = _inputs()
    v.requires_grad_()
    with _autocast(bf16):
        out = run(q, k, v, g, beta, cu_seqlens = torch.tensor([0, 3, 6]) if packed else None)
    assert run.seen == [("op", LOWERED)]
    assert out.dtype == fp32
    out.sum().backward()
    assert v.grad.dtype == fp32


def test_other_calls_stay_as_they_are(run, monkeypatch):
    run(*_inputs())
    with _autocast(torch.float16):
        run(*_inputs())
    with _autocast(bf16, enabled = False):
        run(*_inputs())
    assert run.seen == [("op", EXACT)] * 3
    with _autocast(bf16):
        assert run(*_inputs(bf16)).dtype == bf16
        assert run.seen[-1] == ("op", LOWERED)
        run(*_inputs(), output_final_state = True)
        assert run.seen[-1] == ("kernel", EXACT), "the kernel's own wrapper decides"
        monkeypatch.setattr(B, "_GDN_AUTOCAST", [False])
        run(*_inputs())
        assert run.seen[-1] == ("op", EXACT), "UNSLOTH_GDN_AUTOCAST=0"


@pytest.fixture
def trace(monkeypatch):
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    from torch._subclasses.fake_tensor import FakeTensorMode

    assert _gdn_op._gdn_chunk is not None
    for name in ("_GDN_OP", "_GDN_DENSE", "_GDN_VARLEN"):
        monkeypatch.setattr(B, name, [True])
    monkeypatch.setattr(B, "_GDN_FP32_FAULTS", [frozenset()])
    monkeypatch.setattr(B, "_GDN_NO_BF16", [frozenset()])
    adapter = B._gdn_chunk_adapter(lambda q, k, v, g = None, beta = None, **kwargs: (v, None))
    graphs = []

    def block(x, g, beta, cu_seqlens):
        for _ in range(3):
            q = x.view(1, 6, 2, 4)
            out = adapter(
                q,
                q + 1,
                q * 2,
                g = g,
                beta = beta,
                use_qk_l2norm_in_kernel = True,
                cu_seqlens = cu_seqlens,
            )[0]
            x = x + out.flatten(2)
        return x

    def backend(module, example_inputs):
        graphs.append(module)
        return module

    torch._dynamo.reset()
    compiled = torch.compile(block, backend = backend, fullgraph = True)

    def call(dtype, packed = False):
        with FakeTensorMode():
            x = torch.empty(1, 6, 8, dtype = dtype, device = "cuda:0")
            g = torch.empty(1, 6, 2, device = "cuda:0")
            # Not a slice of x: a CPU build of torch cannot copy a fake CUDA tensor.
            beta = torch.empty(1, 6, 2, dtype = dtype, device = "cuda:0")
            cu = torch.empty(3, dtype = torch.int32, device = "cuda:0") if packed else None
            assert compiled(x, g, beta, cu).dtype == dtype
        ops = [n for n in graphs[-1].graph.nodes if "qwen3_5_gdn_chunk_v2" in str(n.target)]
        dtypes = [tuple(a.meta["example_value"].dtype for a in n.args[:5]) for n in ops]
        guards = "".join(str(e.guard_manager) for e in _debug_get_cache_entry_list(block.__code__))
        return dtypes, guards

    call.graphs = graphs
    yield call
    torch._dynamo.reset()


@pytest.mark.parametrize("packed", [False, True])
def test_every_layer_of_a_compiled_chain_is_lowered(trace, packed):
    for _ in range(2):
        with _autocast(bf16):
            assert trace(fp32, packed)[0] == [LOWERED] * 3
    assert len(trace.graphs) == 1
    assert trace(fp32, packed)[0] == [EXACT] * 3, "the graph is guarded on autocast"
    with _autocast(bf16):
        trace(fp32, packed)
    trace(fp32, packed)
    assert len(trace.graphs) == 2


def _spoof_rocm(monkeypatch, zoo, *archs):
    from unsloth_zoo.temporary_patches import fla_vendor

    def properties(index):
        if archs[index] is None:
            raise RuntimeError("unreadable card")
        return types.SimpleNamespace(gcnArchName = archs[index])

    monkeypatch.setattr(B, "is_rocm_torch", lambda module: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(archs))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    if zoo is None:
        monkeypatch.delattr(fla_vendor, "_rocm_cards_without_bf16", raising = False)
    else:
        monkeypatch.setattr(fla_vendor, "_rocm_cards_without_bf16", lambda: zoo, raising = False)


@pytest.mark.parametrize(
    "zoo, archs, expected",
    [
        (None, ("gfx1030",), {0}),
        (None, ("gfx1100", "gfx1034:xnack-", "gfx1201", "gfx1010"), {1, 3}),
        (None, ("gfx1151", None), {1}),
        (None, ("gfx942",), set()),
        (frozenset({2}), ("gfx1100",), {2}),
    ],
)
def test_the_amd_cards_without_bf16(monkeypatch, zoo, archs, expected):
    _spoof_rocm(monkeypatch, zoo, *archs)
    assert B._rocm_cards_without_bf16() == expected
    monkeypatch.setattr(B, "is_rocm_torch", lambda module: False)
    assert B._rocm_cards_without_bf16() == frozenset()


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "archs, expected", [(("gfx1030",), EXACT), (("gfx1201", "gfx1030"), LOWERED)]
)
def test_a_compiled_chain_on_a_card_without_bf16(trace, monkeypatch, archs, expected, packed):
    with monkeypatch.context() as setup:
        _spoof_rocm(setup, None, *archs)
        setup.setattr(B, "_GDN_OP", [None])
        for name in ("_route_sm_count", "_conv_self_check_for"):
            setup.setattr(B, name, lambda *args: None)
        B._prepare_gdn(types.SimpleNamespace(linear_attn = object()), torch.ones(1, 6, 8))
    with _autocast(bf16):
        assert trace(fp32, packed)[0] == [expected] * 3
        lowered = B._gdn_autocast_bf16(fp32, torch.device("cuda", 0))
    assert lowered == (expected == LOWERED), "the self-check asks the same"


@pytest.mark.parametrize("dtype", [bf16, torch.float16])
@pytest.mark.parametrize("autocast", [False, True])
def test_a_half_precision_block_gets_no_new_guard(trace, dtype, autocast):
    with _autocast(dtype, enabled = autocast):
        dtypes, guards = trace(dtype)
    assert dtypes == [(dtype, dtype, dtype, fp32, dtype)] * 3
    checks = "".join(line.split("  # ")[0] for line in guards.splitlines())
    assert "_gdn_fp32_faults" in checks
    assert "_gdn_autocast_bf16" not in checks


def test_the_self_check_gets_what_the_op_gets(monkeypatch):
    monkeypatch.setattr(B, "_GDN_FP32_FAULTS", [frozenset()])
    monkeypatch.setattr(B, "_GDN_NO_BF16", [frozenset()])
    monkeypatch.setattr(
        torch, "Generator", lambda device = None: types.SimpleNamespace(manual_seed = lambda seed: None)
    )
    for name in ("randn", "rand"):
        real = getattr(torch, name)
        monkeypatch.setattr(
            torch, name, lambda *s, real = real, dtype = fp32, **k: real(*s, dtype = dtype)
        )
    gdn = types.SimpleNamespace(num_v_heads = 2, head_k_dim = 4, head_v_dim = 4)
    hidden = types.SimpleNamespace(shape = (1, 6, 8), dtype = fp32, device = torch.device("cuda", 0))
    dtypes = lambda: tuple(t.dtype for t in B._gdn_check_inputs(gdn, hidden)())
    assert dtypes() == EXACT
    with _autocast(bf16):
        assert dtypes() == LOWERED
