# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A 4-bit model loaded in float32 ran fla's float32 kernels under bf16 autocast: about 100 times slower backward."""

import contextlib
import types

import pytest
import torch

from unsloth.models import _block_compile as B

bf16, fp32 = torch.bfloat16, torch.float32


class _Cuda(torch.Tensor):
    """A CPU tensor that says it is on a CUDA card."""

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
    """The adapter inside a compiled block, with an op and a kernel that write down the dtypes they get."""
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
    # On an AMD card whose float32 kernels fault, bf16 takes the fast op too.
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


def test_the_autocast_check_does_not_break_the_graph():
    def block(x):
        return x * 2 if B._gdn_autocast_bf16(x.dtype, x.device) else x * 3

    compiled = torch.compile(block, backend = "eager", fullgraph = True)
    x = torch.ones(2, 2)
    with _autocast(bf16):
        assert torch.equal(compiled(x), x * 3), "not on a card"


def test_the_self_check_gets_what_the_op_gets(monkeypatch):
    monkeypatch.setattr(B, "_GDN_FP32_FAULTS", [frozenset()])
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
