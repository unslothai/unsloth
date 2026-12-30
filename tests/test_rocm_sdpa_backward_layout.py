# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torch 2.7 - 2.11 ROCm gives flash attention's dv the key's layout; the fake kernel promised the value's (#17548)."""

import itertools

import pytest

torch = pytest.importorskip("torch")

import unsloth.import_fixes as fixes
from real_accelerator import has_real_cuda
from torch._subclasses.fake_impls import op_implementations_dict
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

OP = torch.ops.aten._scaled_dot_product_flash_attention_backward.default
LAYOUTS = list(itertools.product(("transposed", "contiguous"), repeat = 3))
needs_rocm = pytest.mark.skipif(
    not (has_real_cuda() and fixes._is_rocm_torch(torch)), reason = "needs an AMD GPU"
)


@pytest.fixture
def registry():
    probe = fixes._flash_backward_dv_follows_key
    saved = op_implementations_dict.pop(OP, None)
    probe.cache_clear()
    FakeTensorMode.cache_clear()
    yield op_implementations_dict
    op_implementations_dict.pop(OP, None)
    probe.cache_clear()
    FakeTensorMode.cache_clear()
    if saved is not None:
        op_implementations_dict[OP] = saved


def _install(
    monkeypatch,
    version = "2.11.0+rocm7.2",
    rocm = True,
):
    monkeypatch.setattr(fixes, "_is_rocm_torch", lambda torch: rocm)
    monkeypatch.setattr(torch, "__version__", version)
    fixes.fix_rocm_flash_backward_layout()


def _shaped(
    make,
    heads,
    layout,
    length = 93,
    dim = 256,
):
    if layout == "transposed":
        return make(2, length, heads, dim).transpose(1, 2)
    return make(2, heads, length, dim)


def _planned_strides(layouts, device = "cuda:0"):
    FakeTensorMode.cache_clear()  # shared by every mode in the process
    mode = FakeTensorMode()

    def make(*shape):
        return torch.empty(shape, device = "meta", dtype = torch.bfloat16)

    q, k, v = (
        FakeTensor(mode, _shaped(make, h, layout), torch.device(device))
        for h, layout in zip((24, 4, 4), layouts)
    )
    with mode:
        lse = torch.empty(2, 24, 93, device = device)
        seed = torch.empty((), dtype = torch.long)
        grads = OP(q, q, k, v, q, lse, None, None, 93, 93, 0.0, True, seed, seed)
    return [g.stride() for g in grads], [t.stride() for t in (q, k, v)]


@pytest.mark.parametrize("layouts", LAYOUTS, ids = "-".join)
@pytest.mark.parametrize("follows_key", [True, False])
def test_planned_dv_matches_what_the_kernel_returns(monkeypatch, registry, layouts, follows_key):
    _install(monkeypatch)
    monkeypatch.setattr(fixes, "_flash_backward_dv_follows_key", lambda device: follows_key)
    grads, (q, k, v) = _planned_strides(layouts)
    assert grads == [q, k, k if follows_key else v]


def test_the_issue_strides(monkeypatch, registry):
    """ "stride 23808==256 at dim=1 ... stride 256==1024 at dim=2" is a contiguous dv planned as transposed."""
    layouts = ("contiguous", "contiguous", "transposed")
    assert _planned_strides(layouts)[0][2] == (95232, 256, 1024, 1)
    _install(monkeypatch)
    monkeypatch.setattr(fixes, "_flash_backward_dv_follows_key", lambda device: True)
    assert _planned_strides(layouts)[0][2] == (95232, 23808, 256, 1)


def test_a_repeated_key_head_keeps_the_kernels_order(monkeypatch, registry):
    """One key / value head repeated for every query head (Gemma 4 E2B): plain empty_like gives heads before tokens."""
    _install(monkeypatch)
    monkeypatch.setattr(fixes, "_flash_backward_dv_follows_key", lambda device: True)
    FakeTensorMode.cache_clear()
    with FakeTensorMode() as mode:
        q = FakeTensor(mode, torch.empty(2, 8, 3, 4, device = "meta"), torch.device("cuda:0"))
        k = FakeTensor(mode, torch.empty(2, 1, 3, 4, device = "meta"), torch.device("cuda:0"))
        k = k.expand(2, 8, 3, 4)
        _, dk, dv = OP(q, q, k, k, q, q, None, None, 3, 3, 0.0, True, q, q)
    assert dk.stride() == dv.stride() == (96, 4, 32, 1)


@pytest.mark.parametrize(
    "version, rocm, installed",
    [
        ("2.6.0+rocm6.2.4", True, False),
        ("2.7.0+rocm6.3", True, True),
        ("2.11.0+rocm7.14.1", True, True),
        ("2.12.0+rocm7.14.1", True, False),
        ("2.11.0+cu128", False, False),
    ],
)
def test_only_affected_rocm_builds_are_patched(monkeypatch, registry, version, rocm, installed):
    for _ in range(2):
        _install(monkeypatch, version, rocm)
    assert (registry.get(OP) is fixes._fake_flash_backward) is installed


def test_a_failed_probe_keeps_torchs_plan(monkeypatch, registry):
    _install(monkeypatch)
    monkeypatch.setattr(
        torch, "zeros", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no GPU"))
    )
    grads, (q, k, v) = _planned_strides(("contiguous", "contiguous", "transposed"))
    assert grads == [q, k, v]


@needs_rocm
@pytest.mark.parametrize("layouts", LAYOUTS, ids = "-".join)
def test_real_and_planned_layouts_agree(registry, layouts):
    fixes.fix_rocm_flash_backward_layout()

    def make(*shape):
        return torch.randn(shape, device = "cuda", dtype = torch.float16)

    q, k, v = (_shaped(make, h, layout) for h, layout in zip((24, 4, 4), layouts))
    out, lse, cq, ck, mq, mk, seed, offset, _ = torch.ops.aten._scaled_dot_product_flash_attention(
        q, k, v, 0.0, True
    )
    args = (q, k, v, out, lse, cq, ck, mq, mk, 0.0, True, seed, offset)
    real = OP(torch.ones_like(out), *args)
    mode = FakeTensorMode()
    fake = [mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args]
    with mode:
        planned = OP(torch.empty_like(fake[3]), *fake)
    assert [t.stride() for t in real] == [t.stride() for t in planned]


@needs_rocm
def test_compiled_attention_with_rope_trains(registry):
    """RoPE leaves the key contiguous and the value transposed, the layouts that stopped the reporter."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    fixes.fix_rocm_flash_backward_layout()
    torch.manual_seed(0)
    weights = [
        torch.randn(128, heads * 256, device = "cuda", dtype = torch.bfloat16).div_(12)
        for heads in (24, 4, 4)
    ]
    x = torch.randn(2, 93, 128, device = "cuda", dtype = torch.bfloat16)
    angle = torch.randn(1, 1, 93, 256, device = "cuda", dtype = torch.bfloat16)

    def attend(x, angle, *weights):
        q, k, v = ((x @ w).view(2, 93, -1, 256).transpose(1, 2) for w in weights)
        q, k = (t * angle.cos() + t.roll(1, -1) * angle.sin() for t in (q, k))
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal = True, enable_gqa = True
            )
        return out.transpose(1, 2).float().square().mean()

    def grads(fn):
        leaves = [w.clone().requires_grad_() for w in weights]
        fn(x, angle, *leaves).backward()
        return [w.grad.float() for w in leaves]

    eager = grads(attend)
    torch._dynamo.reset()
    for want, got in zip(eager, grads(torch.compile(attend))):
        assert (want - got).norm() <= 0.05 * want.norm()
