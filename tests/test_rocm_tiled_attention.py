# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
import types

import pytest
import torch
from kernel_copy import load_kernel_copy
from torch_version_tag import drop_rocm_tag

import unsloth  # noqa: F401
from unsloth.utils import attention_dispatch as ad

ra = pytest.importorskip("unsloth.kernels.rocm_attention")


def _keep(lengths, window = None):
    total = sum(lengths)
    rows = torch.arange(total)
    document = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    keep = (document[:, None] == document[None, :]) & (rows[None, :] <= rows[:, None])
    return keep if window is None else keep & (rows[None, :] > rows[:, None] - window)


def _reference(
    q,
    k,
    v,
    keep,
    scale = None,
):
    groups = q.shape[1] // k.shape[1]
    scores = q @ k.repeat_interleave(groups, 1).transpose(-1, -2)
    scores = scores * (q.shape[-1] ** -0.5 if scale is None else scale)
    weights = scores.masked_fill(~keep, float("-inf")).softmax(-1)
    return (weights @ v.repeat_interleave(groups, 1)).transpose(1, 2)


@pytest.mark.parametrize("lengths", [(40,), (5, 1, 34), (7, 0, 33)])
@pytest.mark.parametrize("window", [None, 1, 6])
def test_packed_intervals_are_the_block_mask(lengths, window):
    cu = torch.tensor([0, *lengths], dtype = torch.int32).cumsum(0).to(torch.int32)
    lo, hi = ra._packed_intervals(cu, 40, window)
    cols = torch.arange(40)
    got = (cols[None, :] >= lo[0][:, None]) & (cols[None, :] <= hi[0][:, None])
    assert torch.equal(got, _keep(lengths, window))
    assert (lo[0].diff() >= 0).all()  # the kernels need non-decreasing ends
    again = ra._packed_intervals(cu, 40, window)
    assert again[0] is lo
    cu[1:-1] += 1  # changed in place: not the kept answer
    assert ra._packed_intervals(cu, 40, window)[0] is not lo


@pytest.mark.parametrize("window", [None, 6])
def test_dense_intervals_are_the_causal_mask(window):
    lo, hi = ra._dense_intervals(2, 40, window, "cpu")
    cols = torch.arange(40)
    for row in range(2):
        got = (cols[None, :] >= lo[row][:, None]) & (cols[None, :] <= hi[row][:, None])
        assert torch.equal(got, _keep((40,), window))


def _padding(kinds, total = 40):
    mask = torch.ones(len(kinds), total, dtype = torch.long)
    for row, (left, right) in enumerate(kinds):
        mask[row, :left] = 0
        mask[row, total - right :] = 0
    return mask


def _padded_keep(mask, window = None):
    """Mirrors the SDPA route: a row that would see no key sees itself."""
    total = mask.shape[-1]
    keep = _keep((total,), window)[None] & (mask != 0)[:, None, :]
    return keep | (~keep.any(-1, keepdim = True) & torch.eye(total, dtype = torch.bool))


@pytest.mark.parametrize("window", [None, 6])
def test_padding_mask_intervals_are_the_sdpa_mask(window):
    mask = _padding([(0, 0), (9, 0), (0, 13), (4, 21)])
    want = _padded_keep(mask, window)
    lo, hi = ra._mask_intervals(mask, 4, 40, window)
    cols = torch.arange(40)
    got = (cols >= lo[..., None]) & (cols <= hi[..., None])
    assert torch.equal(got, want)
    assert (lo.diff() >= 0).all() and (hi.diff() >= 0).all()
    assert ra._mask_intervals(mask, 4, 40, window)[0] is lo
    lo4, hi4 = ra._mask_intervals(want[:, None], 4, 40, window)
    assert torch.equal(lo4, lo) and torch.equal(hi4, hi)


def test_a_mask_with_a_hole_is_refused():
    mask = _padding([(0, 0), (3, 0)])
    mask[0, 17] = 0
    assert ra._mask_intervals(mask, 2, 40, None) is None


def _call(Q, K, V, **changes):
    config = {"backend": ad.SDPA, "n_kv_heads": K.shape[1], "n_groups": Q.shape[1] // K.shape[1]}
    config.update({k: changes.pop(k) for k in ("sdpa_kwargs",) if k in changes})
    context = dict(
        bsz = Q.shape[0],
        q_len = Q.shape[2],
        kv_seq_len = K.shape[2],
        n_heads = Q.shape[1],
        head_dim = Q.shape[3],
        requires_grad = Q.requires_grad,
        seq_info = None,
        attention_mask = None,
        causal_mask = None,
        training = True,
    )
    context.update(changes)
    return ad.run_attention(
        config = ad.AttentionConfig(**config), context = ad.AttentionContext(**context), Q = Q, K = K, V = V
    )


def _seq_info(lengths, device = "cpu"):
    lengths = torch.tensor(lengths, dtype = torch.int32, device = device)
    cu = torch.cat([lengths.new_zeros(1), lengths.cumsum(0).to(torch.int32)])
    return lengths, cu, int(lengths.max())


def _qkv(
    total = 40,
    batch = 1,
    dtype = torch.float32,
    device = "cpu",
    head_dim = 64,
    heads = (4, 2),
):
    gen = torch.Generator().manual_seed(0)
    return [
        torch.randn(batch, h, total, head_dim, generator = gen).to(device, dtype).requires_grad_()
        for h in (heads[0], heads[1], heads[1])
    ]


def test_route_is_rocm_only_and_only_for_calls_it_can_serve(monkeypatch):
    seen = []

    def fake(Q, K, V, *, cu_seqlens, attention_mask, sliding_window, scale):
        seen.append((cu_seqlens, sliding_window, scale))
        return "tiled"

    monkeypatch.setattr(ra, "rocm_tiled_attention", fake)
    q, k, v = _qkv()
    monkeypatch.setattr(ad, "_ROCM_SDPA_GUARD", False)
    _call(q, k, v)
    assert seen == []  # not a ROCm torch: never asked

    monkeypatch.setattr(ad, "_ROCM_SDPA_GUARD", True)
    assert _call(q, k, v) == "tiled"
    assert _call(q, k, v, seq_info = _seq_info((25, 15)), sliding_window = 8) == "tiled"
    assert seen[-1][0].tolist() == [0, 25, 40] and seen[-1][1] == 8
    assert _call(q, k, v, seq_info = _seq_info((25, 10))) == "tiled"
    assert seen[-1][0].tolist() == [0, 25, 35, 40]  # the pad tail is its own document
    assert _call(q, k, v, sdpa_kwargs = {"scale": 0.5}) == "tiled" and seen[-1][2] == 0.5

    count = len(seen)
    assert _call(q, k, v, is_causal = False) != "tiled"
    assert _call(q, k, v, sdpa_kwargs = {"dropout_p": 0.1}) != "tiled"
    monkeypatch.setattr(ad, "_compiling", lambda: True)
    assert _call(q, k, v) != "tiled"
    assert len(seen) == count


def test_a_refused_call_runs_as_before(monkeypatch):
    q, k, v = _qkv()
    want = _call(q, k, v, seq_info = _seq_info((25, 15)))
    monkeypatch.setattr(ad, "_ROCM_SDPA_GUARD", True)  # CPU tensors: the kernel declines
    assert torch.equal(_call(q, k, v, seq_info = _seq_info((25, 15))), want)


@pytest.mark.parametrize(
    "setting, arch, want",
    [
        (None, "gfx1151", True),
        (None, "gfx1201", True),
        (None, "gfx1200", True),
        (None, "gfx1100", False),
        ("all", "gfx1100", True),
        ("all", "gfx90a", False),
        ("0", "gfx1151", False),
    ],
)
def test_arch_gate(monkeypatch, setting, arch, want):
    monkeypatch.setattr(ra, "_ARCH_OK", {})
    props = type("P", (), {"gcnArchName": arch + ":sramecc+"})()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    monkeypatch.delenv(ra._ENV, raising = False)
    if setting is not None:
        monkeypatch.setenv(ra._ENV, setting)
    assert ra._arch_ok(0) is want


@pytest.mark.parametrize(
    "arch, head_dim, setting, want",
    [
        ("gfx1201", 128, None, True),
        ("gfx1201", 512, None, True),
        ("gfx1151", 128, None, True),
        ("gfx1151", 256, None, True),
        ("gfx1200", 512, None, False),
        ("gfx1100", 128, None, False),
        ("gfx1100", 128, "all", True),
        ("gfx1201", 128, "0", False),
        ("gfx1201", 96, None, False),
    ],
)
def test_packed_rows_only_where_they_were_timed(monkeypatch, arch, head_dim, setting, want):
    monkeypatch.setattr(ra, "_ARCH_OK", {})
    monkeypatch.setattr(ra, "_KERNELS", ["kernels"])
    monkeypatch.setattr(ra, "_self_check", lambda *args: True)
    props = type("P", (), {"gcnArchName": arch})()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    monkeypatch.delenv(ra._ENV, raising = False)
    if setting is not None:
        monkeypatch.setenv(ra._ENV, setting)
    monkeypatch.setattr(torch.version, "hip", None)
    drop_rocm_tag(monkeypatch, torch)
    assert not ra.packed_rows_ready(0, torch.bfloat16, head_dim)
    monkeypatch.setattr(torch.version, "hip", "7.14")
    assert ra.packed_rows_ready(0, torch.bfloat16, head_dim) is want
    assert not ra.packed_rows_ready(0, torch.float32, head_dim)


@pytest.mark.parametrize(
    "arch, own", [("gfx1151", True), ("gfx1201", True), ("gfx1200", False), ("gfx1100", False)]
)
def test_every_radeon_chip_finds_its_tiles(monkeypatch, arch, own):
    lh = pytest.importorskip("unsloth.kernels.large_head_attention")
    monkeypatch.setattr(lh, "_TILE_CLASS", {})
    monkeypatch.setattr(lh, "_is_rocm_torch", lambda torch: True)
    monkeypatch.delenv("UNSLOTH_LH_TILES", raising = False)
    props = types.SimpleNamespace(gcnArchName = arch + ":xnack-", major = int(arch[3:-2]))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    for head_dim in (64, 128, 256, 512):
        tiles = lh._tiles(torch.device("cuda", 0), head_dim)
        table = lh._TILES[head_dim]
        assert tiles is (table.get(arch, table["rdna"]) if own else table["rdna"])
        assert tiles["dense"] and set(tiles) == {"dense", "fwd", "dq", "dkdv"}


class _CardTensor:
    is_cuda, device, dtype = True, torch.device("cuda", 0), torch.bfloat16
    shape = torch.Size((1, 4, 40, 64))

    def dim(self):
        return 4


@pytest.mark.parametrize("triton_works", [True, False])
def test_without_triton_torch_serves_the_call(monkeypatch, triton_works):
    monkeypatch.setattr(ra, "_KERNELS", [])
    monkeypatch.setattr(ra, "_arch_ok", lambda index: True)
    monkeypatch.setattr(ra, "_self_check", lambda *args: True)
    monkeypatch.setattr(ra, "_dense_intervals", lambda *args: ("lo", "hi"))
    name = "unsloth.kernels.large_head_attention"
    monkeypatch.delattr(sys.modules["unsloth.kernels"], "large_head_attention", raising = False)
    if triton_works:
        module = types.ModuleType(name)
        module._INT32_MAX = 2**31 - 1
        module._row_span = lambda x: 0
        module._autocast_dtype_differs = lambda q: False
        module.large_head_attention = lambda q, k, v, lo, hi, scale: "tiled"
        monkeypatch.setitem(sys.modules, name, module)
    else:
        monkeypatch.delitem(sys.modules, name, raising = False)
        monkeypatch.setitem(sys.modules, "triton", None)  # as _triton_off.switch_off leaves it
    q = _CardTensor()
    monkeypatch.setattr(ra, "ROCM_TILED_STATS", {"calls": 0, "fallback": 0, "refused": 0})
    for _ in range(2):
        assert ra.rocm_tiled_attention(q, q, q) == ("tiled" if triton_works else None)
    took = 2 if triton_works else 0
    assert ra.ROCM_TILED_STATS == {"calls": took, "fallback": 0, "refused": 2 - took}


def _attend(q, k, v, cu, window):
    from unsloth.kernels.large_head_attention import large_head_attention

    rows = torch.arange(q.shape[2], device = q.device, dtype = torch.int32)
    lo = cu[torch.searchsorted(cu, rows, right = True) - 1]
    lo = torch.maximum(lo, rows - (window - 1))
    return large_head_attention(q, k, v, lo[None], rows[None])


# No size in the first row may equal another, or torch assumes they stay equal (one more graph).
_LAYOUTS = ((3, 4, 5, 6, 7, 8), (20, 21), (5, 6, 7, 8), (33, 4), (50, 9), (77, 5))


def _check_one_graph(backend, device, dtype, tolerance):
    from torch._dynamo.testing import CompileCounterWithBackend

    counter = CompileCounterWithBackend(backend)
    compiled = torch.compile(_attend, backend = counter, dynamic = True, fullgraph = True)
    for lengths in _LAYOUTS:
        q, k, v = _qkv(sum(lengths), 1, dtype, device)
        cu = torch.tensor([0, *lengths], dtype = torch.int32).cumsum(0).to(device, torch.int32)
        out = compiled(q, k, v, cu, 6)
        grad = torch.randn_like(out)
        got = (out, *torch.autograd.grad(out, (q, k, v), grad))
        x = [t.detach().float().requires_grad_() for t in (q, k, v)]
        ref = _reference(*x, _keep(lengths, 6).to(device))
        for a, b in zip(got, (ref, *torch.autograd.grad(ref, x, grad.float()))):
            assert (a.float() - b).norm() <= tolerance * b.norm()
    assert counter.frame_count == 1


def test_one_graph_serves_every_row_length(monkeypatch):
    lh = pytest.importorskip("unsloth.kernels.large_head_attention")

    def keep(lo, hi, total):
        cols = torch.arange(total)
        return (cols[None, :] >= lo[0][:, None]) & (cols[None, :] <= hi[0][:, None])

    def fwd(q, k, v, lo, hi, scale):
        out = _reference(q, k, v, keep(lo, hi, q.shape[2]), scale)
        return out.contiguous().transpose(1, 2), q.new_zeros(q.shape[:3])

    def bwd(do, q, k, v, o, lse, lo, hi, scale):  # by hand: autograd does not record inside an op
        groups = q.shape[1] // k.shape[1]
        kk, vv = (x.repeat_interleave(groups, 1) for x in (k, v))
        scores = (q @ kk.transpose(-1, -2)) * scale
        p = scores.masked_fill(~keep(lo, hi, q.shape[2]), float("-inf")).softmax(-1)
        dp = do @ vv.transpose(-1, -2)
        ds = p * (dp - (p * dp).sum(-1, keepdim = True)) * scale
        dk, dv = ds.transpose(-1, -2) @ q, p.transpose(-1, -2) @ do
        dk, dv = (x.unflatten(1, (-1, groups)).sum(2) for x in (dk, dv))
        return ds @ kk, dk, dv

    monkeypatch.setattr(lh, "_fwd_impl", fwd)
    monkeypatch.setattr(lh, "_bwd_impl", bwd)
    _check_one_graph("aot_eager", "cpu", torch.float32, 1e-5)


def test_a_file_copy_leaves_the_modules_own_op(monkeypatch):
    lh = pytest.importorskip("unsloth.kernels.large_head_attention")
    copy = load_kernel_copy(lh.__file__, "_lh_copy")
    q, rows = torch.ones(1, 1, 40, 64), torch.arange(40, dtype = torch.int32)[None]
    for factor, module in ((2, lh), (3, copy)):
        fwd = lambda q, *args, factor = factor: (q * factor, q.new_zeros(q.shape[:3]))
        monkeypatch.setattr(module, "_fwd_impl", fwd)
    for factor, module in ((2, lh), (3, copy)):
        assert (module._attention(q, q, q, rows * 0, rows, 1.0) == factor).all()


@pytest.mark.parametrize("dense", [True, False])
def test_the_traced_backward_declares_the_layout_it_returns(monkeypatch, dense):
    lh = pytest.importorskip("unsloth.kernels.large_head_attention")
    from torch._subclasses import FakeTensorMode

    monkeypatch.setattr(lh, "_is_rocm_torch", lambda torch: True)
    monkeypatch.setattr(lh, "_tiles", lambda device, head_dim: {"dense": True} if dense else None)
    with FakeTensorMode():
        view = torch.empty(1, 40, 4, 64, device = "cuda").transpose(1, 2)
        for x in lh._bwd_op_fake(None, view, view, view, *[None] * 5):
            assert x.shape == view.shape and x.is_contiguous() is dense


def _self_check_in_checkpoint(monkeypatch, device, dtype, head_dim):
    from torch.utils.checkpoint import checkpoint

    monkeypatch.setattr(ra, "_CHECKED", {})
    calls = []
    w = (torch.randn(8, 8, device = device) * 0.1).requires_grad_()

    def layer(x):
        calls.append(1)
        h = (x @ w).sigmoid()
        ra._self_check(device, dtype, head_dim)
        return (h @ w).sigmoid()

    checkpoint(layer, torch.randn(4, 8, device = device), use_reentrant = False).sum().backward()
    return ra._CHECKED[(device.index, dtype, head_dim)], len(calls), w.grad is not None


def test_self_check_stays_out_of_a_non_reentrant_checkpoint(monkeypatch):
    # The first call is inside a layer's checkpoint, and the recompute does not run the check again.
    from unsloth.kernels import large_head_attention as lh

    def kernel(
        q,
        k,
        v,
        lo,
        hi,
        scale = None,
    ):
        rows = torch.arange(q.shape[2])
        keep = (rows[None] >= lo[0][:, None]) & (rows[None] <= hi[0][:, None])
        groups = q.shape[1] // k.shape[1]
        return torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1), attn_mask = keep
        ).transpose(1, 2)

    monkeypatch.setattr(lh, "large_head_attention", kernel)
    got = _self_check_in_checkpoint(monkeypatch, torch.device("cpu"), torch.float32, 64)
    assert got == (True, 2, True)


gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip and ra._arch_ok(0)),
    reason = "needs a Radeon card this kernel is on for",
)


@gpu
@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
def test_real_self_check_stays_out_of_a_non_reentrant_checkpoint(monkeypatch, head_dim):
    if head_dim not in ra._PACKED_HEAD_DIMS.get(ra._arch(0), ra._HEAD_DIMS):
        pytest.skip("this card keeps torch's attention at this head size")
    got = _self_check_in_checkpoint(monkeypatch, torch.device("cuda", 0), torch.bfloat16, head_dim)
    assert got == (True, 2, True)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim, heads", [(64, (32, 8)), (128, (16, 8)), (128, (4, 4))])
@pytest.mark.parametrize("lengths", [(300,), (173, 5, 122, 33), (64, 64, 64), (1100, 950)])
@pytest.mark.parametrize("window", [None, 50])
def test_output_and_gradients_match_fp32(dtype, head_dim, heads, lengths, window):
    total = sum(lengths)
    q, k, v = _qkv(total, 1, dtype, "cuda", head_dim, heads)
    grad = torch.randn(1, total, heads[0], head_dim, device = "cuda", dtype = dtype)
    before = dict(ra.ROCM_TILED_STATS)
    out = _call(q, k, v, seq_info = _seq_info(lengths, "cuda"), sliding_window = window)
    got = (out, *torch.autograd.grad(out, (q, k, v), grad))
    assert ra.ROCM_TILED_STATS["calls"] == before["calls"] + 1
    assert ra.ROCM_TILED_STATS["fallback"] == before["fallback"]
    qf, kf, vf = (x.detach().float().requires_grad_() for x in (q, k, v))
    ref = _reference(qf, kf, vf, _keep(lengths, window).cuda())
    want = (ref, *torch.autograd.grad(ref, (qf, kf, vf), grad.float()))
    for a, b in zip(got, want):
        assert torch.isfinite(a).all()
        assert (a.float() - b).norm() <= 0.01 * b.norm()


@gpu
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_the_compiled_kernel_matches_fp32_at_every_length(backend):
    _check_one_graph(backend, "cuda", torch.bfloat16, 0.01)


@gpu
@pytest.mark.parametrize(
    "head_dim, heads", [(64, (16, 4)), (128, (32, 8)), (256, (16, 8)), (512, (16, 4))]
)
@pytest.mark.parametrize("window", [None, 50])
@pytest.mark.parametrize("compiled", [False, True])
def test_packed_rows_of_transformers_attention_match_fp32(
    monkeypatch, head_dim, heads, window, compiled
):
    from unsloth.utils import hf_packed_attention as hpa

    if not ra.packed_rows_ready(0, torch.bfloat16, head_dim):
        pytest.skip("this head size was not timed on this card")
    lengths = (173, 5, 122, 33)
    q, k, v = _qkv(333, 1, torch.bfloat16, "cuda", head_dim, heads)
    _, cu, longest = _seq_info(lengths, "cuda")
    module = types.SimpleNamespace(is_causal = True, num_key_value_groups = heads[0] // heads[1])
    kwargs = {"packed_seq_lengths": torch.tensor(lengths, device = "cuda"), "sliding_window": window}
    mask = _keep(lengths, window)[None, None].cuda()
    if compiled:
        kwargs[hpa.BLOCK_VARLEN_KWARG] = (
            cu,
            torch.empty(longest, dtype = torch.uint8, device = "cuda"),
        )
    run = lambda q, k, v: hpa._sdpa_packed_varlen(module, q, k, v, mask, **kwargs)[0]
    monkeypatch.setattr(hpa, "_ORIG_SDPA", [None])  # a call that went back to SDPA fails here
    out = (torch.compile(run, fullgraph = True) if compiled else run)(q, k, v)
    grad = torch.randn_like(out)
    got = (out, *torch.autograd.grad(out, (q, k, v), grad))
    x = [t.detach().float().requires_grad_() for t in (q, k, v)]
    ref = _reference(*x, mask)
    for a, b in zip(got, (ref, *torch.autograd.grad(ref, x, grad.float()))):
        assert (a.float() - b).norm() <= 0.01 * b.norm()


def _attend_views(q, k, v, lo, hi):
    from unsloth.kernels.large_head_attention import large_head_attention
    return large_head_attention(*((x * 1.5).transpose(1, 2) for x in (q, k, v)), lo, hi)


@gpu
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_compiled_gradients_of_transposed_views_match_fp32(backend, head_dim):
    inputs = _qkv(300, 1, torch.bfloat16, "cuda", head_dim)
    q, k, v = (x.detach().transpose(1, 2).contiguous().requires_grad_() for x in inputs)
    lo, hi = ra._dense_intervals(1, 300, None, q.device)
    # torch's compile caches do not see an edit of the op's traced layout.
    with torch._inductor.config.patch(force_disable_caches = True):
        out = torch.compile(_attend_views, backend = backend, fullgraph = True)(q, k, v, lo, hi)
        grad = torch.randn_like(out)
        got = (out, *torch.autograd.grad(out, (q, k, v), grad))
    x = [t.detach().float().requires_grad_() for t in (q, k, v)]
    ref = _reference(*((t * 1.5).transpose(1, 2) for t in x), _keep((300,)).cuda())
    for a, b in zip(got, (ref, *torch.autograd.grad(ref, x, grad.float()))):
        assert (a.float() - b).norm() <= 0.02 * b.norm()


@gpu
@pytest.mark.parametrize("window", [None, 50])
@pytest.mark.parametrize("kinds", [[(0, 0), (90, 0)], [(0, 170), (0, 0)], [(33, 40), (0, 299)]])
def test_padded_batches_match_fp32(kinds, window):
    q, k, v = _qkv(300, 2, torch.bfloat16, "cuda", 128, (16, 8))
    mask = _padding(kinds, 300)
    grad = torch.randn(2, 300, 16, 128, device = "cuda", dtype = torch.bfloat16)
    before = ra.ROCM_TILED_STATS["calls"]
    out = _call(q, k, v, attention_mask = mask.cuda(), sliding_window = window)
    got = (out, *torch.autograd.grad(out, (q, k, v), grad))
    assert ra.ROCM_TILED_STATS["calls"] == before + 1
    x = [t.detach().float().requires_grad_() for t in (q, k, v)]
    ref = _reference(*x, _padded_keep(mask, window)[:, None].cuda())
    for a, b in zip(got, (ref, *torch.autograd.grad(ref, x, grad.float()))):
        assert (a.float() - b).norm() <= 0.01 * b.norm()


@gpu
def test_batched_dense_rows_and_the_switch(monkeypatch):
    q, k, v = _qkv(500, 3, torch.bfloat16, "cuda", 128, (16, 8))
    before = ra.ROCM_TILED_STATS["calls"]
    out = _call(q, k, v)
    assert ra.ROCM_TILED_STATS["calls"] == before + 1
    ref = _reference(q.float(), k.float(), v.float(), _keep((500,)).cuda())
    assert (out.float() - ref).norm() <= 0.01 * ref.norm()
    monkeypatch.setenv(ra._ENV, "0")
    _call(q, k, v)
    assert ra.ROCM_TILED_STATS["calls"] == before + 1
