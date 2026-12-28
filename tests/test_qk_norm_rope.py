# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
from real_accelerator import (
    accel,
    has_real_nvidia,
    has_real_unsloth_accelerator,
    has_real_xpu,
    unsloth_device_type,
)  # tests/_shared, on sys.path via tests/conftest.py

if not has_real_unsloth_accelerator():
    pytest.skip("needs a supported accelerator", allow_module_level = True)

DEVICE = unsloth_device_type()

pytest.importorskip("triton")

import unsloth  # noqa: F401
import torch._dynamo.utils as dynamo_utils
from unsloth.kernels import rms_layernorm
from unsloth.kernels.qk_norm_rope import _unfused, fast_qk_norm_rope

TRACEABLE = hasattr(torch.library, "triton_op") and hasattr(torch.library, "wrap_triton")
BF16 = pytest.param(
    torch.bfloat16,
    marks = pytest.mark.skipif(
        not rms_layernorm._BF16_TRACEABLE, reason = "no native bf16: bf16 stays untraced"
    ),
)
CDTYPE = torch.bfloat16 if rms_layernorm._BF16_TRACEABLE else torch.float16
EPS = 1e-6


class _Norm(torch.nn.Module):
    def __init__(
        self,
        dim,
        dtype,
        seed,
        trainable = False,
    ):
        super().__init__()
        g = torch.Generator(device = DEVICE).manual_seed(seed)
        w = torch.randn(dim, device = DEVICE, generator = g) * 0.3 + 1
        self.weight = torch.nn.Parameter(w.to(dtype), requires_grad = trainable)
        self.variance_epsilon = EPS


def _case(
    bsz,
    seq,
    n_heads,
    n_kv,
    head_dim,
    dtype,
    packed,
    trainable = False,
):
    g = torch.Generator(device = DEVICE).manual_seed(0)
    q_lin = (torch.randn(bsz, seq, n_heads * head_dim, device = DEVICE, generator = g) * 2 + 0.3).to(
        dtype
    )
    k_lin = (torch.randn(bsz, seq, n_kv * head_dim, device = DEVICE, generator = g) * 0.5).to(dtype)
    inv = 1.0 / (1e6 ** (torch.arange(0, head_dim, 2, device = DEVICE).float() / head_dim))
    emb = torch.outer(torch.arange(seq + 16, device = DEVICE).float(), inv)
    emb = torch.cat((emb, emb), -1)
    cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)
    if packed:
        lens = [seq // 3, seq // 3, seq - 2 * (seq // 3)]
        pos = torch.cat([torch.arange(n) for n in lens]).repeat(bsz, 1).to(DEVICE)
    else:
        pos = None
    grads = (
        torch.randn(bsz, n_heads, seq, head_dim, device = DEVICE, generator = g).to(dtype),
        torch.randn(bsz, n_kv, seq, head_dim, device = DEVICE, generator = g).to(dtype),
    )
    norms = _Norm(head_dim, dtype, 1, trainable), _Norm(head_dim, dtype, 2, trainable)
    return q_lin, k_lin, cos, sin, pos, grads, norms


def _run(fn, q_lin, k_lin, cos, sin, pos, grads, norms, head_dim):
    bsz, seq = q_lin.shape[:2]
    a = q_lin.detach().clone().requires_grad_(True)
    b = k_lin.detach().clone().requires_grad_(True)
    Q = a.view(bsz, seq, -1, head_dim)
    K = b.view(bsz, seq, -1, head_dim)
    q, k = fn(norms[0], norms[1], Q, K, cos, sin, pos)
    torch.autograd.backward((q, k), grads)
    return q.detach(), k.detach(), a.grad, b.grad


def _ref64(q_lin, k_lin, cos, sin, pos, grads, norms, head_dim):
    bsz, seq = q_lin.shape[:2]
    a = q_lin.double().requires_grad_(True)
    b = k_lin.double().requires_grad_(True)
    if pos is None:
        pos = torch.arange(seq, device = DEVICE).repeat(bsz, 1)
    c, s = cos[pos].double()[:, None], sin[pos].double()[:, None]

    def f(x, w):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + EPS) * w.double()
        y = y.transpose(1, 2)
        half = head_dim // 2
        return y * c + torch.cat((-y[..., half:], y[..., :half]), -1) * s

    q = f(a.view(bsz, seq, -1, head_dim), norms[0].weight)
    k = f(b.view(bsz, seq, -1, head_dim), norms[1].weight)
    torch.autograd.backward((q, k), [x.double() for x in grads])
    return q.detach(), k.detach(), a.grad, b.grad


def _err(x, ref):
    return (x.double() - ref).abs().max().item()


@pytest.mark.parametrize("dtype", [BF16, torch.float16, torch.float32])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (2, 130, 32, 8, 128),
        (1, 77, 12, 4, 64),
        (2, 64, 8, 1, 256),
        (1, 33, 16, 16, 128),
        (1, 50, 20, 5, 128),
    ],
)
def test_matches_unfused_within_rounding(shape, packed, dtype):
    bsz, seq, n_heads, n_kv, head_dim = shape
    case = _case(bsz, seq, n_heads, n_kv, head_dim, dtype, packed)
    fused = _run(fast_qk_norm_rope, *case, head_dim)
    main = _run(_unfused, *case, head_dim)
    ref = _ref64(*case, head_dim)
    ulp = torch.finfo(dtype).eps
    for f, m, r in zip(fused, main, ref):
        scale = r.abs().max().item()
        assert _err(f, r) <= 1.5 * _err(m, r) + 2 * ulp * scale


@pytest.mark.parametrize("dtype", [BF16, torch.float32])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("scale", [1e19, 1e20, 1e30, 5e37])
def test_large_finite_rows_match_fp64(scale, packed, dtype):
    # Every other row stays small and must keep its bits.
    bsz, seq, head_dim = 2, 34, 64
    case = list(_case(bsz, seq, 8, 2, head_dim, dtype, packed))
    small = _run(fast_qk_norm_rope, *case, head_dim)
    for i in range(2):
        big = case[i].clone()
        big[:, ::2] = (big[:, ::2].float().clamp(-6, 6) * scale).to(dtype)
        assert big.isfinite().all()
        case[i] = big
    got = _run(fast_qk_norm_rope, *case, head_dim)
    ref = _ref64(*case, head_dim)
    ulp = torch.finfo(dtype).eps
    for i, (g, r, s) in enumerate(zip(got, ref, small)):
        seq_dim = 2 if i < 2 else 1
        g, r, s = (t.movedim(seq_dim, 0) for t in (g, r, s))
        assert torch.equal(g[1::2], s[1::2])
        # The floor covers gradients that land in the fp32 subnormals at the largest scale.
        assert _err(g[::2], r[::2]) <= 8 * ulp * r[::2].abs().max().item() + 1e-42


def test_nonfinite_rows_stay_nonfinite():
    case = list(_case(1, 6, 4, 2, 64, torch.float32, False))
    clean = _run(fast_qk_norm_rope, *case, 64)[0]
    case[0] = case[0].clone()
    case[0][0, 1, 3] = float("inf")
    case[0][0, 2, 3] = float("nan")
    q = _run(fast_qk_norm_rope, *case, 64)[0]
    assert q[0, 0, 1].isnan().any() and q[0, 0, 2].isnan().all()
    assert torch.equal(q[0, :, 3:], clean[0, :, 3:])


def test_fused_inputs_and_grads_untouched():
    case = _case(2, 64, 16, 4, 128, CDTYPE, True)
    q_lin, k_lin, cos, sin, pos, grads, norms = case
    a = q_lin.clone().requires_grad_(True)
    b = k_lin.clone().requires_grad_(True)
    g0, g1 = grads[0].clone(), grads[1].clone()
    q, k = fast_qk_norm_rope(
        norms[0], norms[1], a.view(2, 64, 16, 128), b.view(2, 64, 4, 128), cos, sin, pos
    )
    torch.autograd.backward((q, k), grads)
    assert torch.equal(a.detach(), q_lin) and torch.equal(b.detach(), k_lin)
    assert torch.equal(grads[0], g0) and torch.equal(grads[1], g1)
    assert q.data_ptr() != a.data_ptr() and k.data_ptr() != b.data_ptr()


def test_trainable_norm_weights_fall_back_to_unfused():
    case = _case(1, 40, 8, 2, 64, torch.float32, False, trainable = True)
    q_lin, k_lin, cos, sin, pos, grads, norms = case
    q, k = fast_qk_norm_rope(
        norms[0], norms[1], q_lin.view(1, 40, 8, 64), k_lin.view(1, 40, 2, 64), cos, sin, pos
    )
    torch.autograd.backward((q, k), grads)
    assert norms[0].weight.grad is not None and norms[1].weight.grad is not None


@pytest.mark.skipif(
    has_real_xpu(), reason = "known XPU issue: the fused kernel hangs with broadcast position ids"
)
def test_broadcast_position_ids():
    bsz, seq = 3, 50
    case = _case(bsz, seq, 8, 2, 128, CDTYPE, False)
    q_lin, k_lin, cos, sin, _, grads, norms = case
    one_row = torch.arange(seq, device = DEVICE)[None]
    full = one_row.expand(bsz, seq)
    a = _run(fast_qk_norm_rope, q_lin, k_lin, cos, sin, one_row, grads, norms, 128)
    b = _run(fast_qk_norm_rope, q_lin, k_lin, cos, sin, full, grads, norms, 128)
    c = _run(fast_qk_norm_rope, q_lin, k_lin, cos, sin, None, grads, norms, 128)
    for x, y, z in zip(a, b, c):
        assert torch.equal(x, y) and torch.equal(x, z)


@pytest.mark.skipif(has_real_xpu(), reason = "not yet validated on XPU")
def test_broadcast_position_ids_on_unfused_fallback():
    # Trainable norms take the fallback; the ones past row 0 expose an unbroadcast position_ids read.
    bsz, seq = 2, 37
    q_lin, k_lin, cos, sin, _, grads, norms = _case(bsz, seq, 8, 2, 128, torch.float32, False, True)
    buf = torch.ones(bsz * seq + 64, dtype = torch.int32, device = DEVICE)
    buf[:seq] = torch.arange(seq, dtype = torch.int32, device = DEVICE) + 3
    one_row = buf[:seq].view(1, seq)
    full = one_row.expand(bsz, seq).contiguous()
    broadcast = _run(fast_qk_norm_rope, q_lin, k_lin, cos, sin, one_row, grads, norms, 128)
    expanded = _run(fast_qk_norm_rope, q_lin, k_lin, cos, sin, full, grads, norms, 128)
    for got, expected in zip(broadcast, expanded):
        assert torch.equal(got, expected)


@pytest.mark.skipif(has_real_xpu(), reason = "known XPU issue: the compiled RMSNorm graph-breaks")
@pytest.mark.skipif(not TRACEABLE, reason = "needs torch.library.triton_op")
@pytest.mark.parametrize("dtype", [BF16, torch.float16, torch.float32])
@pytest.mark.parametrize("packed", [False, True])
def test_compiled_no_graph_breaks_same_bytes(dtype, packed):
    torch._dynamo.reset()
    dynamo_utils.counters.clear()
    case = _case(2, 96, 16, 4, 128, dtype, packed)
    eager = _run(fast_qk_norm_rope, *case, 128)
    compiled = _run(torch.compile(fast_qk_norm_rope, fullgraph = True), *case, 128)
    assert sum(dynamo_utils.counters["graph_break"].values()) == 0
    for x, y in zip(eager, compiled):
        assert torch.equal(x, y)
    torch._dynamo.reset()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("packed", [False, True])
def test_mixed_dtype_tables_match_unfused(dtype, packed):
    # The unfused RoPE kernel type-promotes, so fused output must not round to the bf16 table dtype.
    case = list(_case(2, 66, 8, 2, 128, dtype, packed))
    case[2], case[3] = case[2].to(torch.bfloat16), case[3].to(torch.bfloat16)
    fused = _run(fast_qk_norm_rope, *case, 128)
    main = _run(_unfused, *case, 128)
    ref = _ref64(*case, 128)
    ulp = torch.finfo(dtype).eps
    for f, m, r in zip(fused, main, ref):
        scale = r.abs().max().item()
        assert _err(f, r) <= 1.5 * _err(m, r) + 2 * ulp * scale


def test_trainable_norm_fallback_reuses_grad_buffer():
    # The trainable-norm fallback must keep reuse_grad so backward peak matches the flag-off path.
    from unsloth.kernels import fast_rms_layernorm, fast_rope_embedding

    def flag_off(q_norm, k_norm, Q, K, cos, sin, pos):
        Q = fast_rms_layernorm(q_norm, Q, reuse_grad = True).transpose(1, 2)
        K = fast_rms_layernorm(k_norm, K, reuse_grad = True).transpose(1, 2)
        return fast_rope_embedding(Q, K, cos, sin, pos)

    case = _case(1, 1024, 16, 4, 128, CDTYPE, True, trainable = True)
    peaks = []
    outs = []
    for fn in (flag_off, fast_qk_norm_rope, flag_off):
        for n in case[-1]:
            n.weight.grad = None
        accel.synchronize()
        accel.reset_peak_memory_stats()
        start = accel.memory_allocated()
        outs.append(_run(fn, *case, 128) + tuple(n.weight.grad.clone() for n in case[-1]))
        accel.synchronize()
        peaks.append(accel.max_memory_allocated() - start)
    assert peaks[0] == peaks[2]
    assert peaks[1] <= peaks[0], peaks
    for x, y in zip(outs[0], outs[1]):
        assert torch.equal(x, y)


@pytest.mark.parametrize(
    "value, device, expected",
    [
        (None, "cuda", True),
        ("", "cuda", True),
        (None, "hip", False),
        (None, "xpu", False),
        (None, "cpu", False),
        ("0", "cuda", False),
        (" false ", "cuda", False),
        ("off", "cuda", False),
        ("1", "cuda", True),
        ("1", "hip", True),
        ("on", "hip", True),
    ],
)
def test_default_gate(monkeypatch, value, device, expected):
    # ROCm keeps the unfused training path unless forced with =1.
    from unsloth.kernels import qk_norm_rope as QK

    if value is None:
        monkeypatch.delenv("UNSLOTH_FUSED_QKNORM_ROPE", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_FUSED_QKNORM_ROPE", value)
    monkeypatch.setattr(QK, "DEVICE_TYPE", device)
    assert QK._qk_norm_rope_default() is expected


_ROUTE_SCRIPT = r"""
import os, sys, torch
from unsloth import FastLanguageModel
from unsloth.kernels import qk_norm_rope as QK
model, tok = FastLanguageModel.from_pretrained(
    "trl-internal-testing/tiny-Qwen3ForCausalLM", max_seq_length = 256, load_in_4bit = False, dtype = None
)
model = FastLanguageModel.get_peft_model(model, r = 8, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"])
model.train()
DEVICE = sys.argv[1]
ids = torch.randint(0, 1000, (2, 200), device = DEVICE)
activity = getattr(torch.profiler.ProfilerActivity, DEVICE.upper())
with torch.profiler.profile(activities = [activity]) as prof:
    out = model(input_ids = ids, labels = ids)
    out.loss.backward()
    # a separate process: torch.accelerator when this torch has it, else the device module (as accel does)
    (getattr(torch, "accelerator", None) or getattr(torch, DEVICE)).synchronize()
names = [e.key for e in prof.key_averages() for _ in range(e.count)]
fwd = sum("_qk_norm_rope_forward" in n for n in names)
bwd = sum("_qk_norm_rope_backward" in n for n in names)
rope = sum("_rope_embedding" in n for n in names)
print("ROUTE", int(QK.QK_NORM_ROPE_ENABLED), fwd, bwd, rope, torch.isfinite(out.loss).item())
"""


@pytest.mark.parametrize(
    "value",
    [
        # Fused QK-norm RoPE is on by default only on NVIDIA; test_default_gate covers the rest.
        pytest.param(
            None,
            marks = pytest.mark.skipif(
                not has_real_nvidia(), reason = "fused QK-norm RoPE is on by default only on NVIDIA"
            ),
        ),
        "0",
    ],
)
def test_qwen3_training_routes_by_default(value):
    import os
    import subprocess
    import sys

    if torch.version.hip:
        pytest.skip("ROCm: unfused by default, covered by test_default_gate")
    if not hasattr(torch.profiler.ProfilerActivity, DEVICE.upper()):
        pytest.skip("the torch profiler cannot trace kernels on this accelerator")
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_FUSED_QKNORM_ROPE"}
    if value is not None:
        env["UNSLOTH_FUSED_QKNORM_ROPE"] = value
    r = subprocess.run(
        [sys.executable, "-c", _ROUTE_SCRIPT, DEVICE],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    line = [l for l in r.stdout.splitlines() if l.startswith("ROUTE ")]
    assert line, r.stdout[-3000:] + r.stderr[-3000:]
    enabled, fwd, bwd, rope, finite = line[-1].split()[1:]
    assert finite == "True"
    if value is None:
        assert enabled == "1" and int(fwd) > 0 and int(bwd) > 0 and int(rope) == 0, line
    else:
        assert enabled == "0" and int(fwd) == 0 and int(bwd) == 0 and int(rope) > 0, line
