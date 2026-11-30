# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

from core.inference import diffusion_qwenimage21_qkrope as qk

torch = pytest.importorskip("torch")
qmod = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")
F = torch.nn.functional

D = 128


def _cuda_triton() -> bool:
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
        return False
    return qk._triton_available()


needs_cuda = pytest.mark.skipif(not _cuda_triton(), reason = "needs CUDA (not ROCm) and Triton")


@pytest.fixture(autouse = True)
def _restore(monkeypatch):
    monkeypatch.delenv(qk.QK_ROPE_ENV, raising = False)
    stats = dict(qk.STATS)
    yield
    qk.uninstall()
    qk.STATS.update(stats)


def _inputs(
    batch = 1,
    seq = 9,
    heads = 3,
    prefix = 5,
    strided = True,
    dtype = torch.bfloat16,
    device = "cpu",
):
    g = torch.Generator().manual_seed(3)
    if strided:
        qkv = torch.randn(batch, seq, 3 * heads * D, generator = g).to(dtype).to(device)
        q, k, v = (t.unflatten(-1, (heads, D)) for t in qkv.chunk(3, dim = -1))
    else:
        q, k, v = (
            torch.randn(batch, seq, heads, D, generator = g).to(dtype).to(device) for _ in range(3)
        )
    wq = (1 + 0.2 * torch.randn(D, generator = g)).to(dtype).to(device)
    wk = (1 + 0.2 * torch.randn(D, generator = g)).to(dtype).to(device)
    ang = torch.rand(seq, D // 2, generator = g, dtype = torch.float64) * 40 - 20
    freqs = torch.polar(torch.ones_like(ang), ang).to(torch.complex64).to(device)
    ck = cv = None
    if prefix is not None:
        ck = torch.randn(batch, prefix, heads, D, generator = g).to(dtype).to(device)
        cv = torch.randn(batch, prefix, heads, D, generator = g).to(dtype).to(device)
    return q, k, v, wq, wk, freqs, ck, cv


def _stock_body(q, k, v, wq, wk, freqs, ck, cv, eps):
    qn = F.rms_norm(q, (D,), wq, eps).to(v.dtype)
    kn = F.rms_norm(k, (D,), wk, eps).to(v.dtype)
    qo = qmod.apply_rotary_emb_qwen(qn, freqs, use_real = False)
    ko = qmod.apply_rotary_emb_qwen(kn, freqs, use_real = False)
    if ck is not None:
        ko = torch.cat([ck, ko], dim = 1)
        v = torch.cat([cv, v], dim = 1)
    return qo, ko, v


def test_kill_switch(monkeypatch):
    assert qk.enabled()
    for off in ("0", "off", "false", "no", " OFF "):
        monkeypatch.setenv(qk.QK_ROPE_ENV, off)
        assert not qk.enabled()
    blk_model = type("QwenImage21Transformer2DModel", (torch.nn.Module,), {})()
    qk._ARMED[0] = (torch.bfloat16,)
    assert qk.install(blk_model) == 0
    assert qk._ARMED[0] == ()


def test_wrong_model_offload_and_no_cuda_are_noops(monkeypatch):
    class Other(torch.nn.Module):
        pass

    assert qk.install(Other()) == 0
    blk_model = type("QwenImage21Transformer2DModel", (torch.nn.Module,), {})()
    assert qk.install(blk_model, offload_active = True) == 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert qk.install(blk_model) == 0
    assert qk.install_modules(blk_model) == 0
    assert qk._ARMED[0] == ()


def test_rocm_is_a_noop(monkeypatch):
    monkeypatch.setattr(qk, "is_rocm_torch", lambda _t: True)
    blk_model = type("QwenImage21Transformer2DModel", (torch.nn.Module,), {})()
    assert qk.install(blk_model) == 0
    assert qk.install_modules(blk_model) == 0


@pytest.mark.parametrize("prefix", [5, 0, None])
@pytest.mark.parametrize("strided", [True, False])
@pytest.mark.parametrize("batch", [1, 2])
def test_reference_is_the_stock_body(prefix, strided, batch):
    q, k, v, wq, wk, freqs, ck, cv = _inputs(batch = batch, prefix = prefix, strided = strided)
    ref = qk.reference(q, k, v, wq, wk, freqs, ck, cv, 1e-6, 1e-6)
    stock = _stock_body(q, k, v, wq, wk, freqs, ck, cv, 1e-6)
    for a, b in zip(ref, stock):
        assert a.shape == b.shape and torch.equal(a, b)
    ref2 = qk.reference(q, k, v, wq, wk, torch.view_as_real(freqs), ck, cv, 1e-6, 1e-6)
    assert all(torch.equal(a, b) for a, b in zip(ref, ref2))


def test_eligibility_rules():
    q, k, v, wq, wk, freqs, ck, cv = _inputs()
    assert not qk.eligible(q, k, v, wq, wk, freqs, ck, cv)
    q3 = q[..., :64]
    assert not qk.eligible(q3, q3, q3, wq[:64], wk[:64], freqs[:, :32])
    assert not qk.eligible(q.float(), k.float(), v.float(), wq.float(), wk.float(), freqs)


def test_prepare_is_none_until_installed():
    q, k, v, wq, wk, freqs, ck, cv = _inputs()
    attn = qmod.QwenImage21Attention(dim = 3 * D, heads = 3, dim_head = D).to(torch.bfloat16)
    attn.__dict__[qk._MARK] = True
    cache = qmod.QwenImage21KVLayerCache()
    cache.store(ck, cv)
    assert qk.prepare(attn, q, k, v, freqs, cache, "cached", None) is None
    attn.__dict__.pop(qk._MARK)
    qk._ARMED[0] = (torch.bfloat16,)
    attn = qmod.QwenImage21Attention(dim = 3 * D, heads = 3, dim_head = D).to(torch.bfloat16)
    assert qk.prepare(attn, q, k, v, freqs, cache, "cached", None) is None
    attn.__dict__[qk._MARK] = True
    assert qk.prepare(attn, q, k, v, freqs, cache, "cached", None) is None


def test_ops_register_once_and_fall_back_to_the_eager_chain_on_cpu():
    assert qk.register_ops() is True
    assert qk.register_ops() is True
    q, k, v, wq, wk, freqs, ck, cv = _inputs(batch = 2)
    before = qk.STATS["stock"]
    out = torch.ops.unsloth_q21.qk_norm_rope_pack(
        q, k, v, wq, wk, torch.view_as_real(freqs), ck, cv, 1e-6, 1e-6
    )
    assert qk.STATS["stock"] == before + 1
    stock = _stock_body(q, k, v, wq, wk, freqs, ck, cv, 1e-6)
    assert all(torch.equal(a, b) for a, b in zip(out, stock))
    qo, ko = torch.ops.unsloth_q21.qk_norm_rope(q, k, wq, wk, torch.view_as_real(freqs), 1e-6, 1e-6)
    stock = _stock_body(q, k, v, wq, wk, freqs, None, None, 1e-6)
    assert torch.equal(qo, stock[0]) and torch.equal(ko, stock[1])
    for t in (*out, qo, ko):
        assert t.untyped_storage().data_ptr() not in {
            x.untyped_storage().data_ptr() for x in (q, k, v, ck, cv)
        }


def test_opcheck_on_cpu():
    qk.register_ops()
    q, k, v, wq, wk, freqs, ck, cv = _inputs(batch = 2, prefix = 4)
    fr = torch.view_as_real(freqs)
    torch.library.opcheck(
        torch.ops.unsloth_q21.qk_norm_rope_pack.default,
        (q, k, v, wq, wk, fr, ck, cv, 1e-6, 1e-6),
        test_utils = ("test_schema", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops.unsloth_q21.qk_norm_rope.default,
        (q, k, wq, wk, fr, 1e-6, 1e-6),
        test_utils = ("test_schema", "test_faketensor"),
    )


def test_ops_trace_fullgraph_with_a_dynamic_prefix():
    qk.register_ops()

    def f(q, k, v, wq, wk, freqs, ck, cv):
        return torch.ops.unsloth_q21.qk_norm_rope_pack(
            q, k, v, wq, wk, torch.view_as_real(freqs), ck, cv, 1e-6, 1e-6
        )

    compiled = torch.compile(f, backend = "aot_eager", fullgraph = True, dynamic = True)
    for prefix in (5, 7):
        q, k, v, wq, wk, freqs, ck, cv = _inputs(prefix = prefix)
        got = compiled(q, k, v, wq, wk, freqs, ck, cv)
        stock = _stock_body(q, k, v, wq, wk, freqs, ck, cv, 1e-6)
        assert all(a.shape == b.shape and torch.equal(a, b) for a, b in zip(got, stock))


def test_patched_prepare_calls_the_prologue_hook():
    import inspect

    from core.inference import diffusion_qwenimage21_fused as qf

    src = inspect.getsource(qf._make_prepare)
    hook = src.index("qkrope.prepare(")
    assert src.index("value = value.unflatten(") < hook < src.index("query = attn.norm_q(query)")
    assert "if fast is not None:" in src[hook:]


def _hidden(
    dtype = torch.bfloat16,
    seq = 9,
    cuda = True,
    grad = False,
):
    from types import SimpleNamespace
    return SimpleNamespace(
        dtype = dtype, shape = (1, seq, 3 * D), dim = lambda: 3, is_cuda = cuda, requires_grad = grad
    )


def test_wants_needs_an_armed_marked_module_with_one_rope_row_per_token():
    attn = qmod.QwenImage21Attention(dim = 3 * D, heads = 3, dim_head = D).to(torch.bfloat16)
    freqs = _inputs()[5]
    assert not qk.wants(attn, _hidden(), freqs)  # nothing armed
    qk._ARMED[0] = (torch.bfloat16,)
    assert not qk.wants(attn, _hidden(), freqs)  # module not marked
    attn.__dict__[qk._MARK] = True
    assert qk.wants(attn, _hidden(), freqs)
    assert not qk.wants(attn, _hidden(cuda = False), freqs)
    assert not qk.wants(attn, _hidden(dtype = torch.float16), freqs)  # dtype not armed
    assert not qk.wants(attn, _hidden(seq = 10), freqs)  # RoPE rows != tokens
    assert not qk.wants(attn, _hidden(), freqs[None])  # per-row tables
    assert not qk.wants(attn, _hidden(), None)
    with torch.enable_grad():
        assert not qk.wants(attn, _hidden(grad = True), freqs)


@pytest.mark.parametrize("mode", [None, "extract", "cached"])
def test_helper_without_a_fused_record_reaches_the_prologue_hook(monkeypatch, mode):
    """Layer split / CFG replica / fp16: no fused QKV record, so the helper used to return the stock body before the
    hook (armed, logged, never launched). Now a marked module runs the stock projections, then ``prepare``; when that
    declines, the rest is the stock body op for op."""
    from core.inference import diffusion_qwenimage21_fused as qf

    torch.manual_seed(0)
    attn = qmod.QwenImage21Attention(dim = 3 * D, heads = 3, dim_head = D).to(torch.bfloat16)
    hs = torch.randn(1, 9, 3 * D, dtype = torch.bfloat16)
    freqs = _inputs()[5]
    stock_calls = []

    def stock(*a):
        stock_calls.append(a)
        return qmod._qwenimage21_prepare_qkv(*a)

    helper = qf._make_prepare(stock, qmod)

    def cache():
        c = qmod.QwenImage21KVLayerCache()
        if mode == "cached":
            g = torch.Generator().manual_seed(1)
            c.store(*(torch.randn(1, 4, 3, D, generator = g).to(torch.bfloat16) for _ in range(2)))
        return c

    write = slice(0, 4) if mode == "extract" else None
    ref_cache = cache() if mode else None
    ref = qmod._qwenimage21_prepare_qkv(attn, hs, freqs, ref_cache, mode, write)

    # not wanted: the stock helper, as before
    monkeypatch.setattr(qk, "wants", lambda *a: False)
    out = helper(attn, hs, freqs, cache() if mode else None, mode, write)
    assert len(stock_calls) == 1 and all(torch.equal(a, b) for a, b in zip(out[:3], ref[:3]))

    # wanted: the hook sees the stock projections; its result is returned as is
    seen = []
    sentinel = (hs, hs, hs, 9)
    monkeypatch.setattr(qk, "wants", lambda *a: True)
    monkeypatch.setattr(
        qk, "prepare", lambda attn_, q, k, v, *rest: seen.append((q, k, v, rest)) or sentinel
    )
    assert helper(attn, hs, freqs, cache() if mode else None, mode, write) is sentinel
    q, k, v, rest = seen[0]
    for got, lin in zip((q, k, v), (attn.to_q, attn.to_k, attn.to_v)):
        assert torch.equal(got, lin(hs).unflatten(-1, (-1, D)))
    assert rest[0] is freqs and rest[2] == mode
    assert len(stock_calls) == 1

    # wanted but declined: the stock body below the projections, bit for bit
    monkeypatch.setattr(qk, "prepare", lambda *a: None)
    got_cache = cache() if mode else None
    out = helper(attn, hs, freqs, got_cache, mode, write)
    assert len(stock_calls) == 1
    assert out[3] == ref[3] and all(torch.equal(a, b) for a, b in zip(out[:3], ref[:3]))
    if mode == "extract":
        assert torch.equal(got_cache.k, ref_cache.k) and torch.equal(got_cache.v, ref_cache.v)


def test_install_marks_nothing_when_the_helper_cannot_carry_the_hook(monkeypatch):
    from core.inference import diffusion_qwenimage21_fused as qf

    root = torch.nn.Sequential(qmod.QwenImage21Attention(dim = 3 * D, heads = 3, dim_head = D))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qk, "_triton_available", lambda: True)
    calls = []
    monkeypatch.setattr(qf, "_patch_prepare", lambda logger = None: calls.append(1) or False)
    monkeypatch.setattr(
        qk, "verdict", lambda *a: pytest.fail("verdict before the hook is in place")
    )
    assert qk.install_modules(root) == 0 and calls == [1]
    monkeypatch.setenv(qf.Q21_CONVROT_FUSED_ENV, "0")
    assert qk.install_modules(root) == 0 and calls == [1]
    assert not qk._MARKED and qk._ARMED[0] == ()


def test_registered_after_the_dense_fusion():
    from core.inference.diffusion_autoopt import patches as ap

    pre = [s.name for s in ap.specs(ap.STAGE_PRE_COMPILE)]
    assert pre.index("qwenimage21_dense_fused") < pre.index("qwenimage21_qkrope")
    spec = next(s for s in ap.specs() if s.name == "qwenimage21_qkrope")
    assert spec.env == qk.QK_ROPE_ENV and spec.classes == ("QwenImage21Transformer2DModel",)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_kernel_is_bit_identical_to_the_eager_chain(dtype):
    qk._VERDICTS.clear()
    found = qk.verdict(torch.device("cuda", torch.cuda.current_device()), dtype)
    assert found and found["exact"], found


@needs_cuda
@pytest.mark.parametrize("prefix", [37, 0, None])
@pytest.mark.parametrize("batch", [1, 2])
def test_op_engages_on_cuda_and_matches(prefix, batch):
    qk.register_ops()
    args = _inputs(batch = batch, seq = 300, heads = 4, prefix = prefix, device = "cuda")
    q, k, v, wq, wk, freqs, ck, cv = args
    before = qk.STATS["fused"]
    if prefix is None:
        got = torch.ops.unsloth_q21.qk_norm_rope(
            q, k, wq, wk, torch.view_as_real(freqs), 1e-6, 1e-6
        )
    else:
        got = torch.ops.unsloth_q21.qk_norm_rope_pack(
            q, k, v, wq, wk, torch.view_as_real(freqs), ck, cv, 1e-6, 1e-6
        )
    assert qk.STATS["fused"] == before + 1
    stock = _stock_body(q, k, v, wq, wk, freqs, ck, cv, 1e-6)
    assert all(torch.equal(a, b) for a, b in zip(got, stock))
