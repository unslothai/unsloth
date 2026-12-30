# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import unsloth  # noqa: F401
import unsloth.models.llama as llama_module
import unsloth.models.mistral as mistral_module
import unsloth.models.qwen3 as qwen3_module
import unsloth.utils.attention_dispatch as ad
from unsloth.utils.attention_dispatch import (
    SDPA,
    AttentionConfig,
    AttentionContext,
    run_attention,
)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim = -1)
    return torch.cat((-x2, x1), dim = -1)


def _rope_ref(
    Q,
    K,
    cos,
    sin,
    position_ids = None,
):
    pos = position_ids.reshape(Q.shape[0], -1)
    c = cos.squeeze()[pos][:, None].to(Q.dtype)
    s = sin.squeeze()[pos][:, None].to(Q.dtype)
    return Q * c + _rotate_half(Q) * s, K * c + _rotate_half(K) * s


def _rms_ref(layernorm, X, **_):
    var = X.float().pow(2).mean(-1, keepdim = True)
    return (X.float() * torch.rsqrt(var + layernorm.variance_epsilon)).to(
        X.dtype
    ) * layernorm.weight


def _rope_tables(head_dim, n = 64):
    inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype = torch.float64) / head_dim))
    freqs = torch.outer(torch.arange(n, dtype = torch.float64), inv)
    emb = torch.cat((freqs, freqs), dim = -1)
    return emb.cos(), emb.sin()


def _attention_module(
    arch,
    n_kv_heads,
    dropout = 0.0,
):
    torch.manual_seed(0)
    if arch == "llama":
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaAttention as Attn

        cfg = LlamaConfig(
            hidden_size = 32,
            num_attention_heads = 4,
            num_key_value_heads = n_kv_heads,
            intermediate_size = 64,
            num_hidden_layers = 1,
            vocab_size = 32,
        )
        forward = llama_module.LlamaAttention_fast_forward
    elif arch == "mistral":
        from transformers import MistralConfig
        from transformers.models.mistral.modeling_mistral import MistralAttention as Attn

        cfg = MistralConfig(
            hidden_size = 32,
            num_attention_heads = 4,
            num_key_value_heads = n_kv_heads,
            intermediate_size = 64,
            num_hidden_layers = 1,
            vocab_size = 32,
        )
        forward = mistral_module.MistralAttention_fast_forward
    else:
        from transformers import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention as Attn

        cfg = Qwen3Config(
            hidden_size = 32,
            num_attention_heads = 4,
            num_key_value_heads = n_kv_heads,
            head_dim = 8,
            intermediate_size = 64,
            num_hidden_layers = 1,
            vocab_size = 32,
        )
        forward = qwen3_module.Qwen3Attention_fast_forward
    cfg.attention_dropout = dropout
    cfg._attn_implementation = "sdpa"
    attn = Attn(cfg, layer_idx = 0).double().eval()
    if not hasattr(attn, "num_key_value_groups"):
        attn.num_key_value_groups = cfg.num_attention_heads // n_kv_heads
    if not hasattr(attn, "head_dim"):
        attn.head_dim = cfg.hidden_size // cfg.num_attention_heads
    if arch == "mistral":
        attn.rotary_emb = SimpleNamespace(
            extend_rope_embedding = lambda *a, **k: None,
            get_cached = lambda *a: _rope_tables(attn.head_dim),
        )
    return attn, forward


@pytest.fixture
def cpu_kernels(monkeypatch):
    monkeypatch.setattr(llama_module, "fast_rope_embedding", _rope_ref)
    monkeypatch.setattr(mistral_module, "fast_rope_embedding", _rope_ref)
    monkeypatch.setattr(qwen3_module, "fast_rope_embedding", _rope_ref)
    monkeypatch.setattr(qwen3_module, "fast_rms_layernorm", _rms_ref)
    monkeypatch.setattr(qwen3_module._qk_norm_rope, "QK_NORM_ROPE_ENABLED", False)
    monkeypatch.setattr(llama_module, "select_attention_backend", lambda *a, **k: SDPA)
    monkeypatch.setattr(qwen3_module, "select_attention_backend", lambda *a, **k: SDPA)
    ad._WINDOW_MASK_CACHE.clear()
    yield
    ad._WINDOW_MASK_CACHE.clear()


@pytest.mark.parametrize("arch", ["llama", "mistral", "qwen3"])
def test_attention_dropout_is_training_only(cpu_kernels, arch):
    attn, forward = _attention_module(arch, 2, dropout = 0.25)
    x = torch.randn(2, 8, 32, dtype = torch.float64)
    tables = _rope_tables(attn.head_dim)
    pos = torch.arange(8).expand(2, -1)

    def call(seed):
        torch.manual_seed(seed)
        return forward(attn, x, position_ids = pos, position_embeddings = tables)[0]

    with torch.no_grad():
        attn.train()
        first = call(1)
        torch.testing.assert_close(first, call(1))
        assert not torch.equal(first, call(2))
        attn.eval()
        torch.testing.assert_close(call(1), call(2))


@pytest.mark.parametrize("dropout", [0.0, 0.25])
@pytest.mark.parametrize("arch", ["llama", "mistral", "qwen3"])
def test_checkpoint_replay_takes_the_first_pass_route(cpu_kernels, monkeypatch, arch, dropout):
    attn, forward = _attention_module(arch, 2, dropout = dropout)
    attn.train()
    x = torch.randn(2, 8, 32, dtype = torch.float64)
    tables = _rope_tables(attn.head_dim)
    pos = torch.arange(8).expand(2, -1)
    mask = torch.ones(2, 8, dtype = torch.long)
    mask[0, :3] = 0
    calls = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def spy(Q, K, V, **kwargs):
        calls.append((K.shape[1], kwargs.get("enable_gqa", False), kwargs.get("dropout_p")))
        return sdpa(Q, K, V, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)

    def call(grad):
        torch.manual_seed(1)
        with torch.set_grad_enabled(grad):
            return forward(
                attn,
                x.detach().requires_grad_(grad),
                attention_mask = mask,
                position_ids = pos,
                position_embeddings = tables,
            )[0].detach()

    first, replay = call(False), call(True)
    torch.testing.assert_close(first, replay)
    assert [c[2] for c in calls] == [dropout or None] * 2
    if dropout:
        assert calls[0] == calls[1]


@pytest.mark.parametrize("rows", ["dense", "packed", "window"])
@pytest.mark.parametrize("arch", ["llama", "mistral", "qwen3"])
def test_layers_on_xformers_with_and_without_dropout(cpu_kernels, monkeypatch, arch, rows):
    from torch.utils.checkpoint import checkpoint

    if rows == "window" and arch != "mistral":
        pytest.skip("only Mistral has a window")
    # CPU tensors take the route of a card with xformers and no flash-attn.
    module = {"llama": llama_module, "mistral": mistral_module, "qwen3": qwen3_module}[arch]
    monkeypatch.setattr(module, "SDPA", ad.XFORMERS)
    monkeypatch.setattr(ad, "build_xformers_block_causal_mask", lambda *a, **k: None)
    monkeypatch.setattr(ad, "move_xformers_attention_bias", lambda bias, device: bias)
    kernel_calls = []

    def kernel(Q, K, V, **kwargs):
        kernel_calls.append(kwargs)
        return Q + V

    monkeypatch.setattr(ad, "xformers_attention", kernel)
    x = torch.randn(1, 12, 32, dtype = torch.float64)
    packed = rows == "packed"
    pos = torch.cat([torch.arange(5), torch.arange(7)]) if packed else torch.arange(12)
    extra = {"packed_seq_lengths": torch.tensor([5, 7], dtype = torch.int32)} if packed else {}

    def grads(dropout, checkpointed):
        attn, forward = _attention_module(arch, 2, dropout = dropout)
        attn.train()
        attn.config.sliding_window = 4 if rows == "window" else None
        tables = _rope_tables(attn.head_dim)

        def layer(h):
            return h + forward(attn, h, position_ids = pos[None], position_embeddings = tables, **extra)[0]  # fmt: skip

        kernel_calls.clear()
        torch.manual_seed(1)
        hidden = x.clone().requires_grad_()
        out = hidden
        for _ in range(3):
            out = checkpoint(layer, out, use_reentrant = True) if checkpointed else layer(out)
        out.square().sum().backward()
        return len(kernel_calls), [out.detach(), hidden.grad, *(p.grad for p in attn.parameters())]

    assert grads(0.0, False)[0] == 3
    assert grads(0.0, True)[0] == 6
    calls, plain = grads(0.25, False)
    replayed_calls, replayed = grads(0.25, True)
    assert calls == replayed_calls == 0
    torch.testing.assert_close(replayed, plain)


@pytest.mark.parametrize("arch", ["llama", "mistral", "qwen3"])
def test_config_dropout_is_ignored_and_named_once(monkeypatch, capsys, arch):
    attn, forward = _attention_module(arch, 2, dropout = 0.25)
    monkeypatch.setattr(type(attn), "forward", forward)
    model = torch.nn.Sequential(attn)
    ad.ignore_config_dropout(model)
    assert attn.attention_dropout == 0.0 and attn.config.attention_dropout == 0.25

    main = True
    trainer = SimpleNamespace(model = model, is_world_process_zero = lambda: main)
    ad.note_ignored_dropout(trainer)
    assert "attention_dropout = 0.25" in capsys.readouterr().out
    ad.note_ignored_dropout(trainer)
    assert capsys.readouterr().out == ""
    model._unsloth_ignored_attention_dropout, main = 0.25, False
    ad.note_ignored_dropout(trainer)
    assert capsys.readouterr().out == ""


def test_other_attention_keeps_its_config_dropout(monkeypatch):
    attn, _ = _attention_module("llama", 2, dropout = 0.25)
    monkeypatch.setattr(type(attn), "forward", lambda self, x: x)
    model = torch.nn.Sequential(attn)
    ad.ignore_config_dropout(model)
    assert attn.attention_dropout == 0.25
    ad.note_ignored_dropout(SimpleNamespace(model = model))


def test_ring_context_parallel_refuses_dropout(monkeypatch):
    monkeypatch.setattr(ad, "_ring_attention_active", lambda: True)
    assert ad.select_attention_backend(False, 0.0) == SDPA
    with pytest.raises(ValueError, match = "attention dropout"):
        ad.select_attention_backend(False, 0.1)


def test_every_backend_gets_the_dropout_and_none_without():
    config = ad.AttentionConfig(
        backend = SDPA, n_kv_heads = 2, n_groups = 2, flash_dense_kwargs = {"causal": True}
    )
    assert config.with_dropout(0.0).flash_dense_kwargs == {"causal": True}
    assert config.sdpa_kwargs is None and config.xformers_kwargs is None
    config.with_dropout(0.1)
    assert config.flash_dense_kwargs == {"causal": True, "dropout_p": 0.1}
    assert config.flash_varlen_kwargs == config.sdpa_kwargs == {"dropout_p": 0.1}
    assert config.xformers_kwargs == {"p": 0.1}


@pytest.mark.parametrize("arch", ["llama", "qwen3"])
@pytest.mark.parametrize("n_kv_heads", [4, 2], ids = ["mha", "gqa"])
@pytest.mark.parametrize("split", [(3, 2), (1, 4), (4, 1), (2, 2, 1)])
def test_cached_suffix_matches_single_call(cpu_kernels, arch, n_kv_heads, split):
    attn, forward = _attention_module(arch, n_kv_heads)
    total = sum(split)
    torch.manual_seed(1)
    x = torch.randn(1, total, 32, dtype = torch.float64)
    cos, sin = _rope_tables(attn.head_dim)
    pos = torch.arange(total)[None]
    with torch.no_grad():
        full, _, _ = forward(
            attn, x, position_ids = pos, position_embeddings = (cos, sin), use_cache = True
        )
        cache, outs, start = None, [], 0
        for n in split:
            out, _, cache = forward(
                attn,
                x[:, start : start + n],
                position_ids = pos[:, start : start + n],
                past_key_value = cache,
                position_embeddings = (cos, sin),
                use_cache = True,
            )
            outs.append(out)
            start += n
    torch.testing.assert_close(torch.cat(outs, dim = 1), full, rtol = 0, atol = 1e-12)


def _ref_attention(
    Q,
    K,
    V,
    n_groups,
    q_offset,
    filled,
    window = None,
):
    K = K.repeat_interleave(n_groups, dim = 1)
    V = V.repeat_interleave(n_groups, dim = 1)
    q_len, k_len = Q.shape[-2], K.shape[-2]
    q_pos = torch.arange(q_offset, q_offset + q_len)[:, None]
    k_pos = torch.arange(k_len)[None, :]
    keep = (k_pos <= q_pos) & (k_pos < filled)
    if window is not None:
        keep &= k_pos > q_pos - window
    scores = (Q @ K.transpose(-1, -2)) / Q.shape[-1] ** 0.5
    scores = scores.masked_fill(~keep, float("-inf"))
    return (scores.softmax(-1) @ V).transpose(1, 2)


def _dispatch(
    Q,
    K,
    V,
    n_groups,
    filled,
    window = None,
    training = False,
):
    bsz, n_heads, q_len, head_dim = Q.shape
    config = AttentionConfig(backend = SDPA, n_kv_heads = n_heads // n_groups, n_groups = n_groups)
    context = AttentionContext(
        bsz = bsz,
        q_len = q_len,
        kv_seq_len = filled,
        n_heads = n_heads,
        head_dim = head_dim,
        requires_grad = Q.requires_grad,
        seq_info = None,
        training = training,
        attention_mask = None,
        causal_mask = None,
        sliding_window = window,
    )
    return run_attention(config = config, context = context, Q = Q, K = K, V = V)


def _qkv(
    q_len,
    k_len,
    n_groups,
    requires_grad = False,
):
    torch.manual_seed(2)
    n_heads, head_dim = 4, 8
    Q = torch.randn(1, n_heads, q_len, head_dim, dtype = torch.float64)
    K = torch.randn(1, n_heads // n_groups, k_len, head_dim, dtype = torch.float64)
    V = torch.randn(1, n_heads // n_groups, k_len, head_dim, dtype = torch.float64)
    return [t.requires_grad_(requires_grad) for t in (Q, K, V)]


@pytest.mark.parametrize("n_groups", [1, 2])
@pytest.mark.parametrize(
    "q_len, k_len, filled, window",
    [
        (2, 5, 5, None),
        (3, 8, 8, 4),
        (2, 8, 5, None),
        (2, 8, 6, 3),
        (1, 8, 5, None),
        (1, 8, 6, 3),
        (2, 8, 2, None),
        (1, 8, 1, None),
    ],
)
def test_dispatcher_places_queries_at_the_filled_end(n_groups, q_len, k_len, filled, window):
    ad._WINDOW_MASK_CACHE.clear()
    Q, K, V = _qkv(q_len, k_len, n_groups, requires_grad = True)
    out = _dispatch(Q, K, V, n_groups, filled, window, training = True)
    ref = _ref_attention(Q, K, V, n_groups, filled - q_len, filled, window)
    torch.testing.assert_close(out, ref, rtol = 0, atol = 1e-12)
    grads = torch.autograd.grad(out.sum(), (Q, K, V))
    ref_grads = torch.autograd.grad(ref.sum(), (Q, K, V))
    for g, r in zip(grads, ref_grads):
        torch.testing.assert_close(g, r, rtol = 0, atol = 1e-12)
    # Unwritten spare columns are never read.
    if filled < k_len:
        assert grads[1][..., filled:, :].abs().max().item() == 0.0
    ad._WINDOW_MASK_CACHE.clear()


def test_window_mask_cache_keys_on_the_offset():
    ad._WINDOW_MASK_CACHE.clear()
    cpu = torch.device("cpu")
    a = ad._windowed_causal_mask(2, 8, 3, cpu, 3)
    b = ad._windowed_causal_mask(2, 8, 3, cpu, 4)
    assert a is not b and not torch.equal(a, b)
    assert ad._windowed_causal_mask(2, 8, 3, cpu, 4) is b
    assert torch.equal(
        ad._windowed_causal_mask(2, 8, 3, cpu), ad._windowed_causal_mask(2, 8, 3, cpu, 6)
    )
    ad._WINDOW_MASK_CACHE.clear()


@pytest.mark.parametrize("n_groups", [1, 2])
@pytest.mark.parametrize(
    "q_len, k_len, window, kwargs",
    [
        (6, 6, None, {"attn_mask": None, "is_causal": True}),
        (1, 6, None, {"attn_mask": None, "is_causal": False}),
        (1, 6, 8, {"attn_mask": None, "is_causal": False}),
    ],
)
def test_hot_paths_build_no_mask(monkeypatch, n_groups, q_len, k_len, window, kwargs):
    calls = []
    real = ad._windowed_causal_mask

    def spy(*a, **k):
        calls.append(a)
        return real(*a, **k)

    seen = []
    real_sdpa = ad._inference_sdpa

    def sdpa_spy(*a, **k):
        seen.append({"attn_mask": k.get("attn_mask"), "is_causal": k.get("is_causal")})
        return real_sdpa(*a, **k)

    monkeypatch.setattr(ad, "_windowed_causal_mask", spy)
    monkeypatch.setattr(ad, "_inference_sdpa", sdpa_spy)
    Q, K, V = _qkv(q_len, k_len, n_groups)
    out = _dispatch(Q, K, V, n_groups, k_len, window)
    assert calls == []
    assert seen == [kwargs]
    ref = _ref_attention(Q, K, V, n_groups, k_len - q_len, k_len, window)
    torch.testing.assert_close(out, ref, rtol = 0, atol = 1e-12)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("window", [None, 4])
def test_compiled_suffix_keeps_marked_lengths_dynamic(training, window):
    # A cached mask makes the trace guard on its Python params: marked dims then raise.
    from torch._dynamo.backends.registry import lookup_backend

    torch._dynamo.reset()
    ad._WINDOW_MASK_CACHE.clear()
    graphs = []
    aot = lookup_backend("aot_eager")

    def backend(gm, example_inputs):
        graphs.append(gm)
        return aot(gm, example_inputs)

    def forward(Q, K, V):
        return _dispatch(Q, K, V, 1, K.shape[-2], window, training = training)

    compiled = torch.compile(forward, backend = backend, fullgraph = True, dynamic = True)
    try:
        with torch.set_grad_enabled(training):
            forward(*_qkv(3, 11, 1, requires_grad = training))
            for q_len, k_len in ((3, 11), (3, 11), (4, 13), (5, 17)):
                Q, K, V = _qkv(q_len, k_len, 1, requires_grad = training)
                for t in (Q, K, V):
                    torch._dynamo.mark_dynamic(t, 2)
                out = compiled(Q, K, V)
                ref = _ref_attention(Q, K, V, 1, k_len - q_len, k_len, window)
                torch.testing.assert_close(out, ref, rtol = 0, atol = 1e-12)
                if training:
                    got = torch.autograd.grad(out.sum(), (Q, K, V))
                    want = torch.autograd.grad(ref.sum(), (Q, K, V))
                    for a, b in zip(got, want):
                        torch.testing.assert_close(a, b, rtol = 0, atol = 1e-10)
    finally:
        torch._dynamo.reset()
        ad._WINDOW_MASK_CACHE.clear()
    assert len(graphs) <= 2


@pytest.mark.skipif(getattr(ad, "_CausalBias", None) is None, reason = "torch has no CausalBias")
def test_lower_right_bias_matches_the_dense_suffix_mask():
    cpu = torch.device("cpu")
    for q_len, k_len in ((3, 11), (1, 7), (5, 5)):
        bias = ad.causal_lower_right(q_len, k_len)
        dense = ad._build_windowed_causal_mask(q_len, k_len, None, cpu, k_len - q_len)
        assert torch.equal(bias._materialize(cpu), dense[0, 0])
    # Off CUDA (no Flash / mem-efficient kernel to keep) the dense mask stays.
    Q, K, V = _qkv(3, 11, 1)
    assert ad._lower_right_causal_bias(Q, K, V, False, 0.0) is None


_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


def _cuda_qkv(
    q_len,
    k_len,
    n_groups,
    dtype,
    requires_grad = False,
):
    torch.manual_seed(3)
    n_heads, head_dim = 4, 64
    shapes = ((n_heads, q_len), (n_heads // n_groups, k_len), (n_heads // n_groups, k_len))
    return [
        torch.randn(2, h, n, head_dim, device = "cuda", dtype = dtype).requires_grad_(requires_grad)
        for h, n in shapes
    ]


@_needs_cuda
@pytest.mark.parametrize("n_groups", [1, 2])
@pytest.mark.parametrize("training", [False, True])
def test_cuda_flash_only_rectangular_suffix(n_groups, training):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if not torch.backends.cuda.is_flash_attention_available():
        pytest.skip(reason = "torch built without Flash SDPA: nothing to keep eligible")
    Q, K, V = _cuda_qkv(3, 11, n_groups, torch.float16, requires_grad = training)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.set_grad_enabled(training):
        try:
            out = _dispatch(Q, K, V, n_groups, 11, None, training = training)
        except RuntimeError as error:
            if "No available kernel" in str(error) and torch.cuda.get_device_capability() < (8, 0):
                pytest.skip(reason = "Flash SDPA needs SM80+: pre-Ampere has no Flash kernel to keep")
            raise
        ref = _ref_attention(*(t.double().cpu() for t in (Q, K, V)), n_groups, 8, 11)
        torch.testing.assert_close(out.double().cpu(), ref, rtol = 0, atol = 2e-3)
        if training:
            out.float().sum().backward()
            assert all(torch.isfinite(t.grad).all() for t in (Q, K, V))


@_needs_cuda
@pytest.mark.parametrize("window", [None, 4])
@pytest.mark.parametrize("filled", [11, 9])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_cuda_suffix_matches_reference(window, filled, dtype):
    ad._WINDOW_MASK_CACHE.clear()
    Q, K, V = _cuda_qkv(3, 11, 2, dtype, requires_grad = True)
    out = _dispatch(Q, K, V, 2, filled, window, training = True)
    ref_in = [t.detach().double().cpu().requires_grad_(True) for t in (Q, K, V)]
    ref = _ref_attention(*ref_in, 2, filled - 3, filled, window)
    tol = 2e-3 if dtype == torch.float16 else 1e-4
    torch.testing.assert_close(out.double().cpu(), ref, rtol = 0, atol = tol)
    grad = torch.randn_like(ref)
    got = torch.autograd.grad(out, (Q, K, V), grad.to(out))
    want = torch.autograd.grad(ref, ref_in, grad)
    for a, b in zip(got, want):
        torch.testing.assert_close(a.double().cpu(), b, rtol = 0, atol = 10 * tol)
    ad._WINDOW_MASK_CACHE.clear()


@_needs_cuda
@pytest.mark.parametrize("window", [None, 4])
def test_cuda_graph_capture_owns_its_suffix_mask(window):
    # Replay reads the captured mask's address; a later shape must not free it.
    ad._WINDOW_MASK_CACHE.clear()
    Q, K, V = _cuda_qkv(3, 11, 1, torch.float16)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(side):
        for _ in range(3):
            _dispatch(Q, K, V, 1, 9, window)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph):
        out = _dispatch(Q, K, V, 1, 9, window)
    with torch.no_grad():
        for _ in range(3):
            # A new shape evicts the cache; scribble over freed memory before replaying.
            _dispatch(*_cuda_qkv(4, 13, 1, torch.float16), 1, 13, window)
            junk = torch.zeros(64 << 20, dtype = torch.uint8, device = "cuda")
            del junk
            for t in (Q, K, V):
                t.normal_()
            graph.replay()
            ref = _dispatch(Q, K, V, 1, 9, window)
            torch.testing.assert_close(out, ref, rtol = 0, atol = 2e-3)
    ad._WINDOW_MASK_CACHE.clear()


@_needs_cuda
def test_cuda_suffix_takes_the_bias_and_rocm_keeps_the_dense_mask(monkeypatch):
    Q, K, V = _cuda_qkv(3, 11, 1, torch.float16)
    bias = ad._lower_right_causal_bias(Q, K, V, False, 0.0)
    if torch.version.hip is None and torch.cuda.get_device_capability() >= (8, 0):
        assert isinstance(bias, ad._CausalBias)
    monkeypatch.setattr(ad, "_LOWER_RIGHT_BIAS_OK", False)
    assert ad._lower_right_causal_bias(Q, K, V, False, 0.0) is None
