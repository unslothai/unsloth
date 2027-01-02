# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import importlib
import inspect
import types

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import unsloth  # noqa: F401
from unsloth.models import _block_compile as bc
from unsloth.models import _gdn_op as go
from unsloth_zoo.temporary_patches import gdn_causal_conv1d as gcc


@pytest.fixture(autouse = True)
def _own_ops():
    # test_gdn_conv_op_routing.py imports _gdn_op a second time, which registers the ops for its copy.
    importlib.reload(go)


def _seq_idx_from_lengths(
    *lengths,
    device = "cpu",
    dtype = torch.int32,
):
    parts = [torch.full((n,), i, device = device, dtype = dtype) for i, n in enumerate(lengths)]
    return torch.cat(parts, dim = 0).unsqueeze(0)


def _install_cpu_zoo_launchers(monkeypatch, seen):
    def _launch_fwd(
        x_btd,
        weight,
        bias,
        activation,
        seq_idx = None,
        pad_negative = False,
    ):
        seen.append(
            (
                "fwd",
                tuple(x_btd.shape),
                x_btd.stride(-1) == 1,
                None
                if seq_idx is None
                else (tuple(seq_idx.shape), seq_idx.dtype, seq_idx.is_contiguous()),
                activation,
            )
        )
        with torch.no_grad():
            y_bdt = gcc._causal_conv1d_reference_seq_idx(
                x_btd.detach().transpose(1, 2),
                weight.detach(),
                None if bias is None else bias.detach(),
                activation,
                seq_idx,
                pad_negative = pad_negative,
            )
        return y_bdt.transpose(1, 2).contiguous()

    def _launch_bwd(
        x_btd,
        weight,
        bias,
        dy_btd,
        activation,
        need_dx,
        need_dw,
        need_db,
        seq_idx = None,
        pad_negative = False,
    ):
        seen.append(("bwd", tuple(x_btd.shape), need_dx, need_dw))
        x_f = x_btd.detach().transpose(1, 2).float()
        w_f = weight.detach().float()
        dy_f = dy_btd.detach().transpose(1, 2).float()
        W_k, T_len = w_f.shape[-1], x_f.shape[-1]
        P = W_k - 1
        xp = torch.nn.functional.pad(x_f, (P, 0))
        if seq_idx is None:
            same_list = [torch.ones(x_f.shape[0], 1, T_len) for _ in range(W_k)]
        else:
            sp = torch.nn.functional.pad(seq_idx.to(torch.int64), (P, 0), value = -1)
            cur = sp[:, P:]
            same_list = [(sp[:, j : j + T_len] == cur).unsqueeze(1).float() for j in range(W_k)]
        u = sum(xp[:, :, j : j + T_len] * w_f[:, j, None] * same_list[j] for j in range(W_k))
        if bias is not None:
            u = u + bias.detach().float()[:, None]
        if activation in ("silu", "swish"):
            sig = torch.sigmoid(u)
            g_u = dy_f * sig * (1.0 + u * (1.0 - sig))
        else:
            g_u = dy_f
        if pad_negative and seq_idx is not None:
            g_u = g_u * (seq_idx.to(torch.int64) >= 0).unsqueeze(1).float()
        dx = None
        if need_dx:
            dxp = torch.zeros_like(xp)
            for j in range(W_k):
                dxp[:, :, j : j + T_len] += g_u * w_f[:, j, None] * same_list[j]
            dx = dxp[:, :, P:].to(x_btd.dtype).transpose(1, 2).contiguous()
        dw = None
        if need_dw:
            dw = torch.stack(
                [
                    (g_u * xp[:, :, j : j + T_len] * same_list[j]).sum(dim = (0, 2))
                    for j in range(W_k)
                ],
                dim = -1,
            ).to(weight.dtype)
        return dx, dw, None

    fake_zoo = types.SimpleNamespace(
        _launch_fwd = _launch_fwd,
        _launch_bwd = _launch_bwd,
        _eligible = lambda x, weight, bias, activation, seq_idx = None: (
            bias is None
            and x.dim() == 3
            and weight.dim() == 2
            and weight.shape[0] == x.shape[1]
            and 1 <= weight.shape[1] <= 4
            and activation in (None, "silu", "swish")
            and (seq_idx is None or seq_idx.device == x.device)
        ),
    )
    monkeypatch.setattr(go, "_zoo_conv", lambda: fake_zoo)
    monkeypatch.setattr(go, "_ZOO_CONV", [fake_zoo])
    monkeypatch.setitem(go._CONV_OK, (torch.device("cpu"), torch.bfloat16), True)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_k: contextlib.nullcontext())


def test_custom_op_seq_idx_registered_and_fake_tensor_ready(monkeypatch):
    assert hasattr(torch.ops.unsloth, "gdn_causal_conv1d_seq_idx")
    assert hasattr(torch.ops.unsloth, "gdn_causal_conv1d_seq_idx_bwd")

    monkeypatch.setattr(go, "_ZOO_CONV", [gcc])
    monkeypatch.setitem(go._CONV_OK, (torch.device("cuda", 0), torch.bfloat16), True)

    with FakeTensorMode():
        cuda0 = torch.device("cuda", 0)
        x_bdt = torch.empty(1, 16, 12, dtype = torch.bfloat16, device = cuda0)
        w = torch.empty(16, 4, dtype = torch.bfloat16, device = cuda0)
        seq_idx = torch.empty(1, 12, dtype = torch.int32, device = cuda0)
        assert go.conv_op_ready(x_bdt, w, None, "silu", seq_idx)
        assert go.conv_op_ready(x_bdt, w, None, None, seq_idx.to(torch.int64))
        assert not go.conv_op_ready(
            x_bdt, w, None, "silu", torch.empty(2, 12, dtype = torch.int32, device = cuda0)
        )
        assert not go.conv_op_ready(
            x_bdt, w, None, "silu", torch.empty(1, 12, dtype = torch.float32, device = cuda0)
        )
        assert not go.conv_op_ready(
            x_bdt, w, None, "silu", torch.empty(1, 12, dtype = torch.bool, device = cuda0)
        )
        assert not go.conv_op_ready(
            x_bdt, w, None, "silu", torch.empty(1, 12, dtype = torch.int32, device = "cpu")
        )
        assert not go.conv_op_ready(
            x_bdt,
            w,
            torch.empty(16, dtype = torch.bfloat16, device = cuda0),
            "silu",
            seq_idx,
        )

        x_cpu = torch.empty(1, 12, 16, dtype = torch.bfloat16, requires_grad = True)
        w_cpu = torch.empty(16, 4, dtype = torch.bfloat16, requires_grad = True)
        s_cpu = torch.empty(1, 12, dtype = torch.int32)
        y = torch.ops.unsloth.gdn_causal_conv1d_seq_idx(x_cpu, w_cpu, s_cpu, True)
        assert y.shape == (1, 12, 16) and y.dtype == torch.bfloat16
        dx, dw = torch.autograd.grad(y, (x_cpu, w_cpu), torch.empty_like(y))
        assert dx.shape == x_cpu.shape and dw.shape == w_cpu.shape


def test_packed_seq_idx_routes_to_channel_last_op_with_zero_cross_doc_leakage(monkeypatch):
    assert hasattr(torch.ops.unsloth, "gdn_causal_conv1d_seq_idx")
    seen = []
    _install_cpu_zoo_launchers(monkeypatch, seen)
    monkeypatch.setattr(bc, "_IN_BLOCK", [1])

    bc._GDN_STATS["conv_op"] = 0
    bc._GDN_STATS["conv_torch"] = 0
    adapter = bc._causal_conv1d_adapter(gcc._causal_conv1d_any, go._causal_depthwise_conv)

    D, T0, T1 = 16, 5, 7
    T = T0 + T1
    g = torch.Generator().manual_seed(0)
    x_btd = torch.randn(1, T, D, generator = g, dtype = torch.bfloat16, requires_grad = True)
    w = torch.randn(D, 4, generator = g, dtype = torch.bfloat16, requires_grad = True)
    seq_idx = _seq_idx_from_lengths(T0, T1, dtype = torch.int16)

    def block(x_in, w_in):
        return adapter(
            x_in.transpose(1, 2),
            w_in,
            None,
            activation = "silu",
            seq_idx = seq_idx,
            cu_seq_lens_q = torch.tensor([0, T0, T], dtype = torch.int32),
        ).transpose(1, 2)

    compiled = torch.compile(block, backend = "aot_eager", fullgraph = True)
    y = compiled(x_btd, w)
    assert any(
        ev[0] == "fwd"
        and ev[1] == (1, T, D)
        and ev[3] == ((1, T), torch.int64, True)
        and ev[4] == "silu"
        for ev in seen
    ), seen
    assert bc.get_gdn_stats()["conv_op"] >= 1 and bc.get_gdn_stats()["conv_torch"] == 0

    x_perturbed = x_btd.detach().clone()
    x_perturbed[:, :T0, :] += 50.0
    y_perturbed = compiled(x_perturbed.requires_grad_(True), w)
    assert torch.equal(y[:, T0:, :], y_perturbed[:, T0:, :])

    loss_doc0 = y[:, :T0, :].float().square().sum()
    dx, dw = torch.autograd.grad(loss_doc0, (x_btd, w))
    assert any(ev[0] == "bwd" and ev[2] is True and ev[3] is True for ev in seen)
    assert float(dx[:, T0:, :].abs().max()) == 0.0
    assert float(dx[:, :T0, :].abs().sum()) > 0.0 and float(dw.abs().sum()) > 0.0

    bad_seq_idx = torch.zeros(2, T, dtype = torch.int32)
    with pytest.raises(ValueError, match = "seq_idx"):
        torch.compile(
            lambda xin: adapter(
                xin.transpose(1, 2), w, None, activation = "silu", seq_idx = bad_seq_idx
            ),
            backend = "aot_eager",
        )(x_btd)


@pytest.mark.parametrize("dilation", [1, 2])
def test_torch_depthwise_fallback_masks_seq_idx_boundaries(monkeypatch, dilation):
    monkeypatch.setattr(bc, "_IN_BLOCK", [1])
    monkeypatch.setattr(go, "conv_op_ready", lambda *a, **k: False)
    bc._GDN_STATS["conv_op"] = 0
    bc._GDN_STATS["conv_torch"] = 0
    adapter = bc._causal_conv1d_adapter(gcc._causal_conv1d_any, go._causal_depthwise_conv)

    D, T0, T1 = 12, 6, 7
    T = T0 + T1
    g = torch.Generator().manual_seed(4)
    x = torch.randn(1, D, T, generator = g, dtype = torch.bfloat16, requires_grad = True)
    w = torch.randn(D, 4, generator = g, dtype = torch.bfloat16, requires_grad = True)
    b = torch.randn(D, generator = g, dtype = torch.bfloat16, requires_grad = True)
    seq_idx = _seq_idx_from_lengths(T0, T1)

    compiled = torch.compile(
        lambda xin, win, bin_: adapter(
            xin, win, bin_, activation = "silu", seq_idx = seq_idx, dilation = dilation
        ),
        backend = "aot_eager",
        fullgraph = True,
    )
    got = compiled(x, w, b)
    assert bc.get_gdn_stats()["conv_torch"] >= 1

    xr = x.detach().float().requires_grad_(True)
    wr = w.detach().float().requires_grad_(True)
    br = b.detach().float().requires_grad_(True)
    want = gcc._causal_conv1d_reference_seq_idx(xr, wr, br, "silu", seq_idx, dilation = dilation).to(
        torch.bfloat16
    )
    torch.testing.assert_close(got, want, rtol = 1e-2, atol = 1e-2)
    dy = torch.randn_like(got)
    for g_got, g_want in zip(
        torch.autograd.grad(got, (x, w, b), dy),
        torch.autograd.grad(want, (xr, wr, br), dy),
    ):
        torch.testing.assert_close(g_got.float(), g_want.float(), rtol = 1e-2, atol = 1e-2)


def test_route_gdn_instance_routes_per_instance_varlen_wrapped_conv(monkeypatch):
    seen = []

    def raw_conv(
        hidden_states,
        weight,
        bias = None,
        activation = None,
        **kwargs,
    ):
        seen.append(("raw", kwargs.get("seq_idx") is not None))
        return hidden_states

    class DummyGDN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.causal_conv1d_fn = raw_conv
            self._unsloth_varlen = (
                torch.tensor([0, 3, 6], dtype = torch.int32),
                _seq_idx_from_lengths(3, 3),
            )

        def forward(self, x):
            return self.causal_conv1d_fn(x, self.weight, None, activation = "silu")

    gdn = DummyGDN()
    gdn.weight = torch.nn.Parameter(torch.ones(8, 4, dtype = torch.bfloat16))
    orig = gdn.causal_conv1d_fn
    gdn._unsloth_varlen_orig_conv = orig

    def conv_fn(
        *args,
        _orig = orig,
        _module = gdn,
        **kwargs,
    ):
        varlen = getattr(_module, "_unsloth_varlen", None)
        if varlen is not None and kwargs.get("seq_idx") is None:
            _module._unsloth_varlen_conv_hit = True
            kwargs["seq_idx"] = varlen[1]
        return _orig(*args, **kwargs)

    gdn.causal_conv1d_fn = conv_fn
    gdn._unsloth_varlen_wrapped = True

    monkeypatch.setattr(go, "conv_op_ready", lambda *a, **k: True)
    bc._route_gdn_instance(gdn)
    inner = gdn.causal_conv1d_fn.__kwdefaults__["_orig"]
    assert getattr(inner, "_unsloth_block_adapter", False)

    monkeypatch.setattr(bc, "_IN_BLOCK", [1])
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        torch.ops.unsloth,
        "gdn_causal_conv1d_seq_idx",
        lambda x_btd, w, s, silu: (
            seen.append(("op_seq_idx", tuple(x_btd.shape), tuple(s.shape))) or x_btd
        ),
    )
    x = torch.zeros(1, 8, 6, dtype = torch.bfloat16)
    gdn(x)
    assert getattr(gdn, "_unsloth_varlen_conv_hit", False)
    assert seen == [("op_seq_idx", (1, 6, 8), (1, 6))]


def test_real_qwen3_5_hybrid_packing_plus_block_compile_uses_conv_op(monkeypatch):
    q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from unsloth.utils import packing as upack

    if hasattr(q35, "chunk_gated_delta_rule"):
        pytest.skip("this transformers takes the scan from fla itself, not through its kernels hub")
    monkeypatch.setenv("UNSLOTH_EXPERIMENTAL_HYBRID_PACKING", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    gcc.patch_gdn_causal_conv1d()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # On CPU without CUDA FLA, bind a distinct `implementation` closure cell on torch_chunk_gated_delta_rule.
    orig_chunk = q35.torch_chunk_gated_delta_rule
    closure = upack._hub_closure(orig_chunk)
    torch_chunk_fn = closure.get("torch_function", orig_chunk)

    def _cpu_varlen_chunk(
        query,
        key,
        value,
        g,
        beta,
        initial_state = None,
        output_final_state = False,
        use_qk_l2norm_in_kernel = True,
        cu_seqlens = None,
    ):
        if cu_seqlens is None:
            return torch_chunk_fn(
                query,
                key,
                value,
                g = g,
                beta = beta,
                initial_state = initial_state,
                output_final_state = output_final_state,
                use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel,
            )
        outs = []
        pts = cu_seqlens.tolist()
        for s, e in zip(pts[:-1], pts[1:]):
            if e > s:
                o, _ = torch_chunk_fn(
                    query[:, s:e],
                    key[:, s:e],
                    value[:, s:e],
                    g = g[:, s:e],
                    beta = beta[:, s:e],
                    initial_state = None,
                    output_final_state = False,
                    use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel,
                )
                outs.append(o)
        return torch.cat(outs, dim = 1), None

    def _make_hub_scan(torch_function, implementation):
        applicable_params = (
            "query",
            "key",
            "value",
            "g",
            "beta",
            "initial_state",
            "output_final_state",
            "use_qk_l2norm_in_kernel",
            "cu_seqlens",
        )

        def wrapped(*args, **kwargs):
            _ = (torch_function, applicable_params)
            kept = {k: v for k, v in kwargs.items() if k in applicable_params}
            return implementation(*args, **kept)

        return wrapped

    monkeypatch.setattr(
        q35, "torch_chunk_gated_delta_rule", _make_hub_scan(torch_chunk_fn, _cpu_varlen_chunk)
    )
    cfg = Qwen3_5TextConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        linear_conv_kernel_dim = 4,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
        linear_num_key_heads = 2,
        linear_num_value_heads = 2,
        layer_types = ["linear_attention", "full_attention"],
    )
    cfg._attn_implementation = "sdpa"
    model = q35.Qwen3_5TextModel(cfg).to(torch.bfloat16).train()
    assert upack.patch_hybrid_linear_attention_varlen(model) is True

    gdn = model.layers[0].linear_attn
    monkeypatch.setattr(go, "conv_op_ready", lambda *a, **k: True)
    # The trained compiled copy has no wrappers around this forward.
    monkeypatch.setattr(type(gdn), "forward", inspect.unwrap(type(gdn).forward))
    bc._route_gdn_instance(gdn)

    op_calls = []

    def fake_seq_idx_op(x_btd, weight, seq_idx, silu):
        op_calls.append((tuple(x_btd.shape), tuple(seq_idx.shape), silu))
        out = gcc._causal_conv1d_reference_seq_idx(
            x_btd.transpose(1, 2), weight, None, "silu" if silu else None, seq_idx
        )
        return out.transpose(1, 2).contiguous()

    monkeypatch.setattr(bc, "_IN_BLOCK", [1])
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(torch.ops.unsloth, "gdn_causal_conv1d_seq_idx", fake_seq_idx_op)

    cu = torch.tensor([0, 4, 9], dtype = torch.int32)
    seq_idx = _seq_idx_from_lengths(4, 5)
    gdn._unsloth_varlen = (cu, seq_idx)
    h = torch.randn(1, 9, 64, dtype = torch.bfloat16, requires_grad = True)
    out = gdn(h)
    assert out.shape == (1, 9, 64)
    assert len(op_calls) == 1 and op_calls[0][1] == (1, 9) and op_calls[0][2] is True
    assert getattr(gdn, "_unsloth_varlen_kwargs_hit", False) or getattr(
        gdn, "_unsloth_varlen_conv_hit", False
    )
