# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen3 encoder layers with the fp32 residual stream of diffusion_te_fp32's ``fp16`` mode and a quarter of the kernel
launches: residual add + RMSNorm, SwiGLU, and Q / K norm + RoPE + transpose are one Triton kernel each, and a key head
serves its query heads without a copy. On an RTX Spark one FLUX.2 klein 4B encode takes 57 ms, the stock bf16 layers 78.

The norms and matmuls stay module calls, so offload hooks still see them. ``ready`` compares the kernels with plain
PyTorch on the card before the first encode, which also compiles them."""

from __future__ import annotations

import contextlib
import inspect
import threading
from functools import lru_cache
from typing import Any, Optional

from .triton_closure_globals import publishes_closure_globals

_LAYER = ("transformers.models.qwen3.modeling_qwen3", "Qwen3DecoderLayer")


@lru_cache(maxsize = None)
@publishes_closure_globals
def _kernels() -> Any:
    import types

    import triton
    import triton.language as tl

    @triton.jit
    def _te_add_norm(
        x, a, w, out, stream, eps, D: tl.constexpr, BLOCK: tl.constexpr, ADD: tl.constexpr
    ):
        row = tl.program_id(0) * D
        i = tl.arange(0, BLOCK)
        m = i < D
        s = tl.load(x + row + i, mask = m, other = 0.0).to(tl.float32)
        if ADD:
            s = s + tl.load(a + row + i, mask = m, other = 0.0).to(tl.float32)
            tl.store(stream + row + i, s, mask = m)
        k = tl.math.rsqrt(tl.sum(s * s, 0) / D + eps)
        y = s * k * tl.load(w + i, mask = m, other = 0.0).to(tl.float32)
        tl.store(out + row + i, y.to(out.dtype.element_ty), mask = m)

    # A prompt's length is no part of the compiled kernel: Triton would build one more for lengths divisible by 16.
    @triton.jit(do_not_specialize = ["n"])
    def _te_swiglu(g, u, out, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        a = tl.load(g + i, mask = m, other = 0.0).to(tl.float32)
        b = tl.load(u + i, mask = m, other = 0.0).to(tl.float32)
        tl.store(out + i, (a * tl.sigmoid(a) * b).to(out.dtype.element_ty), mask = m)

    @triton.jit(do_not_specialize = ["S", "H"])
    def _te_norm_rope(x, w, cos, sin, out, eps, S, H, HALF: tl.constexpr, HB: tl.constexpr):
        # x (B * S, H, D) -> out (B, H, S, D); cos / sin (S, D) repeat their first half
        r = tl.program_id(0)
        h = tl.program_id(1) * HB + tl.arange(0, HB)[:, None]
        b = r // S
        s = r % S
        d = tl.arange(0, HALF)[None, :]
        p = x + (r * H + h) * (2 * HALF) + d
        y1 = tl.load(p).to(tl.float32)
        y2 = tl.load(p + HALF).to(tl.float32)
        k = tl.math.rsqrt((tl.sum(y1 * y1, 1) + tl.sum(y2 * y2, 1)) / (2 * HALF) + eps)[:, None]
        y1 = y1 * k * tl.load(w + d).to(tl.float32)
        y2 = y2 * k * tl.load(w + HALF + d).to(tl.float32)
        c = tl.load(cos + s * (2 * HALF) + d)
        z = tl.load(sin + s * (2 * HALF) + d)
        q = out + ((b * H + h) * S + s) * (2 * HALF) + d
        tl.store(q, (y1 * c - y2 * z).to(out.dtype.element_ty))
        tl.store(q + HALF, (y2 * c + y1 * z).to(out.dtype.element_ty))

    return types.SimpleNamespace(add_norm = _te_add_norm, swiglu = _te_swiglu, norm_rope = _te_norm_rope)


def on_card(device: Any) -> Any:
    """Triton launches on the current card, whatever card its tensors are on."""
    import torch

    if device.type != "cuda" or device.index == torch.cuda.current_device():
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def add_norm(x: Any, a: Any, weight: Any, eps: float) -> tuple:
    """``(x + a, rms_norm(x + a) * weight)``: the fp32 stream and the fp16 input of the next matmul."""
    import torch

    dim = x.shape[-1]
    out = torch.empty(x.shape, dtype = torch.float16, device = x.device)
    stream = x if a is None else torch.empty_like(x)
    block = 1 << (dim - 1).bit_length()
    _kernels().add_norm[(x.numel() // dim,)](
        x, x if a is None else a, weight, out, stream, eps,
        D = dim, BLOCK = block, ADD = a is not None, num_warps = 8,
    )  # fmt: skip
    return stream, out


def swiglu(gate: Any, up: Any) -> Any:
    import torch

    out = torch.empty(gate.shape, dtype = torch.float16, device = gate.device)
    n, block = gate.numel(), 2048
    _kernels().swiglu[((n + block - 1) // block,)](gate, up, out, n, BLOCK = block, num_warps = 4)
    return out


def norm_rope(x: Any, weight: Any, eps: float, cos: Any, sin: Any, dtype: Any) -> Any:
    """``x`` (B, S, H * D) to (B, H, S, D): each head normed, rotated and cast to ``dtype``."""
    import torch

    batch, seq, width = x.shape
    dim = weight.shape[0]
    heads = width // dim
    out = torch.empty((batch, heads, seq, dim), dtype = dtype, device = x.device)
    hb = 8 if heads % 8 == 0 else 1
    _kernels().norm_rope[(batch * seq, heads // hb)](
        x, weight, cos, sin, out, eps, seq, heads, HALF = dim // 2, HB = hb, num_warps = 4
    )
    return out


def eligible(layers: Any, linears: Any) -> bool:
    """Whether every layer is transformers' own Qwen3 layer around plain bias-free matmuls from ``linears``."""
    import torch

    ours = {id(m) for m in linears}
    for layer in layers:
        if (type(layer).__module__, type(layer).__name__) != _LAYER or "forward" in vars(layer):
            return False
        # transformers before 4.54: the layer returns a tuple
        if "output_attentions" in inspect.signature(type(layer).forward).parameters:
            return False
        attn, mlp, cfg = layer.self_attn, layer.mlp, layer.self_attn.config
        gemms = (
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.o_proj,
            mlp.gate_proj,
            mlp.up_proj,
            mlp.down_proj,
        )
        if any(id(m) not in ours or m.bias is not None for m in gemms):
            return False
        if cfg.hidden_act != "silu" or cfg._attn_implementation != "sdpa" or cfg.head_dim % 2:
            return False
        if getattr(attn, "sliding_window", None) or attn.training:
            return False
        if not isinstance(attn.q_norm.weight, torch.nn.Parameter):
            return False
    return bool(len(layers))


def _norm_forward(
    self: Any,
    x: Any,
    fused: Any = None,
) -> Any:
    """The stock norm, or with ``fused`` its kernel: a module call, so an offloaded weight is there."""
    if fused is None:
        return type(self).forward(self, x)
    kind, *rest = fused
    if kind == "add":
        return add_norm(x, rest[0], self.weight, self.variance_epsilon)
    cos, sin, dtype = rest
    return norm_rope(x, self.weight, self.variance_epsilon, cos, sin, dtype)


def _attend(q: Any, k: Any, v: Any, mask: Any) -> Any:
    """Scaled dot product attention with grouped keys: a key head and its query heads are one batch row."""
    import torch.nn.functional as F

    batch, heads, seq, dim = q.shape
    kv = k.shape[1]
    group = heads // kv
    shape = (batch * kv, group, seq, dim)
    k, v = (t.reshape(batch * kv, 1, seq, dim).expand(shape) for t in (k, v))
    if mask is not None and mask.shape[0] != 1:
        mask = mask.repeat_interleave(kv, 0)
    out = F.scaled_dot_product_attention(
        q.reshape(shape), k, v, attn_mask = mask, is_causal = mask is None and seq > 1
    )
    return out.reshape(batch, heads, seq, dim).transpose(1, 2).reshape(batch, seq, heads * dim)


def _float_mask(state: Any, mask: Any, dtype: Any) -> Any:
    """The encode's mask as an additive one, made once: every layer gets the same tensor."""
    import torch

    if mask is None:
        return None
    if state.mask is None or state.mask[0] is not mask:
        out = mask
        if mask.dtype == torch.bool:
            out = torch.zeros(mask.shape, dtype = dtype, device = mask.device)
            out = out.masked_fill_(~mask, float("-inf"))
        state.mask = (mask, out.to(dtype))
    return state.mask[1]


def _layer_forward(self: Any, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
    import torch

    state, x, seq = self._unsloth_te_fp16_state, hidden_states, hidden_states.shape[1]
    attention_mask = kwargs.get("attention_mask")
    cos, sin = kwargs.get("position_embeddings") or (None, None)
    if (
        args
        or state.as_stored()
        or x.dtype != torch.float32
        or cos is None
        or cos.shape[0] != 1
        # transformers 5.27 renamed the layer's past_key_values to cache
        or any(kwargs.get(k) is not None for k in ("past_key_values", "past_key_value", "cache"))
        or kwargs.get("output_attentions")
        or (attention_mask is not None and tuple(attention_mask.shape[1:]) != (1, seq, seq))
    ):
        return type(self).forward(self, hidden_states, *args, **kwargs)
    with on_card(x.device):
        return _fused_layer(self, state, x, attention_mask, cos, sin)


def _fused_layer(self: Any, state: Any, x: Any, attention_mask: Any, cos: Any, sin: Any) -> Any:
    import torch

    attn, mlp, dtype, seq = self.self_attn, self.mlp, torch.float16, x.shape[1]
    cos, sin = cos[0].contiguous().float(), sin[0].contiguous().float()
    x, h = self.input_layernorm(x.contiguous(), fused = ("add", None))
    q = attn.q_norm(attn.q_proj(h), fused = ("rope", cos, sin, dtype))
    k = attn.k_norm(attn.k_proj(h), fused = ("rope", cos, sin, dtype))
    v = attn.v_proj(h).view(x.shape[0], seq, -1, attn.head_dim).transpose(1, 2)
    h = attn.o_proj(_attend(q, k, v, _float_mask(state, attention_mask, dtype)))
    x, h = self.post_attention_layernorm(x, fused = ("add", h))
    h = mlp.down_proj(swiglu(mlp.gate_proj(h), mlp.up_proj(h)))
    state.fused += 1
    return x + h


def install(layers: Any, state: Any) -> None:
    import types
    for layer in layers:
        layer._unsloth_te_fp16_state = state
        for norm in (
            layer.input_layernorm,
            layer.post_attention_layernorm,
            layer.self_attn.q_norm,
            layer.self_attn.k_norm,
        ):
            norm.forward = types.MethodType(_norm_forward, norm)
        layer.forward = types.MethodType(_layer_forward, layer)


def _close(got: Any, want: Any, limit: float) -> bool:
    return bool((got.float() - want.float()).norm() <= limit * want.float().norm())


def check(config: Any, device: Any) -> bool:
    """The three kernels against plain PyTorch at the encoder's own widths; compiles every variant an encode uses."""
    import torch

    dim, head, gemm = config.hidden_size, config.head_dim, torch.float16
    gen = torch.Generator("cpu").manual_seed(0)

    def rand(*shape: int) -> Any:
        return torch.randn(shape, generator = gen).to(device)

    def rms(x: Any, w: Any) -> Any:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + eps) * w

    eps, seq, limit = config.rms_norm_eps, 512, 1e-3
    with torch.no_grad():
        x, a, w = rand(4, dim) * 8, rand(4, dim).to(gemm), rand(dim).to(torch.bfloat16)
        x[:, 3] = 16384.0
        for add in (None, a):
            stream, out = add_norm(x, add, w, eps)
            want = x if add is None else x + add
            if not (_close(stream, want, 1e-6) and _close(out, rms(want, w.float()), limit)):
                return False
        g, u = (rand(4, config.intermediate_size).to(gemm) for _ in range(2))
        want = torch.nn.functional.silu(g.float()) * u.float()
        if not _close(swiglu(g, u), want, limit):
            return False
        angle = torch.arange(seq, device = device).float()[:, None] * 0.7 ** torch.arange(
            head // 2, device = device
        )
        cos, sin = (torch.cat((t, t), -1) for t in (angle.cos(), angle.sin()))
        w = rand(head).to(torch.bfloat16)
        for heads in {config.num_attention_heads, config.num_key_value_heads}:
            y = rand(1, seq, heads * head).to(gemm)
            want = rms(y.float().view(1, seq, heads, head), w.float()).transpose(1, 2)
            half = torch.cat((-want[..., head // 2 :], want[..., : head // 2]), -1)
            want = want * cos + half * sin
            if not _close(norm_rope(y, w, eps, cos, sin, gemm), want, limit):
                return False
    return True


def _load_bf16_matmul(device: Any) -> None:
    """One small bf16 matmul: the first in a process loads the library's kernels, about 0.1 s. A bf16 encode did that for the
    image model; after an fp16 one its first picture would wait for it."""
    import torch

    x, w = (torch.zeros(n, 256, dtype = torch.bfloat16, device = device) for n in (1, 3072))
    torch.nn.functional.linear(x, w)


def prepare(config: Any, state: Any, device: Any) -> None:
    """Runs ``check`` beside the rest of the load; ``ready`` waits for it."""
    import torch

    device = torch.device(device or "cpu")
    # The current card is per thread, and Triton launches on it: a new thread starts on card 0.
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    def work() -> None:
        try:
            with on_card(device):
                state.checked = check(config, device)
        except Exception as exc:  # noqa: BLE001 - no working Triton: the stored dtype
            state.checked = False
            state.check_error = repr(exc)[:300]
        if state.checked and device.type == "cuda":
            with contextlib.suppress(Exception):  # the first picture loads them then
                _load_bf16_matmul(device)

    state.worker = threading.Thread(target = work, daemon = True, name = "unsloth-te-kernels")
    state.worker.start()


def ready(state: Any) -> bool:
    worker: Optional[threading.Thread] = getattr(state, "worker", None)
    if worker is not None:
        worker.join()
        state.worker = None
        if not state.checked and state.logger is not None:
            state.logger.warning(
                "diffusion.text_encoder: the fused encoder kernels did not pass on this card (%s); prompts encode in the stored dtype",
                getattr(state, "check_error", None) or "inexact",
            )
    return bool(state.checked)
