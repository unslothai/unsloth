# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.1 / FLUX.2 / FLUX.3 int8 ConvRot without the separate rotate + quantize pass over each bf16 activation.

On the int8 GEMM swap (``diffusion_int8_gemm``) every rotated Linear quantizes its own input with ``rotq_h16``: the
producer writes bf16, the kernel reads it back. Here:
  * Linears reading one activation (Q / K / V, and on FLUX.3 also the MLP input) share one rotation + act quant
    (``shared_rotq_linears``: the same op on the same tensor, so bit-identical);
  * the MLP down projection and FLUX.2's single-block output projection read the SwiGLU halves (and the attention
    output) straight from the producers' buffers (``rotq_h16x``), so neither the product nor the concat is written.
Every patch checks its Linears per call and runs the stock code when they are not swapped rotated int8 Linears.
Kill switch ``UNSLOTH_DIFFUSION_FLUX_CONVROT_FUSED=0`` (main's path exactly, every family);
``UNSLOTH_DIFFUSION_INT8_ROTQUANT_PRODUCER=0`` keeps only the shared quants, and on FLUX.1
``UNSLOTH_DIFFUSION_FLUX1_GELU_FUSED=0`` does the same (the shared Q / K / V quant is the same op on the same tensor,
so images stay bit-identical to main either way; only ``..._FLUX_CONVROT_FUSED=0`` removes it). FLUX.1's patches sit
on module-wide diffusers functions / classes other families reuse (Chroma's attention, every ``FeedForward``): they act
only on the modules ``install`` marked on a FLUX.1 denoiser. On a resident FLUX.3 denoiser Q / K / V also run as one int8 GEMM over their rows concatenated in one
buffer (the weights become row slices of it, so memory is unchanged; bit-identical) where torch attention reads them
(the INT8 attention route keeps three GEMMs);
``UNSLOTH_DIFFUSION_FLUX3_FUSED_QKV=0`` keeps three GEMMs."""

from __future__ import annotations

import functools
import logging
import os
import threading
from typing import Any, Optional

import torch

from . import diffusion_flux3_step_kernels as _step
from . import diffusion_int8_gemm as _gemm
from . import diffusion_merged_quant_linear as _mql
from .diffusion_flux3_qk_rope import is_qk_processor, qk_norm_rope
from .diffusion_compiling import is_compiling as _thread_compiling

FLUX_CONVROT_FUSED_ENV = "UNSLOTH_DIFFUSION_FLUX_CONVROT_FUSED"
FLUX3_SPAN_FUSED_ENV = "UNSLOTH_DIFFUSION_FLUX3_SPAN_FUSED"
FLUX3_FUSED_QKV_ENV = "UNSLOTH_DIFFUSION_FLUX3_FUSED_QKV"
# Flux3Attention.__dict__: (to_q, to_k, to_v, merge_payloads result) while the three run as one GEMM
_QKV_ATTR = "_unsloth_f3_fused_qkv"
_MARK = "__unsloth_flux_convrot_fused__"
_LOCK = threading.Lock()
_STOCK: dict = {}  # (owner, attr) -> original
# Flux3SingleTransformerBlock class -> the diffusers forward diffusion_cond_blocks records as its stock (span patch)
_SPAN_STOCK: dict = {}
_CALLS = {
    "shared": [0],
    "producer": [0],
    "block": [0],
    "gelu": [0],
    "merged": [0],
    "fp8_shared": [0],
}
_F3_MERGED = "_unsloth_f3_merged_qkv_mlp"
_F3_FP8_SHARED = "_unsloth_f3_fp8_shared_quant"
_MERGED_FIRST_CALL = "merged_quant_linears"
_SHARED_FIRST_CALL = "shared_fp8_act_quant"
# FLUX.1 modules ``install`` marked (the GELU patches sit on shared diffusers classes: only these take the fused path)
_F1_MARK = "_unsloth_f1_convrot_gelu"

# Stock lines each replacement mirrors; a diffusers whose body lacks any keeps the stock function.
_NEEDLES = {
    "f2_projections": (
        "query = attn.to_q(hidden_states)",
        "key = attn.to_k(hidden_states)",
        "value = attn.to_v(hidden_states)",
        "encoder_query = attn.add_q_proj(encoder_hidden_states)",
        "encoder_key = attn.add_k_proj(encoder_hidden_states)",
        "encoder_value = attn.add_v_proj(encoder_hidden_states)",
    ),
    "f3_projections": (
        "return attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)",
    ),
    "ff": ("x = self.linear_in(x)", "x = self.act_fn(x)", "x = self.linear_out(x)"),
    "swiglu": ("half = x.shape[-1] // 2", "x = self.gate_fn(x[..., :half]) * x[..., half:]"),
    "f2_parallel": (
        "hidden_states = attn.to_qkv_mlp_proj(hidden_states)",
        "query, key, value = qkv.chunk(3, dim=-1)",
        "query = attn.norm_q(query)",
        "key = attn.norm_k(key)",
        "query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)",
        "key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)",
        "attn_mask=attention_mask,",
        "backend=self._attention_backend,",
        "parallel_config=self._parallel_config,",
        "hidden_states = hidden_states.flatten(2, 3)",
        "hidden_states = hidden_states.to(query.dtype)",
        "mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)",
        "hidden_states = torch.cat([hidden_states, mlp_hidden_states], dim=-1)",
        "hidden_states = attn.to_out(hidden_states)",
    ),
    "f3_attn": (
        "query, key, value = _get_qkv_projections(attn, hidden_states)",
        "query = query.unflatten(-1, (attn.heads, -1))",
        "query = attn.norm_q(query.float())",
        "key = attn.norm_k(key.float())",
        "query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)",
        "query, key = query.to(value.dtype), key.to(value.dtype)",
        "attn_mask=attention_mask,",
        "hidden_states = hidden_states.flatten(2, 3)",
        "hidden_states = hidden_states.to(query.dtype)",
        "hidden_states = attn.to_out[0](hidden_states)",
        "hidden_states = attn.to_out[1](hidden_states)",
    ),
    "gelu_ff": ("for module in self.net:", "hidden_states = module(hidden_states)"),
    "f1_single": (
        "hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)",
        "norm_hidden_states, gate = self.norm(hidden_states, emb=temb)",
        "mlp_hidden_states = self.act_mlp(self.proj_mlp(norm_hidden_states))",
        "hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=2)",
        "hidden_states = gate * self.proj_out(hidden_states)",
        "hidden_states = residual + hidden_states",
        "encoder_hidden_states, hidden_states = hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]",
    ),
    "f3_attn_forward": (
        "return self.processor(self, hidden_states, attention_mask, image_rotary_emb)",
    ),
    "f3_mode": (
        "mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim=-1)",
        "norm_hidden_states = self.norm(hidden_states)",
        "norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift",
        "attn_output = self.attn(hidden_states=norm_hidden_states, image_rotary_emb=image_rotary_emb)",
        "ff_output = self.ff(norm_hidden_states)",
        "return hidden_states + mod_gate * (attn_output + ff_output)",
    ),
    "f3_single": (
        "mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim=-1)",
        "c_mod_shift, c_mod_scale, c_mod_gate = torch.chunk(temb_mod_context, 3, dim=-1)",
        "norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift",
        "norm_encoder_hidden_states = self.norm(encoder_hidden_states)",
        "norm_encoder_hidden_states = (1 + c_mod_scale) * norm_encoder_hidden_states + c_mod_shift",
        "combined = torch.cat([norm_encoder_hidden_states, norm_hidden_states], dim=1)",
        "attn_output = self.attn(hidden_states=combined, image_rotary_emb=image_rotary_emb)",
        "ff_output = self.ff(combined)",
        "output = attn_output + ff_output",
        "encoder_hidden_states = encoder_hidden_states + c_mod_gate * context_output",
        "hidden_states = hidden_states + mod_gate * content_output",
    ),
}


def span_single_enabled() -> bool:
    """FLUX.3 joint blocks under the span-aware forward share the quant too (``UNSLOTH_DIFFUSION_FLUX3_SPAN_FUSED=0``:
    they keep a separate MLP-input quant, as before)."""
    return (os.environ.get(FLUX3_SPAN_FUSED_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def fused_qkv_disabled() -> bool:
    return (os.environ.get(FLUX3_FUSED_QKV_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


def _merged_qkv(attn: Any) -> Any:
    """Merged Q / K / V rows while the projections are still the merged modules (replaced: three GEMMs)."""
    rec = attn.__dict__.get(_QKV_ATTR)
    if rec is None:
        return None
    q, k, v, merged = rec
    if attn.to_q is not q or attn.to_k is not k or attn.to_v is not v:
        return None
    return merged


def _int8_attention_route(attn: Any) -> bool:
    """INT8 attention route: keeps three GEMMs, column views of the merged output cost +2.3% per step (L4)."""
    return bool(getattr(getattr(attn, "processor", None), "_unsloth_int8", False))


def _shared_qkv(
    attn: Any,
    x: Any,
    extra: tuple = (),
) -> Optional[list]:
    linears = (attn.to_q, attn.to_k, attn.to_v) + extra
    merged = None if _int8_attention_route(attn) else _merged_qkv(attn)
    if merged is None:
        return _gemm.shared_rotq_linears(x, linears)
    return _gemm.shared_rotq_linears(x, linears, merged = merged)


def merge_qkv(transformer: Any, logger: Any = None) -> int:
    """Merge each FLUX.3 attention's Q / K / V into one int8 GEMM; resident denoisers, before compile. Idempotent."""
    if fused_qkv_disabled() or type(transformer).__name__ != "Flux3Transformer2DModel":
        return 0
    attn_cls = _CLS.get("Flux3Attention")
    if attn_cls is None:
        return 0
    from .diffusion_int8_fused import resident_cuda_cards

    if not resident_cuda_cards(transformer):
        return 0
    count = 0
    for m in transformer.modules():
        if type(m) is not attn_cls or getattr(m, "fused_projections", False):
            continue
        if _QKV_ATTR in m.__dict__:
            count += 1
            continue
        parts = (m.to_q, m.to_k, m.to_v)
        bases = tuple(_gemm.lora_base(p) for p in parts)
        merged = None if None in bases else _gemm.merge_payloads(bases, logger)
        if merged is not None:
            m.__dict__[_QKV_ATTR] = (*parts, merged)
            count += 1
    if logger is not None:
        logger.info(
            "diffusion.flux_convrot_fused: Q / K / V as one int8 GEMM on %d FLUX.3 attention modules",
            count,
        )
    return count


def is_replica_record(key: str, value: Any) -> bool:
    """The merged QKV buffer lives outside the module tree, so a deep copy would leave it on the source card."""
    return key in (_QKV_ATTR, _F3_MERGED, _F3_FP8_SHARED, _step.REC, _step.REC_QKV)


def rebuild_replica(source: Any, replica: Any) -> int:
    hooks = source.__dict__.get("_unsloth_first_call_hooks") or {}
    pending = _MERGED_FIRST_CALL in hooks
    n = merge_linears(replica) if merged_count(source) or pending else 0
    if shared_count(source) or _SHARED_FIRST_CALL in hooks:
        n += share_linears(replica)
    if fused_qkv_count(source):
        n += merge_qkv(replica)
    if _step.installed(source):
        _step.try_install(replica)
    return n


def fused_qkv_count(transformer: Any) -> int:
    if transformer is None:
        return 0
    return sum(1 for m in transformer.modules() if _QKV_ATTR in m.__dict__)


def flux_convrot_fused_disabled() -> bool:
    return (os.environ.get(FLUX_CONVROT_FUSED_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


def _flux1_module() -> Any:
    try:
        from diffusers.models.transformers import transformer_flux as f1
    except Exception:  # noqa: BLE001 - diffusers without FLUX.1
        return None
    return f1


def _flux_modules() -> tuple:
    try:
        from diffusers.models.transformers import transformer_flux2 as f2
    except Exception:  # noqa: BLE001 - diffusers without this family
        f2 = None
    try:
        from diffusers.models.transformers import transformer_flux3 as f3
    except Exception:  # noqa: BLE001
        f3 = None
    return f2, f3


def _count(kind: str) -> None:
    """Engagement census, eager calls only (a traced forward counts nothing: no side effect in the graph)."""
    if not _thread_compiling():
        _CALLS[kind][0] += 1


def _stock(owner: Any, attr: str) -> Any:
    """The original ``owner.attr`` (ours stashed it), else the live one."""
    return _STOCK.get((owner, attr), getattr(owner, attr, None))


def _has(fn: Any, key: str) -> bool:
    from .diffusion_autoopt.patches import body_has
    return fn is not None and body_has(fn, *_NEEDLES[key])


def _rotated(lin: Any) -> bool:
    """``lin`` (a LoRA layer: its base) is a swapped rotated int8 Linear whose act quant the fused rotation covers, or a
    native int8 Linear on the ROCm RDNA or eager NVIDIA W8A8 kernels (``shared_rotq_linears`` shares its quant)."""
    lin = _gemm.lora_base(lin)
    if lin is None:
        return False
    if _gemm.rdna_native_rotated(lin):
        return True
    if (
        not _thread_compiling()
        and _gemm.cuda_native_rotated(lin)
        and _gemm.cuda_native_shared_rotq_on()
    ):
        return True
    rec = _gemm._swapped_rec(lin)
    return rec is not None and bool(rec[2]) and rec[1] == 256


def _plain_swiglu(act: Any, cls_name: str) -> bool:
    """``act`` is the stock FLUX SwiGLU (``silu(x[:half]) * x[half:]``) with an unhooked ``nn.SiLU``."""
    return (
        act is not None
        and type(act) is _CLS.get(cls_name)
        and not _gemm._hooked(act)
        and _gemm._plain_silu(getattr(act, "gate_fn", None))
    )


# Traced gates compare classes, never functions: dynamo resolves ``f.__func__ is g`` to False.
_CLS: dict = {}


def _ff_ready(ff: Any, act_cls: str) -> bool:
    return (
        not _gemm._hooked(ff)
        and _plain_swiglu(getattr(ff, "act_fn", None), act_cls)
        and _rotated(ff.linear_out)
    )


def _ff_tail(ff: Any, h: Any) -> Any:
    """``ff.linear_out(ff.act_fn(h))``: the down projection reads the two halves of ``h`` directly when it can."""
    half = h.shape[-1] // 2
    y = _gemm.producer_linear(ff.linear_out, None, h[..., :half], h[..., half:])
    if y is None:
        return ff.linear_out(ff.act_fn(h))
    _count("producer")
    return y


def _make_ff_forward(stock: Any, act_cls: str) -> Any:
    def forward(self, x):
        if not _ff_ready(self, act_cls):
            return stock(self, x)
        return _ff_tail(self, self.linear_in(x))

    functools.update_wrapper(
        forward, stock, assigned = ("__name__", "__qualname__", "__doc__"), updated = ()
    )
    setattr(forward, _MARK, True)
    return forward


def _make_f2_projections(stock: Any) -> Any:
    def _get_projections(
        attn,
        hidden_states,
        encoder_hidden_states = None,
    ):
        qkv = None
        if _rotated(attn.to_q):
            qkv = _gemm.shared_rotq_linears(hidden_states, (attn.to_q, attn.to_k, attn.to_v))
        if qkv is None:
            return stock(attn, hidden_states, encoder_hidden_states)
        _count("shared")
        query, key, value = qkv
        encoder_query = encoder_key = encoder_value = None
        if encoder_hidden_states is not None and attn.added_kv_proj_dim is not None:
            added = None
            if _rotated(attn.add_q_proj):
                added = _gemm.shared_rotq_linears(
                    encoder_hidden_states, (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)
                )
            if added is None:
                added = (
                    attn.add_q_proj(encoder_hidden_states),
                    attn.add_k_proj(encoder_hidden_states),
                    attn.add_v_proj(encoder_hidden_states),
                )
            encoder_query, encoder_key, encoder_value = added
        return query, key, value, encoder_query, encoder_key, encoder_value

    functools.update_wrapper(_get_projections, stock, assigned = ("__name__", "__doc__"), updated = ())
    setattr(_get_projections, _MARK, True)
    return _get_projections


def _make_f3_projections(stock: Any) -> Any:
    def _get_projections(attn, hidden_states):
        qkv = None
        if _rotated(attn.to_q):
            qkv = _shared_qkv(attn, hidden_states)
        if qkv is None:
            return stock(attn, hidden_states)
        _count("shared")
        return tuple(qkv)

    functools.update_wrapper(_get_projections, stock, assigned = ("__name__", "__doc__"), updated = ())
    setattr(_get_projections, _MARK, True)
    return _get_projections


def _parallel_ready(attn: Any) -> bool:
    """FLUX.2 single-block attention whose output projection can read [attention | SwiGLU] from the producers.
    Traced: plain attribute reads only (no try / except)."""
    proj = getattr(attn, "to_qkv_mlp_proj", None)
    out = getattr(attn, "to_out", None)
    act = getattr(attn, "mlp_act_fn", None)
    if proj is None or out is None or act is None or getattr(attn, "mlp_mult_factor", None) != 2:
        return False
    return (
        getattr(proj, "out_features", None)
        == 3 * attn.inner_dim + 2 * attn.mlp_hidden_dim  # unsharded
        and getattr(out, "in_features", None) == attn.inner_dim + attn.mlp_hidden_dim
        and _plain_swiglu(act, "Flux2SwiGLU")
        and _rotated(out)
    )


def _make_f2_parallel_call(stock: Any, mod: Any) -> Any:
    def __call__(
        self,
        attn,
        hidden_states,
        attention_mask = None,
        image_rotary_emb = None,
    ):
        if not _parallel_ready(attn):
            return stock(self, attn, hidden_states, attention_mask, image_rotary_emb)
        hidden_states = attn.to_qkv_mlp_proj(hidden_states)
        qkv_dim = 3 * attn.inner_dim
        qkv, mlp_hidden_states = torch.split(
            hidden_states, [qkv_dim, hidden_states.shape[-1] - qkv_dim], dim = -1
        )
        query, key, value = qkv.chunk(3, dim = -1)
        query = query.unflatten(-1, (-1, attn.head_dim))
        key = key.unflatten(-1, (-1, attn.head_dim))
        value = value.unflatten(-1, (-1, attn.head_dim))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        if image_rotary_emb is not None:
            # looked up per call: diffusion_flux2_rope may have replaced it
            query = mod.apply_rotary_emb(query, image_rotary_emb, sequence_dim = 1)
            key = mod.apply_rotary_emb(key, image_rotary_emb, sequence_dim = 1)
        hidden_states = mod.dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask = attention_mask,
            backend = self._attention_backend,
            parallel_config = self._parallel_config,
        )
        hidden_states = hidden_states.to(query.dtype)
        half = mlp_hidden_states.shape[-1] // 2
        out = _gemm.producer_linear(
            attn.to_out, hidden_states, mlp_hidden_states[..., :half], mlp_hidden_states[..., half:]
        )
        if out is not None:
            _count("producer")
            return out
        hidden_states = hidden_states.flatten(2, 3)
        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
        hidden_states = torch.cat([hidden_states, mlp_hidden_states], dim = -1)
        return attn.to_out(hidden_states)

    functools.update_wrapper(
        __call__, stock, assigned = ("__name__", "__qualname__", "__doc__"), updated = ()
    )
    setattr(__call__, _MARK, True)
    return __call__


def _f3_block_ready(block: Any) -> bool:
    """A FLUX.3 block whose attention and MLP can share one rotation + act quant of their common input. Traced: plain
    attribute reads only."""
    attn, ff = getattr(block, "attn", None), getattr(block, "ff", None)
    if attn is None or ff is None or getattr(attn, "fused_projections", False):
        return False
    proc = getattr(attn, "processor", None)
    return (
        (
            type(proc) is _CLS.get("Flux3AttnProcessor")
            or is_qk_processor(proc)
            # the strided cuDNN / INT8 processor takes the projections (diffusion_flux3_attn)
            or getattr(proc, "_unsloth_projected_attention", False)
        )
        and type(attn) is _CLS.get("Flux3Attention")
        and not _gemm._hooked(attn)
        and type(ff) is _CLS.get("Flux3FeedForward")
        and _ff_ready(ff, "Flux3SwiGLU")
        and _rotated(attn.to_q)
        and _rotated(attn.to_k)
        and _rotated(attn.to_v)
        and _rotated(ff.linear_in)
    )


def _merged_run(owner: Any, key: str, linears: tuple, x: Any) -> Optional[list]:
    rec = owner.__dict__.get(key)
    if rec is None or not _mql.live(rec, linears, x.device):
        return None
    _count("merged")
    return _mql.run(rec, x)


def _shared_fp8_run(owner: Any, linears: tuple, x: Any) -> Optional[list]:
    rec = owner.__dict__.get(_F3_FP8_SHARED)
    if rec is None or not _mql.shared_live(rec, linears, x.device):
        return None
    _count("fp8_shared")
    return _mql.shared_run(rec, x)


def _f3_merged_ready(block: Any) -> bool:
    """Traced: plain attribute reads only."""
    attn, ff = getattr(block, "attn", None), getattr(block, "ff", None)
    if attn is None or ff is None or getattr(attn, "fused_projections", False):
        return False
    proc = getattr(attn, "processor", None)
    return (
        (
            type(proc) is _CLS.get("Flux3AttnProcessor")
            or is_qk_processor(proc)
            or getattr(proc, "_unsloth_projected_attention", False)
        )
        and type(attn) is _CLS.get("Flux3Attention")
        and not _gemm._hooked(attn)
        and type(ff) is _CLS.get("Flux3FeedForward")
        and not _gemm._hooked(ff)
        and _plain_swiglu(getattr(ff, "act_fn", None), "Flux3SwiGLU")
    )


def _f3_attn_ff(block: Any, x: Any, image_rotary_emb: Any, mod: Any) -> Optional[tuple]:
    parts = None
    if _f3_block_ready(block):
        parts = _shared_qkv(block.attn, x, (block.ff.linear_in,))
    if parts is None and _F3_MERGED in block.__dict__ and _f3_merged_ready(block):
        attn, ff = block.attn, block.ff
        parts = _merged_run(block, _F3_MERGED, (attn.to_q, attn.to_k, attn.to_v, ff.linear_in), x)
    if parts is None and _F3_FP8_SHARED in block.__dict__ and _f3_merged_ready(block):
        attn, ff = block.attn, block.ff
        parts = _shared_fp8_run(block, (attn.to_q, attn.to_k, attn.to_v, ff.linear_in), x)
    if parts is None:
        return None
    attn, ff = block.attn, block.ff
    _count("block")
    query, key, value, h = parts
    proc = attn.processor
    if getattr(proc, "_unsloth_projected_attention", False):
        out = proc.unsloth_projected_attention(
            attn, query, key, value, x.shape[1], image_rotary_emb
        )
        if out is not None:
            return out, _ff_tail(ff, h)
    query = query.unflatten(-1, (attn.heads, -1))
    key = key.unflatten(-1, (attn.heads, -1))
    value = value.unflatten(-1, (attn.heads, -1))
    # looked up per call: diffusion_flux3_rope may have replaced it
    query, key = qk_norm_rope(attn, query, key, value.dtype, image_rotary_emb, mod.apply_rotary_emb)
    hidden_states = mod.dispatch_attention_fn(
        query,
        key,
        value,
        attn_mask = None,
        backend = proc._attention_backend,
        parallel_config = proc._parallel_config,
    )
    hidden_states = hidden_states.flatten(2, 3)
    hidden_states = hidden_states.to(query.dtype)
    hidden_states = attn.to_out[0](hidden_states)
    hidden_states = attn.to_out[1](hidden_states)
    return hidden_states, _ff_tail(ff, h)


def _make_f3_mode_forward(stock: Any, mod: Any) -> Any:
    def forward(self, hidden_states, temb_mod, image_rotary_emb):
        if _step.REC in self.__dict__:
            done = _step.run(self, None, hidden_states, None, temb_mod, image_rotary_emb)
            if done is not None:
                _count("block")
                return done[1]
        mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim = -1)
        norm_hidden_states = self.norm(hidden_states)
        norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift
        both = _f3_attn_ff(self, norm_hidden_states, image_rotary_emb, mod)
        if both is None:
            attn_output = self.attn(
                hidden_states = norm_hidden_states, image_rotary_emb = image_rotary_emb
            )
            ff_output = self.ff(norm_hidden_states)
        else:
            attn_output, ff_output = both
        return hidden_states + mod_gate * (attn_output + ff_output)

    functools.update_wrapper(
        forward, stock, assigned = ("__name__", "__qualname__", "__doc__"), updated = ()
    )
    setattr(forward, _MARK, True)
    return forward


def _make_f3_single_forward(stock: Any, mod: Any) -> Any:
    def forward(
        self, hidden_states, encoder_hidden_states, temb_mod, temb_mod_context, image_rotary_emb
    ):
        if _step.REC in self.__dict__:
            done = _step.run(
                self,
                encoder_hidden_states,
                hidden_states,
                temb_mod_context,
                temb_mod,
                image_rotary_emb,
            )
            if done is not None:
                _count("block")
                return done
        mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim = -1)
        c_mod_shift, c_mod_scale, c_mod_gate = torch.chunk(temb_mod_context, 3, dim = -1)
        norm_hidden_states = self.norm(hidden_states)
        norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift
        norm_encoder_hidden_states = self.norm(encoder_hidden_states)
        norm_encoder_hidden_states = (1 + c_mod_scale) * norm_encoder_hidden_states + c_mod_shift
        combined = torch.cat([norm_encoder_hidden_states, norm_hidden_states], dim = 1)
        both = _f3_attn_ff(self, combined, image_rotary_emb, mod)
        if both is None:
            attn_output = self.attn(hidden_states = combined, image_rotary_emb = image_rotary_emb)
            ff_output = self.ff(combined)
        else:
            attn_output, ff_output = both
        output = attn_output + ff_output
        context_output, content_output = torch.split(
            output, [encoder_hidden_states.shape[1], hidden_states.shape[1]], dim = 1
        )
        encoder_hidden_states = encoder_hidden_states + c_mod_gate * context_output
        hidden_states = hidden_states + mod_gate * content_output
        return encoder_hidden_states, hidden_states

    functools.update_wrapper(
        forward, stock, assigned = ("__name__", "__qualname__", "__doc__"), updated = ()
    )
    setattr(forward, _MARK, True)
    return forward


def _plain_gelu_tanh(act: Any, cls: Any) -> bool:
    """``act`` is an unhooked ``cls`` (diffusers ``GELU`` / ``nn.GELU``) with the tanh approximation."""
    return (
        act is not None
        and cls is not None
        and type(act) is cls
        and getattr(act, "approximate", None) == "tanh"
        and not _gemm._hooked(act)
    )


def _gelu_ff_ready(ff: Any) -> bool:
    """A FLUX.1 ``FeedForward`` (GELU(tanh) -> Dropout -> rotated int8 Linear) ``install`` marked, with no hook or
    ``forward`` override on the GELU or the Dropout (the fused path calls neither). Traced: plain attribute reads only; the mark (an instance ``__dict__`` read) first, so unmarked modules pay one dict lookup."""
    if not ff.__dict__.get(_F1_MARK, False) or _gemm._hooked(ff):
        return False
    net = ff.net
    return (
        len(net) == 3
        and _plain_gelu_tanh(net[0], _CLS.get("GELU"))
        and type(net[1]) is _CLS.get("Dropout")
        and not _gemm._hooked(net[1])
        and (not ff.training or net[1].p == 0)
        and _rotated(net[2])
    )


def _make_gelu_ff_forward(stock: Any) -> Any:
    def forward(self, hidden_states, *args, **kwargs):
        if args or kwargs or not _gelu_ff_ready(self):
            return stock(self, hidden_states, *args, **kwargs)
        act, down = self.net[0], self.net[2]
        h = act.proj(hidden_states)
        y = _gemm.gelu_linear(down, None, h)
        if y is None:
            return down(self.net[1](act.gelu(h)))
        _count("gelu")
        return y

    functools.update_wrapper(
        forward, stock, assigned = ("__name__", "__qualname__", "__doc__"), updated = ()
    )
    setattr(forward, _MARK, True)
    return forward


def _f1_single_ready(block: Any) -> bool:
    """A FLUX.1 single block ``install`` marked whose ``proj_out`` can read [attention | GELU] from the producers."""
    if not block.__dict__.get(_F1_MARK, False):
        return False
    attn = getattr(block, "attn", None)
    return (
        attn is not None
        and isinstance(getattr(attn, "heads", None), int)
        and _plain_gelu_tanh(getattr(block, "act_mlp", None), _CLS.get("nn.GELU"))
        and _rotated(block.proj_out)
    )


def _make_f1_single_forward(stock: Any, addcmul: bool) -> Any:
    """``FluxSingleTransformerBlock.forward`` (diffusers' or, ``addcmul``, the arch patch's gated residual) with the
    GELU, the concat and ``proj_out``'s rotation + act quant in one kernel."""

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb,
        image_rotary_emb = None,
        joint_attention_kwargs = None,
    ):
        if not _f1_single_ready(self):
            return stock(
                self,
                hidden_states,
                encoder_hidden_states,
                temb,
                image_rotary_emb,
                joint_attention_kwargs,
            )
        text_seq_len = encoder_hidden_states.shape[1]
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim = 1)
        residual = hidden_states
        norm_hidden_states, gate = self.norm(hidden_states, emb = temb)
        h = self.proj_mlp(norm_hidden_states)
        joint_attention_kwargs = joint_attention_kwargs or {}
        attn_output = self.attn(
            hidden_states = norm_hidden_states,
            image_rotary_emb = image_rotary_emb,
            **joint_attention_kwargs,
        )
        heads = self.attn.heads
        out = _gemm.gelu_linear(
            self.proj_out, attn_output.unflatten(-1, (heads, attn_output.shape[-1] // heads)), h
        )
        if out is None:
            out = self.proj_out(torch.cat([attn_output, self.act_mlp(h)], dim = 2))
        else:
            _count("gelu")
        gate = gate.unsqueeze(1)
        if addcmul:
            hidden_states = torch.addcmul(residual, gate, out)
        else:
            hidden_states = gate * out
            hidden_states = residual + hidden_states
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        encoder_hidden_states, hidden_states = (
            hidden_states[:, :text_seq_len],
            hidden_states[:, text_seq_len:],
        )
        return encoder_hidden_states, hidden_states

    functools.update_wrapper(
        forward, stock, assigned = ("__name__", "__qualname__", "__doc__"), updated = ()
    )
    setattr(forward, _MARK, True)
    forward._unsloth_stock = stock
    return forward


def _arch_single_forward() -> Any:
    try:
        from . import diffusion_arch_patches as ap
    except Exception:  # noqa: BLE001
        return None
    return getattr(ap, "_flux_single_forward", None)


def _patch_f1_single(cls: Any) -> bool:
    """Wrap ``cls.forward`` when it is diffusers' body or the arch patch's addcmul rewrite of it; idempotent."""
    current = getattr(cls, "forward", None)
    if current is None:
        return False
    if getattr(current, _MARK, False):
        return True
    arch = _arch_single_forward()
    addcmul = arch is not None and current is arch
    if not addcmul and not _has(current, "f1_single"):
        return False
    _STOCK[(cls, "forward")] = current
    cls.forward = _make_f1_single_forward(current, addcmul)
    return True


def _install_f1_patches() -> dict:
    """FLUX.1: Q / K / V (and the added context Q / K / V) on one rotation + act quant; the FF and single-block down
    projections read GELU(tanh) (and the attention output) straight from their producers."""
    done: dict = {}
    f1 = _flux1_module()
    if f1 is None:
        return done
    try:
        from diffusers.models import activations, attention
        from torch import nn
    except Exception:  # noqa: BLE001
        return done
    with _LOCK:
        done["f1_projections"] = _patch(
            f1, "_get_projections", "f2_projections", _make_f1_projections
        )
        gelu = getattr(activations, "GELU", None)
        ff = getattr(attention, "FeedForward", None)
        if gelu is not None and ff is not None:
            _CLS["GELU"], _CLS["Dropout"], _CLS["nn.GELU"] = gelu, nn.Dropout, nn.GELU
            done["f1_ff"] = _patch(ff, "forward", "gelu_ff", _make_gelu_ff_forward)
            single = getattr(f1, "FluxSingleTransformerBlock", None)
            if single is not None:
                done["f1_single"] = _patch_f1_single(single)
    return done


def _mark_f1(transformer: Any) -> int:
    """Mark the denoiser's FLUX.1 FeedForward / single blocks / attentions for the class- and module-wide patches
    (Chroma reuses ``transformer_flux``'s attention; the mark keeps it on the stock projections). Returns the
    FeedForward + single block count."""
    n = 0
    for m in transformer.modules():
        name = type(m).__name__
        if name == "FluxSingleTransformerBlock" or (
            name == "FeedForward" and type(m).__module__ == "diffusers.models.attention"
        ):
            m.__dict__[_F1_MARK] = True
            n += 1
        elif name == "FluxAttention":
            m.__dict__[_F1_MARK] = True
    return n


def _make_f1_projections(stock: Any) -> Any:
    """FLUX.1's ``_get_projections``: the FLUX.2 shared-quant body, on marked FLUX.1 attentions only."""
    shared = _make_f2_projections(stock)

    def _get_projections(
        attn,
        hidden_states,
        encoder_hidden_states = None,
    ):
        if not attn.__dict__.get(_F1_MARK, False):
            return stock(attn, hidden_states, encoder_hidden_states)
        return shared(attn, hidden_states, encoder_hidden_states)

    functools.update_wrapper(_get_projections, stock, assigned = ("__name__", "__doc__"), updated = ())
    setattr(_get_projections, _MARK, True)
    return _get_projections


def _patch(owner: Any, attr: str, key: str, make: Any) -> bool:
    """Swap ``owner.attr`` for ``make(stock)`` when the stock body carries ``_NEEDLES[key]``; idempotent."""
    current = getattr(owner, attr, None)
    if current is None:
        return False
    if getattr(current, _MARK, False):
        return True
    if not _has(current, key):
        return False
    _STOCK[(owner, attr)] = current
    setattr(owner, attr, make(current))
    return True


def _patch_span_single(cls: Any, mod: Any) -> bool:
    """FLUX.3 joint block under ``diffusion_cond_blocks``' span-aware forward (installed first, at load): that forward
    runs the stock diffusers one recorded in ``_PATCHED_SINGLE`` whenever a render has no reference span, so the
    shared quant goes there; with a span its own body reads ``JOINT_ATTN_FF`` (``_f3_attn_ff``). Idempotent."""
    try:
        from . import diffusion_cond_blocks as cond
    except Exception:  # noqa: BLE001
        return False
    span_fwd = getattr(cond, "_flux3_span_single_forward", None)
    registry = getattr(cond, "_PATCHED_SINGLE", None)
    if span_fwd is None or registry is None or getattr(cls, "forward", None) is not span_fwd:
        return False
    stock = registry.get(cls)
    if stock is None:
        return False
    if not getattr(stock, _MARK, False):
        if not _has(stock, "f3_single"):
            return False
        _SPAN_STOCK[cls] = stock
        registry[cls] = _make_f3_single_forward(stock, mod)
    _SPAN_MOD[0] = mod
    cond.JOINT_ATTN_FF = _span_attn_ff
    return True


# the diffusers FLUX.3 module whose apply_rotary_emb / dispatch_attention_fn the span path uses
_SPAN_MOD: list = [None]


def _span_attn_ff(block: Any, x: Any, image_rotary_emb: Any) -> Optional[tuple]:
    """``diffusion_cond_blocks.JOINT_ATTN_FF``: one stable function, so a compiled span block never guards on a new
    object per install."""
    return _f3_attn_ff(block, x, image_rotary_emb, _SPAN_MOD[0])


def _uninstall_span_single() -> None:
    try:
        from . import diffusion_cond_blocks as cond
    except Exception:  # noqa: BLE001
        _SPAN_STOCK.clear()
        return
    registry = getattr(cond, "_PATCHED_SINGLE", None)
    for cls, stock in list(_SPAN_STOCK.items()):
        if registry is not None and getattr(registry.get(cls), _MARK, False):
            registry[cls] = stock
    _SPAN_STOCK.clear()
    _SPAN_MOD[0] = None
    if getattr(cond, "JOINT_ATTN_FF", None) is _span_attn_ff:
        cond.JOINT_ATTN_FF = None


def _install_patches(logger: Any = None) -> dict:
    done = {}
    f2, f3 = _flux_modules()
    with _LOCK:
        for mod, prefix, swiglu, ff_cls in (
            (f2, "f2", "Flux2SwiGLU", "Flux2FeedForward"),
            (f3, "f3", "Flux3SwiGLU", "Flux3FeedForward"),
        ):
            if mod is None:
                continue
            act = getattr(mod, swiglu, None)
            if act is not None and _has(act.forward, "swiglu"):
                _CLS[swiglu] = act
            proj_key = f"{prefix}_projections"
            done[proj_key] = _patch(
                mod,
                "_get_projections",
                proj_key,
                _make_f2_projections if prefix == "f2" else _make_f3_projections,
            )
            ff = getattr(mod, ff_cls, None)
            if ff is not None and swiglu in _CLS:
                done[f"{prefix}_ff"] = _patch(
                    ff, "forward", "ff", lambda s, c = swiglu: _make_ff_forward(s, c)
                )
                if done[f"{prefix}_ff"]:
                    _CLS[ff_cls] = ff
        if f2 is not None and "Flux2SwiGLU" in _CLS:
            proc = getattr(f2, "Flux2ParallelSelfAttnProcessor", None)
            if proc is not None:
                done["f2_parallel"] = _patch(
                    proc, "__call__", "f2_parallel", lambda s: _make_f2_parallel_call(s, f2)
                )
        if f3 is not None and "Flux3FeedForward" in _CLS:
            proc, attn_cls = (
                getattr(f3, "Flux3AttnProcessor", None),
                getattr(f3, "Flux3Attention", None),
            )
            ff = getattr(f3, "Flux3FeedForward", None)
            if (
                proc is not None
                and attn_cls is not None
                and ff is not None
                and _has(proc.__call__, "f3_attn")
                and _has(attn_cls.forward, "f3_attn_forward")
            ):
                _CLS["Flux3AttnProcessor"] = proc
                _CLS["Flux3Attention"] = attn_cls
                for cls_name, key, make in (
                    ("Flux3ModeTransformerBlock", "f3_mode", _make_f3_mode_forward),
                    ("Flux3SingleTransformerBlock", "f3_single", _make_f3_single_forward),
                ):
                    cls = getattr(f3, cls_name, None)
                    if cls is not None:
                        done[key] = _patch(cls, "forward", key, lambda s, m = make: m(s, f3))
                        if key == "f3_single" and not done[key] and span_single_enabled():
                            done[key] = _patch_span_single(cls, f3)
    if logger is not None:
        logger.info("diffusion.flux_convrot_fused: patches %s", done)
    return done


def _merge_into(owner: Any, key: str, linears: tuple) -> int:
    if key in owner.__dict__:
        return 1
    rec = _mql.merge(linears)
    if rec is None:
        return 0
    owner.__dict__[key] = rec
    return 1


def merge_linears(transformer: Any, logger: Any = None) -> int:
    """Idempotent; run before compile."""
    if _mql.disabled() or type(transformer).__name__ != "Flux3Transformer2DModel":
        return 0
    attn_cls, ff_cls = _CLS.get("Flux3Attention"), _CLS.get("Flux3FeedForward")
    if attn_cls is None or ff_cls is None or not getattr(ff_cls.forward, _MARK, False):
        return 0
    from .diffusion_cond_blocks import _offloaded
    from .diffusion_int8_fused import resident_cuda_cards

    # an offloaded / streamed denoiser keeps its own Linears (its hooks move the weights they hold)
    cards = resident_cuda_cards(transformer)
    if (
        not cards
        or not all(_mql.card_ok(index) for index in cards)
        or _offloaded(transformer) is not None
    ):
        return 0
    count = 0
    for m in transformer.modules():
        patched = getattr(type(m).forward, _MARK, False) or type(m) in _SPAN_STOCK
        if (
            type(m).__name__ not in ("Flux3ModeTransformerBlock", "Flux3SingleTransformerBlock")
            or not patched
        ):
            continue
        attn, ff = getattr(m, "attn", None), getattr(m, "ff", None)
        if (
            type(attn) is not attn_cls
            or type(ff) is not ff_cls
            or getattr(attn, "fused_projections", False)
        ):
            continue
        try:
            count += _merge_into(m, _F3_MERGED, (attn.to_q, attn.to_k, attn.to_v, ff.linear_in))
        except Exception as exc:  # noqa: BLE001
            from .diffusion_batched import is_oom_error

            if not is_oom_error(exc):
                raise
            torch.cuda.empty_cache()
            if logger is not None:
                logger.info(
                    "diffusion.flux_convrot_fused: merged groups stopped at %d (out of memory)",
                    count,
                )
            break
    if logger is not None:
        logger.info(
            "diffusion.flux_convrot_fused: Q / K / V + MLP input as one fp8 act quant + GEMM on %d FLUX.3 blocks",
            count,
        )
    return count


def retire_merged_linears(transformer: Any, logger: Any = None) -> int:
    """Drop the merged groups (and graphs over them) before placement changes; the parts keep their weights."""
    from .diffusion_int8_fused import cancel_first_call

    cancel_first_call(transformer, _MERGED_FIRST_CALL)
    cancel_first_call(transformer, _SHARED_FIRST_CALL)
    n = merged_count(transformer) + shared_count(transformer)
    if not n:
        return 0
    try:
        from .diffusion_cuda_graph import reset_all, wrappers_over
        reset_all(wrappers_over(transformer))
    except Exception as exc:  # noqa: BLE001 - the transition resets its graphs too
        if logger is not None:
            logger.info(
                "diffusion.flux_convrot_fused: graph reset before retiring merged groups failed (%s)",
                exc,
            )
    for block in transformer.modules():
        block.__dict__.pop(_F3_MERGED, None)
        block.__dict__.pop(_F3_FP8_SHARED, None)
    if logger is not None:
        logger.info(
            "diffusion.flux_convrot_fused: retired %d merged FLUX.3 groups (placement change)", n
        )
    return n


def merged_count(transformer: Any) -> int:
    if transformer is None:
        return 0
    return sum(1 for m in transformer.modules() if _F3_MERGED in m.__dict__)


def _merged_candidates(transformer: Any) -> int:
    return sum(1 for m in transformer.modules() if _mql.candidate(m))


def _merge_card_ok(transformer: Any) -> bool:
    try:
        from .rocm_bf16 import is_rocm_torch

        if _mql.disabled() or not torch.cuda.is_available() or is_rocm_torch(torch):
            return False
        from .diffusion_int8_fused import resident_cuda_cards

        cards = resident_cuda_cards(transformer) or tuple(range(torch.cuda.device_count()))
        return bool(cards) and all(_mql.card_ok(index) for index in cards)
    except Exception:  # noqa: BLE001
        return False


def _install_merged(transformer: Any, logger: Any = None) -> Optional[int]:
    if _mql.disabled() or not _merged_candidates(transformer):
        return None
    from .diffusion_int8_fused import resident_cuda_cards, run_on_first_call

    if resident_cuda_cards(transformer):
        return merge_linears(transformer, logger)
    run_on_first_call(transformer, _MERGED_FIRST_CALL, lambda t: merge_linears(t, logger))
    return None


def _shared_card_ok(transformer: Any) -> bool:
    """CUDA cards the merge leaves alone (a ROCm build keeps its own path)."""
    try:
        from .rocm_bf16 import is_rocm_torch
        return not _mql.shared_disabled() and torch.cuda.is_available() and not is_rocm_torch(torch)
    except Exception:  # noqa: BLE001
        return False


def share_linears(transformer: Any, logger: Any = None) -> int:
    """Idempotent; run before compile."""
    if _mql.shared_disabled() or type(transformer).__name__ != "Flux3Transformer2DModel":
        return 0
    attn_cls, ff_cls = _CLS.get("Flux3Attention"), _CLS.get("Flux3FeedForward")
    if attn_cls is None or ff_cls is None or not getattr(ff_cls.forward, _MARK, False):
        return 0
    from .diffusion_cond_blocks import _offloaded
    from .diffusion_int8_fused import resident_cuda_cards

    if not resident_cuda_cards(transformer) or _offloaded(transformer) is not None:
        return 0
    count = 0
    for m in transformer.modules():
        patched = getattr(type(m).forward, _MARK, False) or type(m) in _SPAN_STOCK
        if (
            type(m).__name__ not in ("Flux3ModeTransformerBlock", "Flux3SingleTransformerBlock")
            or not patched
            or _F3_MERGED in m.__dict__
        ):
            continue
        attn, ff = getattr(m, "attn", None), getattr(m, "ff", None)
        if (
            type(attn) is not attn_cls
            or type(ff) is not ff_cls
            or getattr(attn, "fused_projections", False)
        ):
            continue
        if _F3_FP8_SHARED in m.__dict__:
            count += 1
            continue
        rec = _mql.share((attn.to_q, attn.to_k, attn.to_v, ff.linear_in))
        if rec is not None:
            m.__dict__[_F3_FP8_SHARED] = rec
            count += 1
    if logger is not None:
        logger.info(
            "diffusion.flux_convrot_fused: Q / K / V + MLP input share one fp8 act quant (four GEMMs) on %d "
            "FLUX.3 blocks",
            count,
        )
    return count


def shared_count(transformer: Any) -> int:
    if transformer is None:
        return 0
    return sum(1 for m in transformer.modules() if _F3_FP8_SHARED in m.__dict__)


def _install_shared(transformer: Any, logger: Any = None) -> Optional[int]:
    from .diffusion_int8_fused import resident_cuda_cards, run_on_first_call

    if resident_cuda_cards(transformer):
        return share_linears(transformer, logger)
    run_on_first_call(transformer, _SHARED_FIRST_CALL, lambda t: share_linears(t, logger))
    return None


def _rotated_count(transformer: Any) -> int:
    n = 0
    for module in transformer.modules():
        rec = _gemm._swapped_rec(module) if hasattr(module, "weight") else None
        if rec is not None and rec[2] and rec[1] == 256:
            n += 1
    return n


def _cuda_native_allowed() -> bool:
    # Offloaded weights sit on the host here, so the current card decides
    return _gemm.cuda_native_shared_rotq_on()


def _rotated_linears(transformer: Any) -> int:
    from .diffusion_convrot import is_rotated_linear
    cuda_ok = _cuda_native_allowed()
    return sum(
        1
        for m in transformer.modules()
        if (is_rotated_linear(m) and int(getattr(m, "convrot_groupsize", 0) or 0) == 256)
        or _gemm.rdna_native_rotated(m)
        or (cuda_ok and _gemm.cuda_native_rotated(m))
    )


def _onload_cards(transformer: Any) -> tuple:
    """The CUDA ordinals a block-streamed FLUX.3 computes on, () on ROCm. Every fused call still checks where the
    weights are."""
    if type(transformer).__name__ != "Flux3Transformer2DModel":
        return ()  # FLUX.2 not measured while it streams
    try:
        from .rocm_bf16 import is_rocm_torch

        if not torch.cuda.is_available() or is_rocm_torch(torch):
            return ()
        from .diffusion_memory import _offload_groups

        devices = [getattr(g, "onload_device", None) for g in _offload_groups(transformer) or ()]
        cards = {torch.device(d) for d in devices if d is not None}
        return tuple(
            sorted(
                {
                    torch.cuda.current_device() if d.index is None else d.index
                    for d in cards
                    if d.type == "cuda"
                }
            )
        )
    except Exception as exc:  # noqa: BLE001 - no card: today's path stays
        logging.getLogger(__name__).debug("diffusion.flux_convrot_fused: no onload card (%r)", exc)
        return ()


def _arm_cards(transformer: Any, logger: Any = None) -> list:
    """``rotq_h16x`` on every card the denoiser sits on (outside any trace / capture), and on the card a block-streamed
    FLUX.3 computes on; ``merge_qkv`` rewrites the weights, so it stays resident only."""
    from .diffusion_convrot_quant import _arm_gelu, _arm_producer
    from .diffusion_int8_fused import resident_cuda_cards

    onload: tuple = ()
    if type(transformer).__name__ == "FluxTransformer2DModel":
        cards = [
            index for index in resident_cuda_cards(transformer) or () if _arm_gelu(index, logger)
        ]
    else:
        resident = resident_cuda_cards(transformer)
        onload = () if resident else _onload_cards(transformer)
        cards = [index for index in resident or onload if _arm_producer(index)]
    try:
        merge_qkv(transformer, logger)
    except Exception as exc:  # noqa: BLE001 - optimisation only: three GEMMs stay
        if logger is not None:
            logger.info("diffusion.flux_convrot_fused: Q / K / V kept as three GEMMs (%s)", exc)
    _step.try_install(transformer, logger, onload)
    if logger is not None:
        logger.info(
            "diffusion.flux_convrot_fused: %d swapped rotated int8 Linears; producer-fused rotation on cards %s",
            _rotated_count(transformer),
            cards,
        )
    return cards


def producer_probe_expected(transformer: Any) -> bool:
    """``install`` will arm (and probe) ``rotq_h16x`` for this denoiser."""
    return not flux_convrot_fused_disabled() and type(transformer).__name__ in (
        "Flux2Transformer2DModel",
        "Flux3Transformer2DModel",
    )


def gelu_probe_expected(transformer: Any) -> bool:
    """``install`` will arm (and probe) the GELU ``rotq_h16x`` for this denoiser (FLUX.1)."""
    return (
        not flux_convrot_fused_disabled() and type(transformer).__name__ == "FluxTransformer2DModel"
    )


def install(transformer: Any, logger: Any = None) -> dict:
    """After the int8 GEMM swap, before the regional compile: patch the FLUX.1 / FLUX.2 / FLUX.3 helpers (each checks its
    Linears per call) and arm ``rotq_h16x`` on the denoiser's cards, at the first forward when the weights (and so
    the swap) are not on the GPU yet. Nothing without ConvRot Linears."""
    result = {"rotated": 0, "producer_cards": None, "patches": {}}
    if flux_convrot_fused_disabled():
        uninstall()
        return result
    flux1 = type(transformer).__name__ == "FluxTransformer2DModel"
    if not flux1 and type(transformer).__name__ not in (
        "Flux2Transformer2DModel",
        "Flux3Transformer2DModel",
    ):
        return result
    try:
        _gemm.resolve_peft_forward()  # before any trace: the gates look through LoRA layers
        result["rotated"] = _rotated_linears(transformer)
        if not result["rotated"]:
            if type(transformer).__name__ == "Flux3Transformer2DModel" and _merged_candidates(
                transformer
            ):
                if _merge_card_ok(transformer):
                    result["patches"] = _install_patches(logger)
                    result["merged"] = _install_merged(transformer, logger)
                elif _shared_card_ok(transformer):
                    result["patches"] = _install_patches(logger)
                    result["fp8_shared"] = _install_shared(transformer, logger)
            return result
        if flux1:
            result["patches"] = _install_f1_patches()
            result["marked"] = _mark_f1(transformer)
            if logger is not None:
                logger.info("diffusion.flux_convrot_fused: FLUX.1 patches %s", result["patches"])
        else:
            result["patches"] = _install_patches(logger)
        native = sum(1 for m in transformer.modules() if _gemm.rdna_native_rotated(m))
        cuda_native = (
            sum(1 for m in transformer.modules() if _gemm.cuda_native_rotated(m))
            if _cuda_native_allowed()
            else 0
        )
        if native:
            result["rdna_native"] = native
            if logger is not None:
                logger.info(
                    "diffusion.flux_convrot_fused: %d native int8 Linears on the ROCm RDNA W8A8 kernels share one "
                    "rotation + act quant per block",
                    native,
                )
        if cuda_native:
            result["cuda_native"] = cuda_native
            if logger is not None:
                logger.info(
                    "diffusion.flux_convrot_fused: %d native int8 Linears on the eager NVIDIA W8A8 kernels share one "
                    "rotation + act quant per block",
                    cuda_native,
                )
        if native + cuda_native == result["rotated"]:
            return result
        from .diffusion_int8_fused import resident_cuda_cards, run_on_first_call

        if resident_cuda_cards(transformer) and _rotated_count(transformer):
            result["producer_cards"] = _arm_cards(transformer, logger)
        else:
            run_on_first_call(transformer, "flux_convrot_fused", lambda t: _arm_cards(t, logger))
    except Exception as exc:  # noqa: BLE001 - optimisation only: stock helpers stay
        if logger is not None:
            logger.info("diffusion.flux_convrot_fused: not installed (%s)", exc)
    return result


def install_eager_rdna(transformer: Any, logger: Any = None) -> dict:
    """``install`` at load for FLUX.3 when all ConvRot Linears are native (nothing to arm); bit-identical."""
    if flux_convrot_fused_disabled():
        uninstall()
        return {}
    if transformer is None or type(transformer).__name__ != "Flux3Transformer2DModel":
        return {}
    native = sum(1 for m in transformer.modules() if _gemm.rdna_native_rotated(m))
    cuda_native = (
        sum(1 for m in transformer.modules() if _gemm.cuda_native_rotated(m))
        if _cuda_native_allowed()
        else 0
    )
    if not (native + cuda_native) or (native + cuda_native) != _rotated_linears(transformer):
        return {}
    result = install(transformer, logger)
    patches = result.get("patches") or {}
    if not any(patches.values()):
        return {}
    out: dict = {"patches": patches}
    if native:
        out["rdna_native"] = native
    if cuda_native:
        out["cuda_native"] = cuda_native
    return out


def uninstall() -> None:
    with _LOCK:
        _uninstall_span_single()
        for key, stock in list(_STOCK.items()):
            owner, attr = key
            if isinstance(owner, str):
                continue
            if getattr(getattr(owner, attr, None), _MARK, False):
                setattr(owner, attr, stock)
        _STOCK.clear()
        _CLS.clear()


def is_installed() -> bool:
    return bool(_SPAN_STOCK) or any(not isinstance(k[0], str) for k in _STOCK)


def call_counts() -> dict:
    return {k: v[0] for k, v in _CALLS.items()}
