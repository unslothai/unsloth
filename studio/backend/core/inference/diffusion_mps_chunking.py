# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stream discrete MPS denoiser activations in bounded torch chunks."""

from __future__ import annotations

from typing import Any

from .diffusion_device import mps_is_discrete


_CHUNKABLE_MLP_ATTRS = frozenset({"img_mlp", "txt_mlp", "feed_forward", "ff", "ff_context"})
_CHUNKABLE_NORM_ATTRS = frozenset(
    {
        "attention_norm1",
        "attention_norm2",
        "ffn_norm1",
        "ffn_norm2",
        "img_norm1",
        "img_norm2",
        "norm",
    }
)


def install_discrete_mps_chunked_mlp(
    transformer: Any,
    logger: Any = None,
    chunk_tokens: int = 1024,
) -> int:
    """Chunk token-wise FFN / MLP and plain 1-arg block norms along the token dimension when
    M > 2*chunk_tokens on discrete MPS across all DiT architectures (Qwen-Image-2.1 img_mlp,
    Z-Image feed_forward + RMSNorms, FLUX ff/ff_context, etc.), writing chunks into a single
    pre-allocated output buffer to avoid torch.cat doubling and extra 1 GiB MPS heap slabs."""
    if not mps_is_discrete() or transformer is None:
        return 0
    import torch

    wrapped = 0
    wrapped_norms = 0
    covered: list[str] = []
    for name, mod in transformer.named_modules():
        if not name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        is_mlp = leaf in _CHUNKABLE_MLP_ATTRS
        is_norm = leaf in _CHUNKABLE_NORM_ATTRS and type(mod).__name__ in ("RMSNorm", "LayerNorm")
        if not is_mlp and not is_norm:
            continue
        if any(name.startswith(prefix + ".") for prefix in covered):
            continue
        if getattr(mod, "_unsloth_mps_chunked_mlp", False):
            covered.append(name)
            continue
        orig_forward = mod.forward

        def _make_chunked(fn: Any):
            def _chunked_forward(x: Any, *args: Any, **kwargs: Any) -> Any:
                if (
                    not args
                    and not kwargs
                    and isinstance(x, torch.Tensor)
                    and x.device.type == "mps"
                    and x.ndim == 3
                    and x.shape[1] > chunk_tokens * 2
                ):
                    sync = getattr(getattr(torch, "mps", None), "synchronize", None)
                    out = None
                    seq_len = int(x.shape[1])
                    for idx, start in enumerate(range(0, seq_len, chunk_tokens)):
                        end = min(start + chunk_tokens, seq_len)
                        part = fn(x[:, start:end])
                        if out is None:
                            out = torch.empty(
                                (x.shape[0], seq_len, *part.shape[2:]),
                                dtype = part.dtype,
                                device = part.device,
                            )
                        out[:, start:end] = part
                        del part
                        if callable(sync) and (idx & 3) == 3:
                            sync()
                    return out
                return fn(x, *args, **kwargs)

            return _chunked_forward

        mod.forward = _make_chunked(orig_forward)
        mod._unsloth_mps_chunked_mlp = True
        covered.append(name)
        if is_mlp:
            wrapped += 1
        else:
            wrapped_norms += 1
    if (wrapped or wrapped_norms) and logger is not None:
        logger.info(
            "diffusion.mps_chunking: chunked FFN/MLP on %d block(s) and %d norm(s) of %s (chunk=%d tokens)",
            wrapped,
            wrapped_norms,
            type(transformer).__name__,
            chunk_tokens,
        )
    return wrapped


def _apply_zimage_rope_chunk(x_in: Any, freqs_chunk: Any) -> Any:
    import torch

    x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
    fc = (
        freqs_chunk.unsqueeze(2) if freqs_chunk.ndim == 3 else freqs_chunk.unsqueeze(0).unsqueeze(2)
    )
    x_out = torch.view_as_real(x * fc).flatten(3)
    return x_out.type_as(x_in)


def _apply_qwen_rope_chunk(x_in: Any, freqs_chunk: Any) -> Any:
    import torch

    x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
    fc = freqs_chunk.unsqueeze(1) if freqs_chunk.ndim == 2 else freqs_chunk.unsqueeze(2)
    x_out = torch.view_as_real(x * fc).flatten(3)
    return x_out.type_as(x_in)


def _make_chunked_zimage_attn_processor(orig_proc: Any, chunk_tokens: int) -> Any:
    import torch
    import torch.nn.functional as F

    base_cls = type(orig_proc)

    class DiscreteMpsChunkedZImageAttnProcessor(base_cls):
        _unsloth_mps_chunked_attn = True

        def __call__(
            self,
            attn: Any,
            hidden_states: Any,
            encoder_hidden_states: Any = None,
            attention_mask: Any = None,
            freqs_cis: Any = None,
        ) -> Any:
            if (
                not isinstance(hidden_states, torch.Tensor)
                or hidden_states.device.type != "mps"
                or hidden_states.ndim != 3
                or hidden_states.shape[1] <= chunk_tokens * 2
                or getattr(self, "_parallel_config", None) is not None
                or torch.is_grad_enabled()
                or encoder_hidden_states is not None
            ):
                return super().__call__(
                    attn,
                    hidden_states,
                    encoder_hidden_states = encoder_hidden_states,
                    attention_mask = attention_mask,
                    freqs_cis = freqs_cis,
                )

            B, M, dim = (
                int(hidden_states.shape[0]),
                int(hidden_states.shape[1]),
                int(hidden_states.shape[2]),
            )
            heads = int(attn.heads)
            head_dim = dim // heads
            in_dtype = hidden_states.dtype
            dev = hidden_states.device
            sync = getattr(getattr(torch, "mps", None), "synchronize", None)

            mask = attention_mask
            if mask is not None and mask.ndim == 2:
                mask = mask[:, None, None, :]
            sliced_mask = mask is not None and mask.ndim >= 2 and mask.shape[-2] != 1

            def _freqs_slice(s0: int, s1: int) -> Any:
                if freqs_cis is None:
                    return None
                return freqs_cis[:, s0:s1] if freqs_cis.ndim >= 3 else freqs_cis[s0:s1]

            # Build contiguous [B, H, M, D] K and V in small token slices to avoid multi-heap spikes.
            K = torch.empty((B, heads, M, head_dim), dtype = in_dtype, device = dev)
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                kc = attn.to_k(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                if attn.norm_k is not None:
                    kc = attn.norm_k(kc)
                if freqs_cis is not None:
                    kc = _apply_zimage_rope_chunk(kc, _freqs_slice(s0, s1))
                K[:, :, s0:s1, :] = kc.to(in_dtype).permute(0, 2, 1, 3)
                del kc
                if callable(sync) and (idx & 3) == 3:
                    sync()

            V = torch.empty((B, heads, M, head_dim), dtype = in_dtype, device = dev)
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                vc = attn.to_v(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                V[:, :, s0:s1, :] = vc.to(in_dtype).permute(0, 2, 1, 3)
                del vc
                if callable(sync) and (idx & 3) == 3:
                    sync()

            out_layer = attn.to_out[0]
            out_dim = int(getattr(out_layer, "out_features", dim))
            output = torch.empty((B, M, out_dim), dtype = in_dtype, device = dev)
            has_drop = len(attn.to_out) > 1
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                qc = attn.to_q(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                if attn.norm_q is not None:
                    qc = attn.norm_q(qc)
                if freqs_cis is not None:
                    qc = _apply_zimage_rope_chunk(qc, _freqs_slice(s0, s1))
                qc = qc.to(in_dtype).permute(0, 2, 1, 3)
                mask_c = mask[..., s0:s1, :] if sliced_mask else mask
                ac = F.scaled_dot_product_attention(
                    qc, K, V, attn_mask = mask_c, dropout_p = 0.0, is_causal = False
                )
                del qc
                ac = ac.permute(0, 2, 1, 3).flatten(2, 3).to(in_dtype)
                oc = out_layer(ac)
                del ac
                if has_drop:
                    oc = attn.to_out[1](oc)
                output[:, s0:s1, :] = oc
                del oc
                if callable(sync) and (idx & 1) == 1:
                    sync()
            del K, V
            return output

    inst = DiscreteMpsChunkedZImageAttnProcessor()
    inst.__dict__.update(orig_proc.__dict__)
    return inst


def _make_chunked_qwen_double_attn_processor(orig_proc: Any, chunk_tokens: int) -> Any:
    import torch
    import torch.nn.functional as F

    base_cls = type(orig_proc)

    class DiscreteMpsChunkedQwenDoubleAttnProcessor(base_cls):
        _unsloth_mps_chunked_attn = True

        def __call__(
            self,
            attn: Any,
            hidden_states: Any,
            encoder_hidden_states: Any = None,
            encoder_hidden_states_mask: Any = None,
            attention_mask: Any = None,
            image_rotary_emb: Any = None,
        ) -> Any:
            if (
                encoder_hidden_states is None
                or attention_mask is not None
                or not isinstance(hidden_states, torch.Tensor)
                or hidden_states.device.type != "mps"
                or hidden_states.ndim != 3
                or hidden_states.shape[1] <= chunk_tokens * 2
                or getattr(self, "_parallel_config", None) is not None
                or torch.is_grad_enabled()
            ):
                return super().__call__(
                    attn,
                    hidden_states,
                    encoder_hidden_states = encoder_hidden_states,
                    encoder_hidden_states_mask = encoder_hidden_states_mask,
                    attention_mask = attention_mask,
                    image_rotary_emb = image_rotary_emb,
                )

            B, seq_img, dim = (
                int(hidden_states.shape[0]),
                int(hidden_states.shape[1]),
                int(hidden_states.shape[2]),
            )
            seq_txt = int(encoder_hidden_states.shape[1])
            total_seq = seq_txt + seq_img
            head_dim = int(attn.inner_dim) // int(attn.heads)
            heads = int(attn.heads)
            in_dtype = hidden_states.dtype
            dev = hidden_states.device
            sync = getattr(getattr(torch, "mps", None), "synchronize", None)

            joint_mask = None
            if encoder_hidden_states_mask is not None:
                image_mask = torch.ones((B, seq_img), dtype = torch.bool, device = dev)
                joint_mask = torch.cat([encoder_hidden_states_mask, image_mask], dim = 1)[
                    :, None, None, :
                ]

            img_freqs = txt_freqs = None
            if image_rotary_emb is not None:
                img_freqs, txt_freqs = image_rotary_emb

            # Build joint [text, image] K and V directly into [B, H, total_seq, D] with no duplicate cat.
            K = torch.empty((B, heads, total_seq, head_dim), dtype = in_dtype, device = dev)
            V = torch.empty((B, heads, total_seq, head_dim), dtype = in_dtype, device = dev)

            tk = attn.add_k_proj(encoder_hidden_states).unflatten(-1, (-1, head_dim))
            if attn.norm_added_k is not None:
                tk = attn.norm_added_k(tk)
            if txt_freqs is not None:
                tk = _apply_qwen_rope_chunk(tk, txt_freqs)
            K[:, :, :seq_txt, :] = tk.to(in_dtype).permute(0, 2, 1, 3)
            del tk

            tv = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (-1, head_dim))
            V[:, :, :seq_txt, :] = tv.to(in_dtype).permute(0, 2, 1, 3)
            del tv

            for idx, s0 in enumerate(range(0, seq_img, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, seq_img)
                kc = attn.to_k(hidden_states[:, s0:s1]).unflatten(-1, (-1, head_dim))
                if attn.norm_k is not None:
                    kc = attn.norm_k(kc)
                if img_freqs is not None:
                    f_c = img_freqs[s0:s1] if img_freqs.ndim == 2 else img_freqs[:, s0:s1]
                    kc = _apply_qwen_rope_chunk(kc, f_c)
                K[:, :, seq_txt + s0 : seq_txt + s1, :] = kc.to(in_dtype).permute(0, 2, 1, 3)
                del kc
                vc = attn.to_v(hidden_states[:, s0:s1]).unflatten(-1, (-1, head_dim))
                V[:, :, seq_txt + s0 : seq_txt + s1, :] = vc.to(in_dtype).permute(0, 2, 1, 3)
                del vc
                if callable(sync) and (idx & 3) == 3:
                    sync()

            # Text queries (small sequence)
            tq = attn.add_q_proj(encoder_hidden_states).unflatten(-1, (-1, head_dim))
            if attn.norm_added_q is not None:
                tq = attn.norm_added_q(tq)
            if txt_freqs is not None:
                tq = _apply_qwen_rope_chunk(tq, txt_freqs)
            tq = tq.to(in_dtype).permute(0, 2, 1, 3)
            ta = F.scaled_dot_product_attention(
                tq, K, V, attn_mask = joint_mask, dropout_p = 0.0, is_causal = False
            )
            del tq
            txt_attn_output = attn.to_add_out(
                ta.permute(0, 2, 1, 3).flatten(2, 3).to(in_dtype).contiguous()
            )
            del ta

            # Image queries streamed in chunks directly into img_attn_output
            out_layer = attn.to_out[0]
            out_dim = int(getattr(out_layer, "out_features", dim))
            img_attn_output = torch.empty((B, seq_img, out_dim), dtype = in_dtype, device = dev)
            has_drop = len(attn.to_out) > 1
            for idx, s0 in enumerate(range(0, seq_img, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, seq_img)
                qc = attn.to_q(hidden_states[:, s0:s1]).unflatten(-1, (-1, head_dim))
                if attn.norm_q is not None:
                    qc = attn.norm_q(qc)
                if img_freqs is not None:
                    f_c = img_freqs[s0:s1] if img_freqs.ndim == 2 else img_freqs[:, s0:s1]
                    qc = _apply_qwen_rope_chunk(qc, f_c)
                qc = qc.to(in_dtype).permute(0, 2, 1, 3)
                ac = F.scaled_dot_product_attention(
                    qc, K, V, attn_mask = joint_mask, dropout_p = 0.0, is_causal = False
                )
                del qc
                ac = ac.permute(0, 2, 1, 3).flatten(2, 3).to(in_dtype).contiguous()
                oc = out_layer(ac)
                del ac
                if has_drop:
                    oc = attn.to_out[1](oc)
                img_attn_output[:, s0:s1, :] = oc
                del oc
                if callable(sync) and (idx & 1) == 1:
                    sync()
            del K, V
            return img_attn_output, txt_attn_output

    inst = DiscreteMpsChunkedQwenDoubleAttnProcessor()
    inst.__dict__.update(orig_proc.__dict__)
    return inst


def _make_chunked_flux3_attn_processor(orig_proc: Any, chunk_tokens: int) -> Any:
    import torch
    import torch.nn.functional as F
    from diffusers.models.embeddings import apply_rotary_emb

    base_cls = type(orig_proc)

    class DiscreteMpsChunkedFlux3AttnProcessor(base_cls):
        _unsloth_mps_chunked_attn = True

        def __call__(
            self,
            attn: Any,
            hidden_states: Any,
            attention_mask: Any = None,
            image_rotary_emb: Any = None,
        ) -> Any:
            if (
                not isinstance(hidden_states, torch.Tensor)
                or hidden_states.device.type != "mps"
                or hidden_states.ndim != 3
                or hidden_states.shape[1] <= chunk_tokens * 2
                or getattr(attn, "fused_projections", False)
                or getattr(self, "_parallel_config", None) is not None
                or torch.is_grad_enabled()
            ):
                return super().__call__(
                    attn,
                    hidden_states,
                    attention_mask = attention_mask,
                    image_rotary_emb = image_rotary_emb,
                )

            B, M, dim = (
                int(hidden_states.shape[0]),
                int(hidden_states.shape[1]),
                int(hidden_states.shape[2]),
            )
            heads = int(attn.heads)
            head_dim = int(getattr(attn, "head_dim", dim // heads))
            in_dtype = hidden_states.dtype
            dev = hidden_states.device
            sync = getattr(getattr(torch, "mps", None), "synchronize", None)

            mask = attention_mask
            if mask is not None and mask.ndim == 2:
                mask = mask[:, None, None, :]
            sliced_mask = mask is not None and mask.ndim >= 2 and mask.shape[-2] != 1

            def _rot_slice(s0: int, s1: int) -> Any:
                if image_rotary_emb is None:
                    return None
                cos_f, sin_f = image_rotary_emb
                if cos_f.ndim == 2:
                    return (cos_f[s0:s1], sin_f[s0:s1])
                return (cos_f[:, s0:s1], sin_f[:, s0:s1])

            # Build contiguous [B, H, M, D] K and V in small token slices.
            K = torch.empty((B, heads, M, head_dim), dtype = in_dtype, device = dev)
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                kc = attn.to_k(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                kc = attn.norm_k(kc.float())
                if image_rotary_emb is not None:
                    kc = apply_rotary_emb(kc, _rot_slice(s0, s1), sequence_dim = 1)
                K[:, :, s0:s1, :] = kc.to(in_dtype).permute(0, 2, 1, 3)
                del kc
                if callable(sync) and (idx & 3) == 3:
                    sync()

            V = torch.empty((B, heads, M, head_dim), dtype = in_dtype, device = dev)
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                vc = attn.to_v(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                V[:, :, s0:s1, :] = vc.to(in_dtype).permute(0, 2, 1, 3)
                del vc
                if callable(sync) and (idx & 3) == 3:
                    sync()

            out_layer = attn.to_out[0]
            out_dim = int(getattr(out_layer, "out_features", dim))
            output = torch.empty((B, M, out_dim), dtype = in_dtype, device = dev)
            has_drop = len(attn.to_out) > 1
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                qc = attn.to_q(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                qc = attn.norm_q(qc.float())
                if image_rotary_emb is not None:
                    qc = apply_rotary_emb(qc, _rot_slice(s0, s1), sequence_dim = 1)
                qc = qc.to(in_dtype).permute(0, 2, 1, 3)
                mask_c = mask[..., s0:s1, :] if sliced_mask else mask
                ac = F.scaled_dot_product_attention(
                    qc, K, V, attn_mask = mask_c, dropout_p = 0.0, is_causal = False
                )
                del qc
                ac = ac.permute(0, 2, 1, 3).flatten(2, 3).to(in_dtype)
                oc = out_layer(ac)
                del ac
                if has_drop:
                    oc = attn.to_out[1](oc)
                output[:, s0:s1, :] = oc
                del oc
                if callable(sync) and (idx & 1) == 1:
                    sync()
            del K, V
            return output

    inst = DiscreteMpsChunkedFlux3AttnProcessor()
    inst.__dict__.update(orig_proc.__dict__)
    return inst


def install_discrete_mps_chunked_attention(
    transformer: Any,
    logger: Any = None,
    chunk_tokens: int = 1024,
) -> int:
    """Wrap supported DiT attention processors (ZSingleStreamAttnProcessor,
    QwenDoubleStreamAttnProcessor2_0, Flux3AttnProcessor) on discrete MPS so 2K sequences stream
    Q/norm/RoPE/SDPA/out in ``chunk_tokens`` slices instead of holding 8-10 full-sequence tensors
    across 1 GiB MPS heaps."""
    if not mps_is_discrete() or transformer is None:
        return 0
    wrapped = 0
    for mod in transformer.modules():
        proc = getattr(mod, "processor", None)
        if proc is None or getattr(proc, "_unsloth_mps_chunked_attn", False):
            continue
        pname = type(proc).__name__
        if pname == "ZSingleStreamAttnProcessor":
            repl = _make_chunked_zimage_attn_processor(proc, chunk_tokens)
        elif pname == "QwenDoubleStreamAttnProcessor2_0":
            repl = _make_chunked_qwen_double_attn_processor(proc, chunk_tokens)
        elif pname in ("Flux3AttnProcessor", "UnslothFlux3StridedAttnProcessor"):
            repl = _make_chunked_flux3_attn_processor(proc, chunk_tokens)
        else:
            continue
        if callable(getattr(mod, "set_processor", None)):
            mod.set_processor(repl)
        else:
            mod.processor = repl
        wrapped += 1
    if wrapped and logger is not None:
        logger.info(
            "diffusion.mps_chunking: chunked streaming attention on %d %s layer(s) (chunk=%d tokens)",
            wrapped,
            type(transformer).__name__,
            chunk_tokens,
        )
    return wrapped


def install_discrete_mps_flux3_const_mod(transformer: Any, logger: Any = None) -> int:
    """Deduplicate broadcast-constant per-token timestep embeddings on FLUX.3 modulation heads
    (Flux3Modulation / Flux3AdaLayerNorm) on discrete MPS.

    Flux3Transformer2DModel expands a single [B, 1, 3072] timestep vector to [B, S, 3072] and runs
    6x 54 MiB BF16 Linear(3072, 9216) heads across all S tokens — wasting ~200 GFLOPs of emulated
    BF16 matmul and holding up to 800 MiB of identical repeated fp32 rows in VRAM at 2K. Collapsing
    constant-along-S inputs to [B, 1, 3072] -> Linear -> expand(B, S, -1) is bit-identical and
    cuts both compute and VRAM by Sx."""
    if not mps_is_discrete() or transformer is None:
        return 0
    import torch

    wrapped = 0
    for mod in transformer.modules():
        cname = type(mod).__name__
        if cname not in ("Flux3Modulation", "Flux3AdaLayerNorm"):
            continue
        if getattr(mod, "_unsloth_mps_const_mod", False):
            continue
        orig_forward = mod.forward

        def _is_const_seq(t: Any) -> bool:
            if not isinstance(t, torch.Tensor) or t.ndim != 3 or t.shape[1] <= 1:
                return False
            if t.stride(1) == 0:
                return True
            return bool(torch.equal(t[:, :1].expand_as(t), t))

        if cname == "Flux3Modulation":

            def _make_mod_fwd(m: Any, fn: Any):
                def _const_mod_forward(temb: Any) -> Any:
                    if (
                        isinstance(temb, torch.Tensor)
                        and temb.device.type == "mps"
                        and _is_const_seq(temb)
                    ):
                        out1 = m.linear(temb[:, :1])
                        return out1.expand(temb.shape[0], temb.shape[1], out1.shape[-1])
                    return fn(temb)

                return _const_mod_forward

            mod.forward = _make_mod_fwd(mod, orig_forward)
        else:

            def _make_ada_fwd(m: Any, fn: Any):
                def _const_ada_forward(hidden_states: Any, temb: Any) -> Any:
                    if (
                        isinstance(temb, torch.Tensor)
                        and temb.device.type == "mps"
                        and _is_const_seq(temb)
                    ):
                        emb = m.linear(m.act_fn(temb[:, :1]))
                        scale, shift = torch.chunk(emb, 2, dim = -1)
                        return m.norm(hidden_states) * (1 + scale) + shift
                    return fn(hidden_states, temb)

                return _const_ada_forward

            mod.forward = _make_ada_fwd(mod, orig_forward)
        mod._unsloth_mps_const_mod = True
        wrapped += 1
    if wrapped and logger is not None:
        logger.info(
            "diffusion.mps_chunking: deduplicated constant-timestep modulation on %d %s head(s)",
            wrapped,
            type(transformer).__name__,
        )
    return wrapped
