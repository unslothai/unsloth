# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.x STG: ltx-core's per-head gate placement on perturbed self-attention.

diffusers' ``LTX2PerturbedAttnProcessor`` blends the attention output with the value projection and then multiplies
the blend by the per-head gates, so a perturbed row (``all_perturbed`` or a 0 row of ``perturbation_mask``) returns
``gates * v``. ltx-core 1.6.0 (CHANGELOG "Fixed": STG no longer applies per-head attention gates to the value
projection used to bypass attention, fully perturbed and mixed batches, video and audio) gates only the attention
output: ``out = gates * attn * m + v * (1 - m)``, and ``v`` alone when every row is perturbed. Unperturbed rows and
DiTs without gates (``to_gate_logits is None``) are unchanged.

``LtxCoreSTGPerturbedAttnProcessor`` is the stock ``__call__`` with that order; ``install_ltx2_stg_gates`` swaps it
in for every stock perturbed processor of the pipe's LTX-2.x DiTs (state carried over), after the fused q/k RoPE
install, whose perturbed processor uses the same order itself. A diffusers whose ``__call__`` differs from the
audited 0.42.1 body is left alone. ``UNSLOTH_LTX25_STG_GATES=0`` keeps diffusers' order (also in the fused
processor). No heavy imports at module import."""

from __future__ import annotations

import hashlib
import inspect
import os
from functools import lru_cache
from typing import Any, Optional

STG_GATES_ENV = "UNSLOTH_LTX25_STG_GATES"
_STOCK_CLS = "LTX2PerturbedAttnProcessor"
# sha256 (first 16 hex) of ``inspect.getsource`` of diffusers 0.42.1 ``LTX2PerturbedAttnProcessor.__call__``.
KNOWN_STOCK_FINGERPRINTS = frozenset({"ab3b88fd4d262072"})
STATS = {"installed": 0}


def stg_gates_enabled() -> bool:
    return (os.environ.get(STG_GATES_ENV) or "1").strip().lower() not in ("0", "off", "false", "no")


def _fingerprint(cls: Any) -> Optional[str]:
    try:
        return hashlib.sha256(inspect.getsource(cls.__call__).encode()).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        return None


def ltxcore_gate_and_blend(
    attn: Any, hidden_states: Any, value: Any, gate_logits: Any, perturbation_mask: Any
):
    """ltx-core's tail on the attention output (``[B, T, H*D]``): per-head gates first, then the perturbation blend
    with the ungated value projection."""
    import torch

    if gate_logits is not None:
        hidden_states = hidden_states.unflatten(2, (attn.heads, -1))
        gates = 2.0 * torch.sigmoid(gate_logits)
        hidden_states = (hidden_states * gates.unsqueeze(-1)).flatten(2, 3)
    if perturbation_mask is not None:
        hidden_states = torch.lerp(value, hidden_states, perturbation_mask)
    return hidden_states


@lru_cache(maxsize = None)
def processor_class() -> Any:
    """The ltx-core-order subclass of diffusers' stock perturbed processor; None when diffusers lacks it or its
    ``__call__`` is not the audited body."""
    try:
        import torch
        from diffusers.models.transformers import transformer_ltx2 as ltx2
    except Exception:  # noqa: BLE001
        return None
    base = getattr(ltx2, _STOCK_CLS, None)
    if base is None or _fingerprint(base) not in KNOWN_STOCK_FINGERPRINTS:
        return None

    class LtxCoreSTGPerturbedAttnProcessor(base):
        """diffusers 0.42.1 ``LTX2PerturbedAttnProcessor.__call__`` with ltx-core's gate / blend order."""

        _unsloth_ltxcore_stg = True

        def __call__(
            self,
            attn,
            hidden_states,
            encoder_hidden_states = None,
            attention_mask = None,
            query_rotary_emb = None,
            key_rotary_emb = None,
            perturbation_mask = None,
            all_perturbed = None,
        ):
            batch_size, sequence_length, _ = (
                hidden_states.shape
                if encoder_hidden_states is None
                else encoder_hidden_states.shape
            )
            if attention_mask is not None:
                attention_mask = attn.prepare_attention_mask(
                    attention_mask, sequence_length, batch_size
                )
                attention_mask = attention_mask.view(
                    batch_size, attn.heads, -1, attention_mask.shape[-1]
                )
            if encoder_hidden_states is None:
                encoder_hidden_states = hidden_states

            value = attn.to_v(encoder_hidden_states)
            if all_perturbed is None:
                all_perturbed = (
                    torch.all(perturbation_mask == 0) if perturbation_mask is not None else False
                )

            if all_perturbed:
                hidden_states = value
            else:
                gate_logits = (
                    attn.to_gate_logits(hidden_states) if attn.to_gate_logits is not None else None
                )
                query = attn.to_q(hidden_states)
                key = attn.to_k(encoder_hidden_states)
                query = attn.norm_q(query)
                key = attn.norm_k(key)
                if query_rotary_emb is not None:
                    if attn.rope_type == "interleaved":
                        query = ltx2.apply_interleaved_rotary_emb(query, query_rotary_emb)
                        key = ltx2.apply_interleaved_rotary_emb(
                            key, key_rotary_emb if key_rotary_emb is not None else query_rotary_emb
                        )
                    elif attn.rope_type == "split":
                        query = ltx2.apply_split_rotary_emb(query, query_rotary_emb)
                        key = ltx2.apply_split_rotary_emb(
                            key, key_rotary_emb if key_rotary_emb is not None else query_rotary_emb
                        )
                query = query.unflatten(2, (attn.heads, -1))
                key = key.unflatten(2, (attn.heads, -1))
                hidden_states = ltx2.dispatch_attention_fn(
                    query,
                    key,
                    value.unflatten(2, (attn.heads, -1)),
                    attn_mask = attention_mask,
                    dropout_p = 0.0,
                    is_causal = False,
                    backend = self._attention_backend,
                    parallel_config = self._parallel_config,
                )
                hidden_states = hidden_states.flatten(2, 3).to(query.dtype)
                hidden_states = ltxcore_gate_and_blend(
                    attn, hidden_states, value, gate_logits, perturbation_mask
                )

            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            return hidden_states

    LtxCoreSTGPerturbedAttnProcessor.__module__ = __name__
    return LtxCoreSTGPerturbedAttnProcessor


def install_ltx2_stg_gates(pipe: Any, logger: Any = None) -> int:
    """Swap every stock perturbed processor of the pipe's LTX-2.x DiTs for the ltx-core-order subclass. Returns the
    processors now in ltx-core order (the fused q/k RoPE ones included); 0 when off or unaudited."""
    if not stg_gates_enabled():
        return 0
    cls = processor_class()
    try:
        from .diffusion_autoopt.targets import denoiser_dits
        dits = denoiser_dits(pipe)
    except Exception:  # noqa: BLE001
        dits = [getattr(pipe, "transformer", None)]
    count = 0
    unaudited = set()
    for dit in dits:
        if dit is None or type(dit).__name__ != "LTX2VideoTransformer3DModel":
            continue
        for module in dit.modules():
            if type(module).__name__ != "LTX2Attention":
                continue
            proc = getattr(module, "processor", None)
            if proc is None:
                continue
            if getattr(proc, "_unsloth_ltxcore_stg", False):
                count += 1
                continue
            if type(proc).__name__ != _STOCK_CLS:
                continue
            if cls is None or type(proc) is not cls.__mro__[1]:
                unaudited.add(type(proc).__name__)
                continue
            new = cls.__new__(cls)
            new.__dict__.update(proc.__dict__)
            try:
                module.set_processor(new)
            except Exception:  # noqa: BLE001
                module.processor = new
            count += 1
    STATS["installed"] += count
    if logger is not None:
        if count:
            logger.info(
                f"video.ltx2: ltx-core STG gate order on {count} perturbed attention processors"
            )
        if unaudited:
            logger.info(
                f"video.ltx2: STG gate order skipped unaudited processors {sorted(unaudited)}"
            )
    return count
