# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import torch
from functools import lru_cache
from transformers.models.llama.modeling_llama import logger
import os

try:
    from ..out_of_memory import is_out_of_memory, out_of_memory_errors
except ImportError:  # loaded by its path, without the package

    def is_out_of_memory(error):
        return isinstance(error, torch.cuda.OutOfMemoryError)

    def out_of_memory_errors():
        return torch.cuda.OutOfMemoryError


torch_compile_options = {
    "epilogue_fusion": True,
    "max_autotune": True,
    "shape_padding": True,
    "trace.enabled": os.environ.get("UNSLOTH_COMPILE_DEBUG", "0") == "1",
    "triton.cudagraphs": False,
}

# Flex Attention supported from torch 2.5 onwards only
try:
    from torch.nn.attention.flex_attention import (
        flex_attention as _flex_attention,
        create_block_mask as _create_block_mask,
    )
    _flex_attention = torch.compile(_flex_attention, dynamic = True, options = torch_compile_options)
    HAS_FLEX_ATTENTION = False
except:
    HAS_FLEX_ATTENTION = False


if not HAS_FLEX_ATTENTION:

    @torch.compile(fullgraph = True, dynamic = True, options = torch_compile_options)
    def _compiled_slow_attention_softcapping(
        Q,
        K,
        V,
        causal_mask,
        self,
        bsz,
        kv_len,
        dropout_p = 0.0,
    ):
        # This rank's heads under tensor parallelism (models/tp_native.py); the config counts otherwise.
        n_heads = self.__dict__.get("_unsloth_tp_heads", self.config.num_attention_heads)
        head_dim = self.head_dim
        n_kv_heads = self.__dict__.get("_unsloth_tp_kv_heads", self.config.num_key_value_heads)
        n_groups = self.num_key_value_groups
        actual_q_len = Q.shape[-2]

        K = K[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, kv_len, head_dim)
        V = V[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, kv_len, head_dim)
        K = K.reshape(bsz, n_heads, kv_len, head_dim)
        V = V.reshape(bsz, n_heads, kv_len, head_dim)

        # Gemma 9b needs 256, not hidden_size // num_attention_heads (224).
        s = self.config.query_pre_attn_scalar
        t = self.config.attn_logit_softcapping

        Q = Q * torch.tensor(s**-0.5, dtype = Q.dtype)
        A = torch.matmul(Q, K.transpose(2, 3))
        A = t * torch.tanh(A / t)
        # 2D static masks index absolute positions; 4D masks are already per query row.
        if causal_mask.dim() == 2:
            A += causal_mask[kv_len - actual_q_len : kv_len, :kv_len]
        else:
            A += causal_mask[..., :actual_q_len, :kv_len]
        A = torch.nn.functional.softmax(A, dim = -1, dtype = torch.float32).to(Q.dtype)
        if dropout_p:
            A = torch.nn.functional.dropout(A, p = dropout_p)
        A = torch.matmul(A, V)
        A = A.transpose(1, 2).contiguous()
        A = A.reshape(bsz, actual_q_len, n_heads * head_dim)
        return A

    _SOFTCAP_EAGER = {}

    def _softcapping_attention(
        Q,
        K,
        V,
        causal_mask,
        self,
        bsz,
        q_len,
        dropout_p = 0.0,
    ):
        key = Q.device.type
        # Dropout runs eagerly: compiled, torch 2.13 to 2.14 draws another mask when a checkpoint replays the layer.
        if not dropout_p and not _SOFTCAP_EAGER.get(key):
            try:
                return _compiled_slow_attention_softcapping(Q, K, V, causal_mask, self, bsz, q_len)
            except out_of_memory_errors():
                raise
            except Exception as error:
                # Checkpoint control flow and OOM while compiling are not compile failures: latching eager would hide them.
                if type(error).__name__ in (
                    "_StopRecomputationError",
                    "CheckpointError",
                ) or is_out_of_memory(getattr(error, "inner_exception", None)):
                    raise
                # ROCm torch 2.11 inductor rejects this graph (inductor::_alloc_from_pool aliasing) on gfx1151.
                logger.warning_once(
                    f"Unsloth: compiled Gemma2 softcapping attention failed on {key}, using eager: {error}"
                )
                _SOFTCAP_EAGER[key] = True
        return _compiled_slow_attention_softcapping._torchdynamo_orig_callable(
            Q, K, V, causal_mask, self, bsz, q_len, dropout_p
        )

    def slow_attention_softcapping(
        Q,
        K,
        V,
        causal_mask,
        self,
        bsz,
        q_len,
        dropout_p = 0.0,
    ):
        # Inductor indexes the scores in int32; past 2**31 elements the last rows come back NaN.
        rows = max(
            1,
            (2**31 - 1)
            // (
                self.__dict__.get("_unsloth_tp_heads", self.config.num_attention_heads)
                * q_len
                * q_len
            ),
        )
        if bsz <= rows:
            return _softcapping_attention(Q, K, V, causal_mask, self, bsz, q_len, dropout_p)
        per_row_mask = causal_mask.dim() == 4 and causal_mask.shape[0] == bsz
        return torch.cat(
            [
                _softcapping_attention(
                    Q[i : i + rows],
                    K[i : i + rows],
                    V[i : i + rows],
                    causal_mask[i : i + rows] if per_row_mask else causal_mask,
                    self,
                    min(rows, bsz - i),
                    q_len,
                    dropout_p,
                )
                for i in range(0, bsz, rows)
            ]
        )

    create_flex_attention_causal_mask = None
    create_flex_attention_sliding_window_mask = None
else:
    # See pytorch-labs/attention-gym examples/flex_attn.ipynb. BSD 3-Clause License Copyright (c) 2023,
    # Driss Guessous, Horace He et al.
    import functools, math

    def generate_tanh_softcap(t):
        def tanh_softcap(x, b, h, q_idx, kv_idx):
            return t * torch.tanh(x / t)

        return tanh_softcap

    def causal_masker(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    @functools.lru_cache
    def sliding_window_masker(size = 4096):
        def sliding_window(b, h, q_idx, kv_idx):
            causal_mask = q_idx >= kv_idx
            window_mask = q_idx - kv_idx < size
            return causal_mask & window_mask

        return sliding_window

    @functools.lru_cache
    def create_block_mask(mask, n = 128):
        return _create_block_mask(
            mask,
            1,
            1,
            n,
            n,
            BLOCK_SIZE = 128,
            _compile = True,
        )

    def create_flex_attention_causal_mask(max_seq_length = 8192):
        causal_mask = create_block_mask(causal_masker, max_seq_length)
        return causal_mask

    def create_flex_attention_sliding_window_mask(max_seq_length = 8192, sliding_window = 4096):
        sliding_masker = sliding_window_masker(sliding_window)
        causal_mask = create_block_mask(sliding_masker, max_seq_length)
        return causal_mask

    @functools.lru_cache
    def flex_attention(s, t):
        scale = 1.0 / math.sqrt(s)
        score_mod = generate_tanh_softcap(t)
        return functools.partial(
            _flex_attention,
            score_mod = score_mod,
            scale = scale,
            enable_gqa = True,
        )

    def slow_attention_softcapping(Q, K, V, causal_mask, self, bsz, q_len):
        n_heads = self.__dict__.get("_unsloth_tp_heads", self.config.num_attention_heads)
        head_dim = self.head_dim
        s = self.config.query_pre_attn_scalar
        t = self.config.attn_logit_softcapping
        fx = flex_attention(s, t)
        A = fx(query = Q, key = K, value = V, block_mask = causal_mask)
        A = A.transpose(1, 2).contiguous()
        A = A.reshape(bsz, q_len, n_heads * head_dim)
        return A


torch_matmul = torch.matmul
torch_tanh = torch.tanh
torch_nn_functional_softmax = torch.nn.functional.softmax


def slow_inference_attention_softcapping(Q, K, V, causal_mask, self, bsz, kv_len):
    n_heads = self.__dict__.get("_unsloth_tp_heads", self.config.num_attention_heads)
    head_dim = self.head_dim
    n_kv_heads = self.__dict__.get("_unsloth_tp_kv_heads", self.config.num_key_value_heads)
    n_groups = self.num_key_value_groups
    actual_q_len = Q.shape[-2]

    K = K[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, kv_len, head_dim)
    V = V[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, kv_len, head_dim)
    K = K.reshape(bsz, n_heads, kv_len, head_dim)
    V = V.reshape(bsz, n_heads, kv_len, head_dim)

    # Gemma 9b uses 256, not hidden_size // num_attention_heads, so read the config.
    s = self.config.query_pre_attn_scalar
    t = self.config.attn_logit_softcapping

    Q = Q * torch.tensor(s**-0.5, dtype = Q.dtype)
    A = torch_matmul(Q, K.transpose(2, 3))

    A /= t
    torch_tanh(A, out = A)
    A *= t
    if causal_mask.dim() == 2:
        A += causal_mask[kv_len - actual_q_len : kv_len, :kv_len]
    else:
        A += causal_mask[..., :actual_q_len, :kv_len]
    A = torch_nn_functional_softmax(A, dim = -1, dtype = torch.float32).to(Q.dtype)
    A = torch_matmul(A, V)
    A = A.transpose(1, 2).contiguous()
    A = A.reshape(bsz, actual_q_len, n_heads * head_dim)
    return A
