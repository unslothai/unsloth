# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
import os
import triton
import triton.language as tl
import torch
from .utils import (
    calculate_settings,
    MAX_FUSED_SIZE,
    triton_tanh,
    triton_cast,
    torch_gpu_device,
    is_cdna,
    max_num_warps,
)
from .rope_embedding import _eviction_hints_ok
from ..rocm_build import is_rocm_torch
from transformers.models.llama.modeling_llama import logger
from unsloth_zoo.utils import Version

from unsloth_zoo.loss_utils import (
    patch_loss_functions as _patch_loss_functions,
    post_patch_loss_function,
)


# log1p / expm1 from tl.log / tl.exp only (Kahan's trick), so no libdevice is needed.
@triton.jit
def _log1p(x):
    # log(1 + x) for x >= 0, keeping x when 1 + x rounds to 1.
    u = 1.0 + x
    return tl.where(u == 1.0, x, tl.log(u) * (x / (u - 1.0)))


@triton.jit
def _softplus(x):
    return tl.maximum(x, 0.0) + _log1p(tl.exp(-tl.abs(x)))


@triton.jit
def _expm1_neg(x):
    # exp(-x) - 1 for x >= 0: Kahan's trick only below 1, where u - 1 cancels; past ~87 u is
    # subnormal and log(u) drifts from -x, so the trick would push the gradient past -1.
    u = tl.exp(-x)
    near_zero = tl.where(u == 1.0, -x, (u - 1.0) * (-x / tl.log(u)))
    return tl.where(x < 1.0, near_zero, u - 1.0)


def _cross_entropy_forward(
    logits_ptr,
    logits_row_stride: tl.constexpr,  # VOCAB_SIZE
    loss_ptr,
    logsumexp_ptr,
    labels_ptr,
    VOCAB_SIZE: tl.constexpr,  # vocab size
    BLOCK_SIZE: tl.constexpr,  # vocab block size
    DO_SOFTCAPPING: tl.constexpr,  # logit softcapping on
    SOFTCAP: tl.constexpr,  # softcap value
    DO_LOGIT_SCALING: tl.constexpr,  # logit scaling on
    LOGIT_SCALE: tl.constexpr,  # logit scale value
):
    """
    Cross Entropy Loss = 1/n sum [ -yi log(Pi) ]
    Pi = exp(xi) / sum(exp(xi))
    CE_i = -y log(p) = -y log[ exp(x) / sum(exp(x)) ]
         = -y [ x - log[sum(exp(x))] ]
         = y * (log[sum(exp(x))] - x)
    If y == 0: CE_i = 0
    If y == 1: CE_i = logsumexp - x

    logsumexp is also stable
    Take    y =         log[sum(exp(x))]
       exp(y) =             sum(exp(x))
       exp(y) =             sum(exp(x - c)*exp(c)) Since e^(x-c)*e^c = e^x
       exp(y) =      exp(c)*sum(exp(x - c))
           y  = log(exp(c)*sum(exp(x - c)))
           y  = c + log[sum(exp(x - c))]
    This means we can set c = max(x) to make sure
    exp(x - c) always is exp(x - max(x)).
    This ensures exp(x - max(x))'s maximum is 1 as exp(0) = 1.
    """
    row_idx = tl.program_id(0)
    logits_ptr += row_idx * triton_cast(logits_row_stride, tl.int64)
    loss_ptr += row_idx
    logsumexp_ptr += row_idx
    labels_ptr += row_idx

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < VOCAB_SIZE

    label_idx = tl.load(labels_ptr).to(tl.int32)
    logits = tl.load(logits_ptr + col_offsets, mask = mask, other = -float("inf")).to(tl.float32)

    # Cohere logit scaling t * x; Gemma 2 softcapping t * tanh(1/t * x).
    if DO_LOGIT_SCALING:
        logits = LOGIT_SCALE * logits
    # Do logit softcapping for Gemma 2: t * tanh(1/t * x)
    if DO_SOFTCAPPING:
        logits = SOFTCAP * triton_tanh(logits / SOFTCAP)
    if DO_LOGIT_SCALING or DO_SOFTCAPPING:
        # Either transform makes the -inf padding finite: -SOFTCAP via tanh, +inf via a negative scale.
        logits = tl.where(mask, logits, -float("inf"))

    c = tl.max(logits, 0)
    # One reduction that skips the label (col_offsets never equals -100); the label is added back below.
    sum_others = tl.sum(tl.where(col_offsets == label_idx, 0.0, tl.exp(logits - c)), 0)
    logsumexp = c + tl.log(sum_others)

    if label_idx != -100:
        x = tl.load(logits_ptr + label_idx).to(tl.float32)
        # Go logit scaling for Cohere: t * x
        if DO_LOGIT_SCALING:
            x = LOGIT_SCALE * x
        # Do logit softcapping for Gemma 2: t * tanh(1/t * x)
        if DO_SOFTCAPPING:
            x = SOFTCAP * triton_tanh(x / SOFTCAP)
        # lse - x rounds to 0 past a ~16.6 nat margin in fp32 (softmax collapse, arXiv 2610.31642).
        loss = _softplus(logsumexp - x)
        logsumexp = c + tl.log(sum_others + tl.exp(x - c))
    else:
        loss = 0.0
    tl.store(logsumexp_ptr, logsumexp)
    tl.store(loss_ptr, loss)


_cross_entropy_forward = triton.jit(_cross_entropy_forward)
_cross_entropy_forward = triton.heuristics(
    {
        "DO_SOFTCAPPING": lambda args: bool(args["DO_SOFTCAPPING"]),
        "DO_LOGIT_SCALING": lambda args: bool(args["DO_LOGIT_SCALING"]),
    }
)(_cross_entropy_forward)


@functools.lru_cache(maxsize = None)
def _chunked_evict_at(device_type, index):
    # Read-once chunks: evict_first helps T4 / L4 / A100, hurts H100 and B200; ROCm unmeasured.
    if device_type != "cuda" or is_rocm_torch(torch):
        return ""
    return "" if torch.cuda.get_device_capability(index)[0] in (9, 10) else "evict_first"


def _chunked_evict_policy(device):
    if not _eviction_hints_ok(device):
        return ""
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _chunked_evict_at(device.type, index)


# (BLOCK_SIZE, num_warps, max vocab) for the chunked forward, measured faster on T4 / A100 / B200 / sm120.
# A100 at Gemma 262144 was mixed across torch versions, so larger vocabs keep the default.
# B200: 8192-wide chunks at 4 warps run 1.5-1.9x faster than one 65536-wide chunk at 32 warps
# (128256 / 151936 / 262144 vocabs, bf16), since each program then needs a fraction of the registers.
# sm120 (RTX PRO 6000): the same 8192 / 4 config is 1.09-1.41x faster; 16K and 32K chunks tie with it.
_CHUNKED_FORWARD_CONFIGS = {
    (7, 5): (16384, 8, None),
    (8, 0): (16384, 8, 163840),
    (10, 0): (8192, 4, None),
    (12, 0): (8192, 4, None),
}


@functools.lru_cache(maxsize = None)
def _chunked_forward_config_at(device_type, index, vocab_size):
    if device_type == "cuda" and not is_rocm_torch(torch):
        capability = tuple(torch.cuda.get_device_capability(index))
        config = _CHUNKED_FORWARD_CONFIGS.get(capability)
        if config is not None and (config[2] is None or vocab_size <= config[2]):
            return config[0], config[1]
    return MAX_FUSED_SIZE, max_num_warps()


def _chunked_forward_config(device, vocab_size):
    index = device.index
    if index is None and device.type == "cuda":
        index = torch.cuda.current_device()
    return _chunked_forward_config_at(device.type, index, vocab_size)


def _chunked_cross_entropy_forward(
    logits_ptr,
    logits_row_stride: tl.constexpr,  # logits row stride (vocab)
    loss_ptr,
    logsumexp_ptr,
    logsumexp_others_ptr,
    labels_ptr,
    VOCAB_SIZE: tl.constexpr,  # vocab size
    N_CHUNKS: tl.constexpr,  # vocab chunks per row
    BLOCK_SIZE: tl.constexpr,  # vocab block size
    DO_SOFTCAPPING: tl.constexpr,  # logit softcapping on
    SOFTCAP: tl.constexpr,  # softcap value
    DO_LOGIT_SCALING: tl.constexpr,  # logit scaling on
    LOGIT_SCALE: tl.constexpr,  # logit scale value
    EVICT: tl.constexpr,  # logits load eviction policy
):
    """
    256K vocab divided in 4 chunks

    |-65536-| |-65536-| |-65536-| |-65536-|
    |-------| |-------| |-------| |-------|
    |-------| |-------| |-------| |-------|

    If y == 0: CE_i = 0
    If y == 1: CE_i = logsumexp - x

    Notice we can do logsumexp for each chunk and then
    logsumexp[chunk_sum(logsumexp)] == logsumexp

    chunk_sum = log[chunk_sum(logsumexp)]
              = log[exp(logsumexp(a)) + ... + exp(logsumexp(z))]
              = log[exp(log[sum(exp(a))]) + ... + exp(log[sum(exp(z))])]
              = log[sum(exp(a)) + ... + sum(exp(z))]
              = logsumexp(x)

    This means we can perform a logsumexp for each chunk, then do a
    final logsumexp reduction!

    Ie do: logsumexp(chunked_logsumexp) - x

    The loss itself is softplus(logsumexp(chunked_logsumexp_others) - x), where
    the others skip the label, so it does not round to 0 for confident labels.
    """
    row_idx = tl.program_id(0)
    chunk_idx = tl.program_id(1)
    logits_ptr += row_idx * triton_cast(logits_row_stride, tl.int64)
    loss_ptr += row_idx
    logsumexp_ptr += row_idx * N_CHUNKS + chunk_idx
    logsumexp_others_ptr += row_idx * N_CHUNKS + chunk_idx
    labels_ptr += row_idx

    col_offsets = chunk_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < VOCAB_SIZE

    label_idx = tl.load(labels_ptr).to(tl.int32)
    logits = tl.load(
        logits_ptr + col_offsets, mask = mask, other = -float("inf"), eviction_policy = EVICT
    ).to(tl.float32)

    # Cohere logit scaling t * x; Gemma 2 softcapping t * tanh(1/t * x).
    if DO_LOGIT_SCALING:
        logits = LOGIT_SCALE * logits
    if DO_SOFTCAPPING:
        logits = SOFTCAP * triton_tanh(logits / SOFTCAP)
    if DO_LOGIT_SCALING or DO_SOFTCAPPING:
        # Either transform makes the -inf padding finite: -SOFTCAP via tanh, +inf via a negative scale.
        logits = tl.where(mask, logits, -float("inf"))

    c = tl.max(logits, 0)
    # All -inf chunk (masked vocab range): shift by 0 so logsumexp is -inf, not NaN.
    c = tl.where(c == -float("inf"), 0.0, c)
    exp_logits = tl.exp(logits - c)
    # One reduction per chunk: the label chunk sums the other terms and adds the label back as a scalar.
    has_label = (label_idx >= chunk_idx * BLOCK_SIZE) & (label_idx < (chunk_idx + 1) * BLOCK_SIZE)
    if has_label:
        exp_logits = tl.where(col_offsets == label_idx, 0.0, exp_logits)
    sum_others = tl.sum(exp_logits, 0)
    logsumexp_others = c + tl.log(sum_others)
    logsumexp = logsumexp_others
    if has_label:
        x_label = tl.load(logits_ptr + label_idx).to(tl.float32)
        if DO_LOGIT_SCALING:
            x_label = LOGIT_SCALE * x_label
        if DO_SOFTCAPPING:
            x_label = SOFTCAP * triton_tanh(x_label / SOFTCAP)
        logsumexp = c + tl.log(sum_others + tl.exp(x_label - c))
    tl.store(logsumexp_others_ptr, logsumexp_others)

    if chunk_idx == 0:
        # logsumexp(chunked_logsumexp) - x, with the -x done separately.
        if label_idx != -100:
            x = tl.load(logits_ptr + label_idx).to(tl.float32)
            if DO_LOGIT_SCALING:
                x = LOGIT_SCALE * x
            if DO_SOFTCAPPING:
                x = SOFTCAP * triton_tanh(x / SOFTCAP)
            loss = -1.0 * x
        else:
            loss = 0.0
        tl.store(loss_ptr, loss)
    tl.store(logsumexp_ptr, logsumexp)


_chunked_cross_entropy_forward = triton.jit(_chunked_cross_entropy_forward)
_chunked_cross_entropy_forward = triton.heuristics(
    {
        "DO_SOFTCAPPING": lambda args: bool(args["DO_SOFTCAPPING"]),
        "DO_LOGIT_SCALING": lambda args: bool(args["DO_LOGIT_SCALING"]),
    }
)(_chunked_cross_entropy_forward)


def _cross_entropy_backward(
    logits_ptr,
    logits_row_stride: tl.constexpr,  # logits row stride (vocab)
    dlogits_ptr,
    dloss_ptr,
    dloss_row_stride: tl.constexpr,  # dloss row stride
    logsumexp_ptr,
    loss_ptr,
    labels_ptr,
    VOCAB_SIZE: tl.constexpr,  # vocab size
    BLOCK_SIZE: tl.constexpr,  # vocab block size
    DO_SOFTCAPPING: tl.constexpr,  # logit softcapping on
    SOFTCAP: tl.constexpr,  # softcap value
    DO_LOGIT_SCALING: tl.constexpr,  # logit scaling on
    LOGIT_SCALE: tl.constexpr,  # logit scale value
):
    """
    CE_i = -y log(P) = y * (log[sum(exp(x))] - x)
    dC/dx = d/dx (y * log[sum(exp(x))] - x * y)

    From https://en.wikipedia.org/wiki/LogSumExp
    d/dx logsumexp = exp(x) / sum(exp(x)) = softmax(x)

    dC/dx = y * exp(x) / sum(exp(x)) - d/dx (x * y)
    dC/dx = y * exp[ log[exp(x) / sum(exp(x))] ] using x = exp(log(x)) trick
    dC/dx = y * exp[x - logsumexp] - d/dx (x * y)

    If y == 0: dC/dx = 0
    If y == 1 and x == label: dC/dlabel = exp[x - logsumexp] - 1
    If y == 1 and x != label: dC/dx     = exp[x - logsumexp]

    exp[x - logsumexp] - 1 rounds to 0 for confident labels, so the label
    uses exp[-loss] - 1 = expm1(-loss) with the accurate forward loss.
    """
    row_idx = tl.program_id(0)
    block_idx = tl.program_id(1)

    logits_ptr += row_idx * triton_cast(logits_row_stride, tl.int64)
    dlogits_ptr += row_idx * triton_cast(logits_row_stride, tl.int64)
    dloss_ptr += row_idx * dloss_row_stride
    col_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < VOCAB_SIZE
    label_idx = tl.load(labels_ptr + row_idx).to(tl.int32)

    if label_idx != -100:
        dloss = tl.load(dloss_ptr)
    else:
        dloss = 0.0

    x = tl.load(logits_ptr + col_offsets, mask = mask, other = -float("inf")).to(tl.float32)

    # d/dx [s * x] = s for Cohere scaling; d/dx [t * tanh(1/t * x)] = 1 - tanh^2(1/t * x) for Gemma 2 softcapping.
    if DO_LOGIT_SCALING:
        # d/dx [s * x] = s
        x = x * LOGIT_SCALE

    # Do logit softcapping for Gemma 2: t * tanh(1/t * x)
    partial = x
    if DO_SOFTCAPPING:
        # d/dx [t * tanh(1/t * x)] = 1 - tanh^2(1/t * x)
        partial = triton_tanh(x / SOFTCAP)
        x = SOFTCAP * partial

    logsumexp = tl.load(logsumexp_ptr + row_idx)
    loss = tl.load(loss_ptr + row_idx)
    y = tl.exp(x - logsumexp)
    y = tl.where(
        col_offsets == label_idx,
        _expm1_neg(loss),  # exp(x - logsumexp) - 1 = exp(-loss) - 1
        y,  # exp(x - logsumexp)
    )

    if DO_LOGIT_SCALING:
        # d/dx [s * x] = s
        y = y * LOGIT_SCALE

    if DO_SOFTCAPPING:
        # d/dx [t * tanh(1/t * x)] = 1 - tanh^2(1/t * x)
        y = y * (1.0 - partial * partial)

    # If y == 0 then dC/dx = 0, and it is already masked to 0, so dloss = 0.
    tl.store(dlogits_ptr + col_offsets, dloss * y, mask = mask)


_cross_entropy_backward = triton.jit(_cross_entropy_backward)
_cross_entropy_backward = triton.heuristics(
    {
        "DO_SOFTCAPPING": lambda args: bool(args["DO_SOFTCAPPING"]),
        "DO_LOGIT_SCALING": lambda args: bool(args["DO_LOGIT_SCALING"]),
    }
)(_cross_entropy_backward)


# A label outside [0, vocab) that is not -100 makes the kernels read another row's logit (or past the end of the
# logits); F.cross_entropy rejects it. Checked with a device-side assert, so no host sync per call.
# UNSLOTH_CE_CHECK_LABELS=0 skips the check.
_CE_CHECK_LABELS = os.environ.get("UNSLOTH_CE_CHECK_LABELS", "1") != "0"
_ASSERT_ASYNC_MSG = "msg" in torch.ops.aten._assert_async.overloads()


def _check_ce_labels(labels, vocab_size):
    if labels.dtype not in (torch.int32, torch.int64):
        labels = labels.long()  # uint8 / int16 labels: compare without wrapping vocab_size
    bad = (labels != -100) & ((labels < 0) | (labels >= vocab_size))
    ok = torch.logical_not(bad.any())
    if _ASSERT_ASYNC_MSG:
        torch._assert_async(
            ok, "Unsloth: cross entropy label out of bounds (not -100 and outside [0, vocab_size))"
        )
    else:
        torch._assert_async(ok)


class Fast_CrossEntropyLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits,
        labels,
        logit_softcapping: float = 0,
        logit_scaling: float = 0,
    ):
        n_rows: int
        vocab_size: int
        n_rows, vocab_size = logits.shape
        device = logits.device
        logits = logits.contiguous()
        labels = labels.to(device).contiguous()
        if _CE_CHECK_LABELS:
            _check_ce_labels(labels, vocab_size)

        # Ceil division, not divmod: Dynamo cannot trace divmod on a symbolic size (dynamic=True).
        n_chunks: int = (vocab_size + MAX_FUSED_SIZE - 1) // MAX_FUSED_SIZE
        losses = torch.empty(n_rows, dtype = torch.float32, device = device)

        DO_SOFTCAPPING: bool = bool(logit_softcapping != 0)
        DO_LOGIT_SCALING: bool = bool(logit_scaling != 0)

        BLOCK_SIZE: int
        num_warps: int
        if n_chunks == 1:
            # Small vocabs <= 65336 (Llama, Mistral) versus large vocabs like Gemma 256K below.
            BLOCK_SIZE, num_warps = calculate_settings(vocab_size)
            if is_cdna():
                num_warps = num_warps // 2
            num_warps = min(num_warps, max_num_warps())
            logsumexp = torch.empty(n_rows, dtype = torch.float32, device = device)

            with torch_gpu_device(device):
                _cross_entropy_forward[(n_rows,)](
                    logits,
                    logits.stride(0),
                    losses,
                    logsumexp,
                    labels,
                    VOCAB_SIZE = vocab_size,
                    BLOCK_SIZE = BLOCK_SIZE,
                    DO_SOFTCAPPING = DO_SOFTCAPPING,
                    SOFTCAP = logit_softcapping,
                    DO_LOGIT_SCALING = DO_LOGIT_SCALING,
                    LOGIT_SCALE = logit_scaling,
                    num_warps = num_warps,
                    enable_fp_fusion = True,
                )
        else:
            # For large vocabs > 65336 like Gemma 256K
            BLOCK_SIZE, num_warps = _chunked_forward_config(device, vocab_size)
            n_chunks = (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE
            logsumexp = torch.empty(
                (
                    n_rows,
                    n_chunks,
                ),
                dtype = torch.float32,
                device = device,
            )
            logsumexp_others = torch.empty_like(logsumexp)

            with torch_gpu_device(device):
                _chunked_cross_entropy_forward[
                    (
                        n_rows,
                        n_chunks,
                    )
                ](
                    logits,
                    logits.stride(0),
                    losses,
                    logsumexp,
                    logsumexp_others,
                    labels,
                    VOCAB_SIZE = vocab_size,
                    N_CHUNKS = n_chunks,
                    BLOCK_SIZE = BLOCK_SIZE,
                    DO_SOFTCAPPING = DO_SOFTCAPPING,
                    SOFTCAP = logit_softcapping,
                    DO_LOGIT_SCALING = DO_LOGIT_SCALING,
                    LOGIT_SCALE = logit_scaling,
                    EVICT = _chunked_evict_policy(device),
                    num_warps = num_warps,
                    enable_fp_fusion = True,
                )
            # softplus(logsumexp(chunked_logsumexp_others) - x), with the -x done separately.
            logsumexp = torch.logsumexp(logsumexp, dim = 1)
            # Out of place: in-place ops on the returned tensor zero its compiled grads (torch 2.11).
            losses = torch.nn.functional.softplus(torch.logsumexp(logsumexp_others, dim = 1) + losses)
            losses = losses.masked_fill(labels == -100, 0)  # mask padding out

        ctx.save_for_backward(logits, logsumexp, losses, labels)
        ctx.DO_SOFTCAPPING = DO_SOFTCAPPING
        ctx.logit_softcapping = logit_softcapping
        ctx.DO_LOGIT_SCALING = DO_LOGIT_SCALING
        ctx.logit_scaling = logit_scaling
        return losses

    @staticmethod
    def backward(ctx, dlosses):
        logits, logsumexp, losses, labels = ctx.saved_tensors
        n_rows: int
        vocab_size: int
        n_rows, vocab_size = logits.shape
        # Preserve saved logits for other losses and repeated backward calls.
        dlogits = torch.empty_like(logits)

        BLOCK_SIZE: int = 4096
        n_blocks: int = (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE

        with torch_gpu_device(dlosses.device):
            _cross_entropy_backward[
                (
                    n_rows,
                    n_blocks,
                )
            ](
                logits,
                logits.stride(0),
                dlogits,
                dlosses,
                dlosses.stride(0),
                logsumexp,
                losses,
                labels,
                VOCAB_SIZE = vocab_size,
                BLOCK_SIZE = BLOCK_SIZE,
                DO_SOFTCAPPING = ctx.DO_SOFTCAPPING,
                SOFTCAP = ctx.logit_softcapping,
                DO_LOGIT_SCALING = ctx.DO_LOGIT_SCALING,
                LOGIT_SCALE = ctx.logit_scaling,
                num_warps = 8,
                enable_fp_fusion = True,
            )
        return (
            dlogits,
            None,
            None,
            None,
        )


def fast_cross_entropy_loss(
    logits,
    labels,
    logit_softcapping = 0,
    logit_scaling = 0,
    n_items = None,
):
    """
    Arguments:
        logits: (batch, seq_len, vocab_size)
        labels: (batch, seq_len,)
    Returns:
        losses: float
    """
    batch, seq_len, d = logits.shape
    assert labels.shape == (batch, seq_len)

    device = logits.device
    if device.type == "cpu":
        # Triton cannot read host tensors; the global loss patch also reaches CPU-resident models.
        x = logits.reshape(batch * seq_len, d).float()
        if logit_scaling:
            x = logit_scaling * x
        if logit_softcapping:
            x = logit_softcapping * torch.tanh(x / logit_softcapping)
        loss = torch.nn.functional.cross_entropy(
            x, labels.reshape(-1).long(), ignore_index = -100, reduction = "none"
        )
    else:
        loss = Fast_CrossEntropyLoss.apply(
            logits.reshape(batch * seq_len, d),
            labels.reshape(-1),
            logit_softcapping,
            logit_scaling,
        )
    if n_items is None:
        n_items = torch.count_nonzero(labels != -100)
    if torch.is_tensor(n_items):
        n_items = n_items.to(device)
        # No labelled tokens (all -100): loss 0 and zero grads, not 0 / 0 = NaN.
        n_items = torch.where(n_items == 0, torch.ones_like(n_items), n_items)
    elif n_items == 0:
        n_items = 1
    return loss.sum() / n_items


if (Version(torch.__version__) < Version("2.4.0")) and not hasattr(
    fast_cross_entropy_loss, "__wrapped__"
):
    fast_cross_entropy_loss = torch._disable_dynamo(fast_cross_entropy_loss)


def patch_loss_functions(torch_compile = True):
    _patch_loss_functions(fast_cross_entropy_loss, torch_compile = torch_compile)

    # Redirect LOSS_MAPPING aliases still on stock ForCausalLMLoss; drop once zoo floor has #656.
    try:
        import transformers.loss.loss_utils as _lu
        _unsloth_loss = _lu.LOSS_MAPPING.get("ForCausalLM")
        if _unsloth_loss is not None:
            for _key, _fn in list(_lu.LOSS_MAPPING.items()):
                if getattr(_fn, "__name__", "") == "ForCausalLMLoss":
                    _lu.LOSS_MAPPING[_key] = _unsloth_loss
    except (ImportError, AttributeError):
        pass
