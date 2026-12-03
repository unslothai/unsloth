# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""AsyncDistillation's JSD loss over the teacher's sparse support, scored straight from hidden states.

TRL's `_chunked_jsd_loss` projects 256 rows at a time to fp32 [256, vocab] logits, runs a full log_softmax, exp and
entropy over them, and re-runs all of it under checkpoint in backward. Only the K support log-probs and the entropy
leave that chunk, so the zoo fused head kernel computes exactly those (score_ids, one vocabulary pass with a
recomputing backward) plus a detached entropy, and the [rows, K] divergence math stays TRL's own."""

import functools
import hashlib
import inspect
import io
import logging
import math
import os
import textwrap
import tokenize
import ast

import torch

__all__ = ["patch_async_distill_fused_jsd", "ASYNC_DISTILL_FUSED_JSD_CALLS"]

# Engagement counters: "fused" calls took the kernel, "stock" calls ran TRL's chunked loop.
ASYNC_DISTILL_FUSED_JSD_CALLS = {"fused": 0, "stock": 0}
_FAILED = []

# Token digests of TRL's `_jsd_loss_chunk` / `_chunked_jsd_loss` (docstrings and comments dropped), identical in TRL
# 1.14.2 through 1.19.0. Any other body keeps TRL's loop, since the fused path re-implements its semantics.
_TRL_DIGESTS = {
    "_jsd_loss_chunk": "03a27fe5a7685c7b6a4b4e7e8338abe650209bf31a2e104970ce8a97044be6a1",
    "_chunked_jsd_loss": "e41cddf2be1040aa249af3b3e00f5452bfa53e8ab3043336c4fa9e8d051eefd4",
}

_logger = logging.getLogger(__name__)
_OOM = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


def _token_digest(function):
    source = textwrap.dedent(inspect.getsource(inspect.unwrap(function)))
    node = ast.parse(source).body[0]
    lines = source.splitlines(True)
    first = node.body[0] if node.body else None
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        del lines[first.lineno - 1 : first.end_lineno]
    skip = (tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER)
    words = []
    for token in tokenize.generate_tokens(io.StringIO("".join(lines)).readline):
        if token.type in skip:
            continue
        words.append(
            tokenize.tok_name[token.type]
            if token.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE)
            else token.string
        )
    return hashlib.sha256("\x00".join(words).encode("utf-8")).hexdigest()


def _stock_mismatch(module):
    for name, digest in _TRL_DIGESTS.items():
        function = getattr(module, name, None)
        if not callable(function):
            return f"{name} is missing"
        try:
            if _token_digest(function) != digest:
                return f"{name} changed"
        except (OSError, TypeError, SyntaxError, tokenize.TokenError) as e:
            return f"{name} source unavailable ({e})"
    for name in ("_add_tail_bucket", "_jsd_divergence"):
        if not callable(getattr(module, name, None)):
            return f"{name} is missing"
    return None


def _kernel():
    try:
        from unsloth_zoo.fused_losses.fused_linear import fused_linear_logprobs
    except Exception:
        return None
    try:
        if "score_ids" not in inspect.signature(fused_linear_logprobs).parameters:
            return None
    except (TypeError, ValueError):
        return None
    return fused_linear_logprobs


def _fp32_logits(kernel, weight):
    # TRL scores in fp32: a 16-bit head must reach the kernel's fp32-output GEMM, not 16-bit rounded logits.
    if weight.dtype == torch.float32:
        return True
    if weight.dtype != torch.bfloat16 or weight.device.type != "cuda":
        return False
    mode = kernel.__globals__.get("_logits_mode")
    if not callable(mode):
        return False
    fp32_logits, exact = mode(weight.device, weight.dtype)
    return bool(fp32_logits or exact)


def _fused_ok(kernel, hidden, weight, bias, logit_scale, softcap, target_ids, temperature):
    if kernel is None or _FAILED:
        return False
    if os.environ.get("UNSLOTH_ASYNC_DISTILL_FUSED_JSD", "1") == "0":
        return False
    if not (isinstance(hidden, torch.Tensor) and isinstance(weight, torch.Tensor)):
        return False
    for x in (hidden, weight, bias):
        if x is not None and type(x) not in (torch.Tensor, torch.nn.Parameter):
            return False  # DTensor and other subclasses keep TRL's loop
    if (
        hidden.dim() != 2
        or target_ids.dim() != 2
        or hidden.shape[0] == 0
        or target_ids.shape[-1] == 0
    ):
        return False
    if hidden.device != weight.device or hidden.dtype not in (torch.bfloat16, torch.float32):
        return False
    if hidden.dtype != weight.dtype and weight.dtype != torch.float32:
        return False  # the kernel would round fp32 hidden states to the 16-bit head dtype
    if bias is not None and (bias.dtype != weight.dtype or bias.numel() != weight.shape[0]):
        return False
    # The kernel reads 0 as "no scale" / "no softcap"; TRL would apply a literal 0 (or divide by it).
    try:
        logit_scale = float(logit_scale)
        temperature = float(temperature)
        softcap = None if softcap is None else float(softcap)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(logit_scale) or logit_scale == 0.0:
        return False
    if softcap is not None and not (0.0 < softcap < math.inf):
        return False
    if not (0.0 < temperature < math.inf):
        return False
    if not _fp32_logits(kernel, weight):
        return False
    # An id past the student vocabulary makes TRL's gather raise; keep that error rather than score it as 0.
    return not bool((target_ids >= weight.shape[0]).any())


def _fused_jsd_loss(
    module,
    kernel,
    hidden_valid,
    lm_head_weight,
    lm_head_bias,
    logit_scale,
    final_logit_softcapping,
    target_ids,
    teacher_target_logps,
    valid_candidate_mask,
    beta,
    temperature,
    add_tail_bucket,
    teacher_id_idx,
    num_teachers,
):
    kwargs = dict(
        bias = lm_head_bias,
        temperature = float(temperature),
        logit_scale_multiply = float(logit_scale) if float(logit_scale) != 1.0 else 0.0,
        logit_softcapping = float(final_logit_softcapping)
        if final_logit_softcapping is not None
        else 0.0,
    )
    candidate_mask = valid_candidate_mask.to(torch.bool)
    ids = torch.where(candidate_mask, target_ids, torch.full_like(target_ids, -1))
    with torch.autocast(device_type = lm_head_weight.device.type, enabled = False):
        _, student_scores = kernel(hidden_valid, lm_head_weight, ids[:, 0], score_ids = ids, **kwargs)
        with torch.no_grad():
            # Every row has a valid target here, so every row gets its full-vocabulary entropy, as TRL logs it.
            _, per_token_entropy = kernel(
                hidden_valid.detach(),
                lm_head_weight.detach(),
                torch.zeros_like(ids[:, 0]),
                return_entropy = True,
                entropy_requires_grad = False,
                **{**kwargs, "bias": lm_head_bias.detach() if lm_head_bias is not None else None},
            )

    # From here on: TRL's `_jsd_loss_chunk` after its gather, on [rows, K] tensors.
    student_scores = student_scores.float()
    neg_inf = torch.full(
        (), float("-inf"), dtype = student_scores.dtype, device = student_scores.device
    )
    student_support_logps = torch.where(candidate_mask, student_scores, neg_inf)
    teacher_support_logps = torch.where(candidate_mask, teacher_target_logps, neg_inf)

    if add_tail_bucket:
        student_log_probs, support_mask = module._add_tail_bucket(
            student_support_logps, candidate_mask
        )
        teacher_log_probs, _ = module._add_tail_bucket(teacher_support_logps, candidate_mask)
    else:
        student_log_probs = student_support_logps - torch.logsumexp(
            student_support_logps, dim = -1, keepdim = True
        )
        teacher_log_probs = teacher_support_logps - torch.logsumexp(
            teacher_support_logps, dim = -1, keepdim = True
        )
        support_mask = candidate_mask

    jsd = module._jsd_divergence(
        student_log_probs, teacher_log_probs, beta = beta, support_mask = support_mask
    )
    loss = jsd.sum()

    with torch.no_grad():
        per_token_jsd = jsd.sum(dim = -1)
        jsd_sum = per_token_jsd.sum()
        entropy_sum = per_token_entropy.to(jsd.dtype).sum()

        safe_teacher_log_probs = torch.where(
            support_mask, teacher_log_probs, torch.zeros_like(teacher_log_probs)
        )
        teacher_probs = torch.where(
            support_mask, teacher_log_probs.exp(), torch.zeros_like(teacher_log_probs)
        )
        per_token_teacher_entropy = torch.nan_to_num(
            -(teacher_probs * safe_teacher_log_probs).sum(dim = -1), nan = 0.0
        )
        teacher_entropy_sum = per_token_teacher_entropy.sum()

        per_teacher_stats = jsd.new_zeros(3 * num_teachers)
        if teacher_id_idx is not None:
            stats = []
            for idx in range(num_teachers):
                teacher_mask = teacher_id_idx == idx
                stats.append(teacher_mask.sum().float())
                stats.append(per_token_jsd[teacher_mask].sum())
                stats.append(per_token_teacher_entropy[teacher_mask].sum())
            per_teacher_stats = torch.stack(stats)

    # TRL accumulates into hidden_valid.new_zeros, so its sums carry the promoted dtype.
    dtype = torch.promote_types(hidden_valid.dtype, jsd.dtype)
    return (
        loss.to(dtype),
        jsd_sum.to(dtype),
        entropy_sum.to(dtype),
        teacher_entropy_sum.to(dtype),
        per_teacher_stats.to(torch.promote_types(hidden_valid.dtype, per_teacher_stats.dtype)),
    )


def _count(key):
    if not torch.compiler.is_compiling():
        ASYNC_DISTILL_FUSED_JSD_CALLS[key] = ASYNC_DISTILL_FUSED_JSD_CALLS.get(key, 0) + 1


def patch_async_distill_fused_jsd(module, log = None):
    """Route `module._chunked_jsd_loss` through the zoo fused head kernel when TRL's loss is the known one.

    `UNSLOTH_ASYNC_DISTILL_FUSED_JSD=0` forces TRL's chunked loop. Returns True when the module was patched."""
    log = log or _logger.info
    original = getattr(module, "_chunked_jsd_loss", None)
    if not callable(original):
        return False
    if getattr(original, "_unsloth_fused_jsd", False):
        return True
    reason = _stock_mismatch(module)
    if reason is not None:
        log(
            f"Unsloth: TRL's AsyncDistillation JSD loss differs ({reason}); kept its chunked lm_head loop."
        )
        return False

    @functools.wraps(original)
    def _chunked_jsd_loss(
        hidden_valid,
        lm_head_weight,
        lm_head_bias,
        logit_scale,
        final_logit_softcapping,
        target_ids,
        teacher_target_logps,
        valid_candidate_mask,
        beta,
        temperature,
        add_tail_bucket,
        teacher_id_idx,
        num_teachers,
        chunk_size,
    ):
        args = (
            hidden_valid,
            lm_head_weight,
            lm_head_bias,
            logit_scale,
            final_logit_softcapping,
            target_ids,
            teacher_target_logps,
            valid_candidate_mask,
            beta,
            temperature,
            add_tail_bucket,
            teacher_id_idx,
            num_teachers,
        )
        kernel = _kernel()
        if _fused_ok(
            kernel,
            hidden_valid,
            lm_head_weight,
            lm_head_bias,
            logit_scale,
            final_logit_softcapping,
            target_ids,
            temperature,
        ):
            try:
                out = _fused_jsd_loss(module, kernel, *args)
            except _OOM:
                raise
            except Exception as e:
                _FAILED.append(e)
                log(
                    f"Unsloth: fused AsyncDistillation JSD loss failed, using TRL's chunked loop: {e}"
                )
            else:
                _count("fused")
                return out
        _count("stock")
        return original(*args, chunk_size)

    _chunked_jsd_loss._unsloth_fused_jsd = True
    module._chunked_jsd_loss = _chunked_jsd_loss
    return True
