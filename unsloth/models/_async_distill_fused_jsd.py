# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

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

ASYNC_DISTILL_FUSED_JSD_CALLS = {"fused": 0, "stock": 0}
# Store reason strings, not exceptions: a traceback keeps frame tensors alive.
_FAILED = []

# Digests of the TRL 1.14.2-1.19.0 loss bodies that the fused path re-implements.
_TRL_DIGESTS = {
    "_jsd_loss_chunk": "03a27fe5a7685c7b6a4b4e7e8338abe650209bf31a2e104970ce8a97044be6a1",
    "_chunked_jsd_loss": "e41cddf2be1040aa249af3b3e00f5452bfa53e8ab3043336c4fa9e8d051eefd4",
}

_logger = logging.getLogger(__name__)
# torch 2.12-2.14 Dynamo fails tracing a checkpointed chunk loop of more than one chunk ("lift_tracked_freevar_to_input
# should not be called on root SubgraphTracer"; fixed in 2.15). There a compiled call longer than one chunk stays a
# graph break running eagerly; every other compiled call traces the chunk loop as one graph.
_TORCH_VERSION = tuple(
    int(v) for v in torch.__version__.split("+")[0].split(".")[:2] if v.isdigit()
)
_TRACE_MULTI_CHUNK = not ((2, 12) <= _TORCH_VERSION < (2, 15))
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


def _takes_kwarg(kernel, name):
    try:
        return name in inspect.signature(kernel).parameters
    except (TypeError, ValueError):
        return False


def _takes_tail(kernel):
    return _takes_kwarg(kernel, "return_score_tail")


def _stable_tail(log_probs, mask):
    # log(1 - sum p) without logsumexp's rounding; keeps TRL's 1 - 1e-7 clamp (a lower floor changes the objective).
    lp = torch.where(mask, log_probs, torch.full_like(log_probs, -math.inf))
    m, i = lp.max(dim = -1, keepdim = True)
    none = ~torch.isfinite(m)
    m = torch.where(none, torch.zeros_like(m), m)
    rest = torch.exp(lp - m).scatter(-1, i, 0.0).sum(dim = -1, keepdim = True)
    log_sum = torch.clamp(m + torch.log1p(rest), max = -1e-7)
    tail = torch.log(-torch.expm1(log_sum))
    return torch.where(none, torch.zeros_like(tail), tail)


def _fp32_logits(kernel, weight):
    # TRL scores in fp32: a 16-bit head needs the kernel's fp32-output GEMM, not 16-bit logits.
    if weight.dtype == torch.float32:
        return True
    if weight.dtype != torch.bfloat16 or weight.device.type != "cuda":
        return False
    space = kernel.__globals__
    mode = space.get("_logits_mode")
    if not callable(mode) or not space.get("_RECOMPUTE_FP32", True):
        return False
    return bool(mode(weight.device, weight.dtype)[0])


def _fused_ok(kernel, hidden, weight, bias, logit_scale, softcap, target_ids, temperature):
    if kernel is None or _FAILED:
        return False
    if os.environ.get("UNSLOTH_ASYNC_DISTILL_FUSED_JSD", "1") == "0":
        return False
    # The fp32 head switch keeps TRL's loop, which runs the fp32 head matmul.
    if os.environ.get("UNSLOTH_ASYNC_DISTILL_FP32_HEAD", "0") == "1":
        return False
    if not (isinstance(hidden, torch.Tensor) and isinstance(weight, torch.Tensor)):
        return False
    for x in (hidden, weight, bias):
        if x is not None and type(x) not in (torch.Tensor, torch.nn.Parameter):
            return False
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
        return False
    if bias is not None and (bias.dtype != weight.dtype or bias.numel() != weight.shape[0]):
        return False
    # A trainable 16-bit bias: the kernel's bias gradient measured ~30x further from fp64 than TRL's (L4, bf16).
    if bias is not None and bias.requires_grad and bias.dtype != torch.float32:
        return False
    # Kernel reads 0 scale/softcap as "unset"; TRL applies a literal 0, so those stay on TRL.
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
    exact_tail = add_tail_bucket and _takes_tail(kernel)
    with torch.autocast(device_type = lm_head_weight.device.type, enabled = False):
        # The entropy metric rides the score pass's vocabulary tiles (one projection fewer) when zoo offers it. A row
        # without a valid candidate skips that pass, so such a batch (TRL drops empty supports) keeps the metric pass.
        joined = (
            os.environ.get("UNSLOTH_ASYNC_DISTILL_JOIN_ENTROPY", "1") != "0"
            and _takes_kwarg(kernel, "return_score_entropy")
            and bool(candidate_mask.any(-1).all())
        )
        score_kwargs = dict(kwargs, score_ids = ids)
        if exact_tail:
            # Through 1 - sum p a confident student's tail gradient cancels in fp32 (or is clamped to 0).
            score_kwargs["return_score_tail"] = True
        if joined:
            score_kwargs["return_score_entropy"] = True
        stats = kernel(hidden_valid, lm_head_weight, ids[:, 0], **score_kwargs)
        student_scores = stats[1]
        if exact_tail:
            student_tail = stats[2]
        if joined:
            per_token_entropy = stats[-1].detach()
        else:
            with torch.no_grad():
                _, per_token_entropy = kernel(
                    hidden_valid.detach(),
                    lm_head_weight.detach(),
                    torch.zeros_like(ids[:, 0]),
                    return_entropy = True,
                    entropy_requires_grad = False,
                    **{
                        **kwargs,
                        "bias": lm_head_bias.detach() if lm_head_bias is not None else None,
                    },
                )

    student_scores = student_scores.float()
    neg_inf = torch.full(
        (), float("-inf"), dtype = student_scores.dtype, device = student_scores.device
    )
    student_support_logps = torch.where(candidate_mask, student_scores, neg_inf)
    teacher_support_logps = torch.where(candidate_mask, teacher_target_logps, neg_inf)

    if exact_tail:
        stock_log_probs, support_mask = module._add_tail_bucket(
            student_support_logps, candidate_mask
        )
        # The kernel's tail counts each id once; TRL subtracts a repeated candidate per copy, so keep its tail there.
        sorted_ids = torch.sort(ids, dim = -1).values
        repeated = ((sorted_ids[..., 1:] == sorted_ids[..., :-1]) & (sorted_ids[..., 1:] >= 0)).any(
            dim = -1, keepdim = True
        )
        student_tail = torch.where(
            repeated,
            stock_log_probs[..., -1:],
            student_tail.to(stock_log_probs.dtype).unsqueeze(-1),
        )
        student_log_probs = torch.cat([student_support_logps, student_tail], dim = -1)
        teacher_tail = _stable_tail(teacher_support_logps.float(), candidate_mask)
        teacher_log_probs = torch.cat(
            [teacher_support_logps, teacher_tail.to(teacher_support_logps.dtype)], dim = -1
        )
    elif add_tail_bucket:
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

    dtype = torch.promote_types(hidden_valid.dtype, jsd.dtype)
    return (
        loss.to(dtype),
        jsd_sum.to(dtype),
        entropy_sum.to(dtype),
        teacher_entropy_sum.to(dtype),
        per_teacher_stats.to(torch.promote_types(hidden_valid.dtype, per_teacher_stats.dtype)),
    )


def _traced_chunk_loss(module, args, chunk_size):
    # TRL's _chunked_jsd_loss (digest pinned) under compile: the same checkpointed chunks and sums, but iterating a
    # ceil-div chunk count. TRL's range(0, n, chunk_size) makes Dynamo specialize n (a recompile per token count);
    # the chunk count only guards n's chunk range.
    hidden_valid, lm_head_weight, lm_head_bias, logit_scale, final_logit_softcapping = args[:5]
    target_ids, teacher_target_logps, valid_candidate_mask, beta, temperature = args[5:10]
    add_tail_bucket, teacher_id_idx, num_teachers = args[10:13]
    loss = hidden_valid.new_zeros(())
    jsd_sum = hidden_valid.new_zeros(())
    entropy_sum = hidden_valid.new_zeros(())
    teacher_entropy_sum = hidden_valid.new_zeros(())
    per_teacher_stats = hidden_valid.new_zeros(3 * num_teachers)
    for chunk in range((hidden_valid.size(0) + chunk_size - 1) // chunk_size):
        start = chunk * chunk_size
        end = start + chunk_size
        out = torch.utils.checkpoint.checkpoint(
            module._jsd_loss_chunk,
            hidden_valid[start:end],
            lm_head_weight,
            lm_head_bias,
            logit_scale,
            final_logit_softcapping,
            target_ids[start:end],
            teacher_target_logps[start:end],
            valid_candidate_mask[start:end],
            beta,
            temperature,
            add_tail_bucket,
            teacher_id_idx[start:end] if teacher_id_idx is not None else None,
            num_teachers,
            use_reentrant = False,
        )
        loss = loss + out[0]
        jsd_sum = jsd_sum + out[1]
        entropy_sum = entropy_sum + out[2]
        teacher_entropy_sum = teacher_entropy_sum + out[3]
        per_teacher_stats = per_teacher_stats + out[4]
    return loss, jsd_sum, entropy_sum, teacher_entropy_sum, per_teacher_stats


def _count(key):
    if not torch.compiler.is_compiling():
        ASYNC_DISTILL_FUSED_JSD_CALLS[key] = ASYNC_DISTILL_FUSED_JSD_CALLS.get(key, 0) + 1


def patch_async_distill_fused_jsd(module, log = None):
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
        if torch.compiler.is_compiling():
            # The fused checks read tensor values, which would break the one-graph trace.
            if _TRACE_MULTI_CHUNK or hidden_valid.size(0) <= chunk_size:
                return _traced_chunk_loss(module, args, chunk_size)
            return _eager_loss_outside_graph(*args, chunk_size)
        return _eager_loss(*args, chunk_size)

    def _eager_loss(*args):
        args, chunk_size = args[:-1], args[-1]
        kernel = _kernel()
        (
            hidden_valid,
            lm_head_weight,
            lm_head_bias,
            logit_scale,
            final_logit_softcapping,
            target_ids,
        ) = args[:6]
        temperature = args[9]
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
                reason = f"{type(e).__name__}: {e}"
                _FAILED.append(reason)
                log(
                    f"Unsloth: fused AsyncDistillation JSD loss failed, using TRL's chunked loop: {reason}"
                )
            else:
                _count("fused")
                return out
        _count("stock")
        return original(*args, chunk_size)

    _eager_loss_outside_graph = torch.compiler.disable(_eager_loss)

    _chunked_jsd_loss._unsloth_fused_jsd = True
    module._chunked_jsd_loss = _chunked_jsd_loss
    return True
