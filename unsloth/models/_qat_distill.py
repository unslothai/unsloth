# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Quantization-aware distillation (QAD) for QAT + LoRA, with the student's own weights as the teacher.

`get_peft_model(..., qat_scheme = ..., qat_distill = coef)` (or `UNSLOTH_QAT_DISTILL=coef`) trains on

    loss = (1 - coef) * CE(student) + coef * KD(teacher || student)

where the student is the fake-quantized LoRA model and the teacher is the same model with its adapters off and every
fake quantizer off: the unquantized 16-bit base, scored under `torch.no_grad()`, with no second copy of any weight.
KD is TRL GKD's generalized JSD over `logits / temperature`: beta 0 is forward KL(teacher || student) (the default),
1 reverse KL, in between the JSD with mixture `(1 - beta) p_student + beta p_teacher`. Both terms are summed over the
tokens whose shifted label is not -100 and divided by `num_items_in_batch` when the Trainer passes it (gradient
accumulation exact), else by the local token count. Student and teacher run their decoders once each and return the
head input (UNSLOTH_RETURN_HIDDEN_STATES=1); the head projection, CE and KD then go through the zoo's chunked fused
linear losses, so no full logits tensor is built.

`qat_distill` accepts a coefficient in [0, 1], True (coef 1, pure KD), or a dict with `coef`, `beta`, `temperature`
and the opt-in `candidate_k` (KD over the teacher's top-k ids, renormalized over them; a different objective, CE
stays full).
Rounding frozen base weights onto the QAT grid in place (`_qat_round`) would turn the teacher into the quantized
base, so a model that distills keeps its 16-bit base weights and is never rounded."""

import contextlib
import math
import os

import torch

__all__ = [
    "qat_teacher",
    "qat_distill_config",
    "parse_qat_distill",
    "set_qat_distill",
    "qat_distill_compute_loss",
    "qat_distill_stats",
]

_ENV = "UNSLOTH_QAT_DISTILL"
_ATTR = "_unsloth_qat_distill"
_TEACHER_FLAG = "_unsloth_qat_teacher"
_ROUNDED_FLAG = "_unsloth_qat_rounded"  # _qat_round._FLAG
_STATS = {"steps": 0, "fused": 0, "dense": 0, "last_ce": None, "last_kd": None}
_DEFAULTS = {"coef": 1.0, "beta": 0.0, "temperature": 1.0}
_OPTIONAL = ("candidate_k",)
_KEYS = "coef, beta, temperature, candidate_k"


def qat_distill_stats():
    return dict(_STATS)


def _check(config):
    coef, beta, temperature = (float(config[k]) for k in ("coef", "beta", "temperature"))
    if not 0.0 <= coef <= 1.0:
        raise ValueError(f"Unsloth: qat_distill coef must be in [0, 1], got {coef}.")
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"Unsloth: qat_distill beta must be in [0, 1], got {beta}.")
    if not (0.0 < temperature < math.inf):
        raise ValueError(
            f"Unsloth: qat_distill temperature must be finite and > 0, got {temperature}."
        )
    out = {"coef": coef, "beta": beta, "temperature": temperature}
    k = config.get("candidate_k")
    if k is not None:
        if isinstance(k, bool) or float(k) != int(float(k)) or int(float(k)) < 1:
            raise ValueError(
                f"Unsloth: qat_distill candidate_k must be a positive integer, got {k!r}."
            )
        out["candidate_k"] = int(float(k))
    return out


def parse_qat_distill(value):
    """The QAD config for a `qat_distill` value, or None when off. None reads UNSLOTH_QAT_DISTILL."""
    if value is None:
        value = os.environ.get(_ENV, "").strip()
        if value.lower() in ("", "0", "false", "off", "no"):
            return None
        if value.lower() in ("1", "true", "on", "yes"):
            return dict(_DEFAULTS)
        if "=" in value:
            config = dict(_DEFAULTS)
            for part in value.split(","):
                key, _, number = part.partition("=")
                key = key.strip()
                if key not in config and key not in _OPTIONAL:
                    raise ValueError(f"Unsloth: {_ENV} has an unknown key {key!r}; use {_KEYS}.")
                config[key] = float(number)
            return _check(config)
        return _check({**_DEFAULTS, "coef": float(value)})
    if value is False:
        return None
    if value is True:
        return dict(_DEFAULTS)
    if isinstance(value, dict):
        unknown = set(value) - set(_DEFAULTS) - set(_OPTIONAL)
        if unknown:
            raise ValueError(
                f"Unsloth: qat_distill has unknown keys {sorted(unknown)}; use {_KEYS}."
            )
        return _check({**_DEFAULTS, **value})
    if isinstance(value, (int, float)):
        return _check({**_DEFAULTS, "coef": float(value)})
    raise TypeError(
        f"Unsloth: qat_distill must be a float, bool or dict, got {type(value).__name__}."
    )


def _unwrap(model):
    for _ in range(8):
        inner = getattr(model, "module", None)
        if isinstance(model, torch.nn.parallel.DistributedDataParallel) and inner is not None:
            model = inner
        elif getattr(model, "_orig_mod", None) is not None:
            model = model._orig_mod
        else:
            break
    return model


def qat_distill_config(model):
    """The QAD config stored on `model` (or a wrapper of it), else None."""
    return getattr(_unwrap(model), _ATTR, None)


def _rounded_modules(model):
    return [
        name
        for name, module in model.named_modules()
        if getattr(module._modules.get("weight_fake_quantizer"), "__dict__", {}).get(
            _ROUNDED_FLAG, False
        )
    ]


def _refuse_rounded(model):
    rounded = _rounded_modules(model)
    if rounded:
        raise RuntimeError(
            "Unsloth: qat_distill needs the 16-bit base weights as the teacher, but these were already rounded onto "
            f"the QAT grid in place: {', '.join(rounded[:4])}{' ...' if len(rounded) > 4 else ''}. Pass qat_distill "
            "to get_peft_model together with qat_scheme (or set UNSLOTH_QAT_ROUND_INPLACE=0 before it)."
        )


def set_qat_distill(model, value):
    """Store the QAD config for `value` on `model` and its inner models; returns it (None when off)."""
    config = parse_qat_distill(value)
    if config is None:
        # Turning it off clears what an earlier call stored, on the same owners, so plain CE comes back.
        inner = model
        for _ in range(8):
            try:
                if _ATTR in getattr(inner, "__dict__", {}):
                    delattr(inner, _ATTR)
            except Exception:
                pass
            if not hasattr(inner, "model") or not isinstance(inner.model, torch.nn.Module):
                break
            inner = inner.model
        return None
    _refuse_rounded(model)
    for owner in (model, getattr(model, "base_model", None), getattr(model, "model", None)):
        if getattr(getattr(owner, "config", None), "is_encoder_decoder", False):
            # The loss shifts labels and drops them from the forward, which is the causal LM contract only.
            raise ValueError(
                "Unsloth: qat_distill supports decoder-only causal language models; this model is "
                "encoder-decoder. Train it with qat_scheme alone."
            )
    inner = model
    for _ in range(8):
        try:
            setattr(inner, _ATTR, config)
        except Exception:
            pass
        if not hasattr(inner, "model") or not isinstance(inner.model, torch.nn.Module):
            break
        inner = inner.model
    print(
        f"Unsloth: QAT distillation on: loss = {1 - config['coef']:g} * CE + {config['coef']:g} * KD from the "
        f"16-bit base (beta {config['beta']:g}, temperature {config['temperature']:g}"
        + (
            f", KD over the teacher's top {config['candidate_k']} tokens"
            if config.get("candidate_k")
            else ""
        )
        + ")."
    )
    return config


def _forward_fake_quant_linears():
    try:
        from torchao.prototype import qat as prototype_qat
    except Exception:
        return ()
    return tuple(
        cls
        for cls in (
            getattr(prototype_qat, "NVFP4FakeQuantizedLinear", None),
            getattr(prototype_qat, "MXFakeQuantizedLinear", None),
        )
        if isinstance(cls, type)
    )


def _pass_through(x):
    return x


@contextlib.contextmanager
def qat_teacher(model):
    """Run `model` as its own QAD teacher: adapters off, every torchao fake quantizer off (weight, activation,
    embedding, NVFP4 / MX linears), restored on exit. No weight is copied or written."""
    from ._on_policy_distillation import _adapter_off, _peft_student

    student = _peft_student(model, "qat_distill")
    _refuse_rounded(student)
    try:
        from torchao.quantization.qat.fake_quantizer import FakeQuantizerBase
    except Exception:
        FakeQuantizerBase = None
    forward_linears = _forward_fake_quant_linears()
    quantizers, linears = [], []
    for module in student.modules():
        if FakeQuantizerBase is not None and isinstance(module, FakeQuantizerBase):
            # torchao before 0.16 has no `enabled` on Int4WeightFakeQuantizer: pass its input through instead.
            honours = "enabled" in vars(module)
            quantizers.append((module, getattr(module, "enabled", True), honours))
        elif forward_linears and isinstance(module, forward_linears):
            linears.append((module, getattr(module, _TEACHER_FLAG, False)))
    try:
        for module, _, honours in quantizers:
            module.enabled = False
            if not honours:
                module.__dict__["forward"] = _pass_through
        for module, _ in linears:
            setattr(module, _TEACHER_FLAG, True)
        with _adapter_off(student):
            yield student
    finally:
        for module, enabled, honours in quantizers:
            if honours:
                module.enabled = enabled
            else:
                module.__dict__.pop("forward", None)
                module.__dict__.pop("enabled", None)
        for module, flag in linears:
            setattr(module, _TEACHER_FLAG, flag)


def _shifted_labels(inputs):
    shift_labels = inputs.get("shift_labels", None)
    if shift_labels is not None:
        return shift_labels
    labels = inputs["labels"]
    try:
        from ..utils.packing import mask_packed_boundary_labels
        labels = mask_packed_boundary_labels(labels, inputs.get("packed_seq_lengths", None))
    except Exception:
        pass
    shifted = torch.full_like(labels, -100)
    shifted[..., :-1] = labels[..., 1:]
    return shifted


def _head(model):
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    head = get_output_embeddings() if callable(get_output_embeddings) else None
    return head if isinstance(head, torch.nn.Module) else None


def _fusable_head(head):
    """A head the fused losses can read as `weight` (+ the module's own weight / activation fake quantizers)."""
    if (
        head is None
        or hasattr(head, "modules_to_save")
        or hasattr(head, "lora_A")
        or hasattr(head, "base_layer")
    ):
        return False
    from .llama import lm_head_needs_forward

    if lm_head_needs_forward(head):
        return False
    weight = getattr(head, "weight", None)
    return (
        isinstance(weight, torch.Tensor)
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
        and weight.dim() == 2
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and not weight.is_meta
    )


def _transform(logits, scale, softcap, temperature):
    logits = logits.float()
    if scale != 1.0:
        logits = logits * scale
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    return logits / temperature


def _dense_row_losses(
    s,
    t,
    labels,
    beta,
    temperature,
    scale,
    softcap,
    candidate_k,
    ids_out = None,
):
    """(CE sum, KD sum) over rows of student logits `s` and teacher logits `t` (both [rows, V])."""
    vocab = s.shape[-1]
    s = _transform(s, scale, softcap, 1.0)
    t = _transform(t, scale, softcap, 1.0)
    ce = torch.nn.functional.cross_entropy(s, labels, reduction = "sum")
    s_kd, t_kd = s / temperature, t / temperature
    if candidate_k is not None:
        ids = t_kd.topk(min(int(candidate_k), vocab), dim = -1).indices
        if ids_out is not None:
            ids_out.copy_(ids)  # Preserve the actual tie choices of this topk.
        s_kd, t_kd = s_kd.gather(-1, ids), t_kd.gather(-1, ids)
    s_lp = torch.log_softmax(s_kd, dim = -1)
    t_lp = torch.log_softmax(t_kd, dim = -1)
    if beta == 0.0:
        kd = (t_lp.exp() * (t_lp - s_lp)).sum()
    elif beta == 1.0:
        kd = (s_lp.exp() * (s_lp - t_lp)).sum()
    else:
        m_lp = torch.logsumexp(
            torch.stack([s_lp + math.log(1 - beta), t_lp + math.log(beta)]), dim = 0
        )
        kd = (
            beta * (t_lp.exp() * (t_lp - m_lp)).sum()
            + (1 - beta) * (s_lp.exp() * (s_lp - m_lp)).sum()
        )
    return ce, kd


# float32 elements (rows * V) per dense-fallback chunk: bounds the float32 transients.
_DENSE_CHUNK_ELEMENTS = 1 << 24


def _dense_chunks(rows, vocab):
    step = max(1, _DENSE_CHUNK_ELEMENTS // max(int(vocab), 1))
    return [(i, min(i + step, rows)) for i in range(0, rows, step)]


class _ChunkedDenseQAD(torch.autograd.Function):
    """Dense CE / KD sums over row chunks. The forward stores each chunk's CE and KD gradients (the unchunked graph
    kept several float32 [tokens, V] copies); the backward only scales and adds them. ce_grad=False (pure KD) skips
    the CE gradient and returns a non-differentiable CE."""

    @staticmethod
    def forward(
        ctx, student, teacher, rows, labels, beta, temperature, scale, softcap, candidate_k, ce_grad
    ):
        vocab = student.shape[-1]
        s_flat, t_flat = student.reshape(-1, vocab), teacher.reshape(-1, vocab)
        need_grad = ctx.needs_input_grad[0]
        ce_grad = need_grad and ce_grad
        # float16 gradients stored before the loss scale is applied would underflow: keep those in float32.
        g_dtype = torch.bfloat16 if student.dtype == torch.bfloat16 else torch.float32
        g_ce = g_kd = kd_ids = None
        if need_grad:
            # In the Trainer fallback the logits are already transformed. Off the
            # selected support dKD/dlogit is zero. Keep full storage for other
            # transforms, extreme divisors and wide candidate sets.
            width = vocab
            if (
                candidate_k is not None
                and 0 < int(candidate_k) <= vocab // 8
                and not softcap
                and scale == 1.0
                and 1e-20 <= temperature <= 1e20
            ):
                width = int(candidate_k)
                kd_ids = rows.new_empty((rows.numel(), width), dtype = torch.long)
            g_kd = s_flat.new_empty((rows.numel(), width), dtype = g_dtype)
        if ce_grad:
            g_ce = s_flat.new_empty((rows.numel(), vocab), dtype = g_dtype)
        ce = kd = None
        for i, j in _dense_chunks(rows.numel(), vocab):
            idx = rows[i:j]
            with torch.enable_grad():
                s = s_flat.index_select(0, idx).detach().to(g_dtype).requires_grad_(need_grad)
                c, k = _dense_row_losses(
                    s, t_flat.index_select(0, idx), labels[i:j],
                    beta, temperature, scale, softcap, candidate_k,
                    ids_out = None if kd_ids is None else kd_ids[i:j],
                )  # fmt: skip
                if ce_grad:
                    g_ce[i:j] = torch.autograd.grad(c, s, retain_graph = True)[0]
                if need_grad:
                    grad_k = torch.autograd.grad(k, s)[0]
                    if kd_ids is not None:
                        grad_k = grad_k.gather(1, kd_ids[i:j])
                    g_kd[i:j].copy_(grad_k)
                    del grad_k
            c_sum, k_sum = c.detach(), k.detach()
            del s, c, k
            ce = c_sum if ce is None else ce + c_sum
            kd = k_sum if kd is None else kd + k_sum
        if ce is None:  # no labelled token: zero losses, zero gradients
            ce = kd = student.new_zeros((), dtype = torch.float32)
        if not ce_grad:
            ce = ce.clone()  # kd may be the same zero tensor
            ctx.mark_non_differentiable(ce)
        ctx.save_for_backward(rows, g_ce, g_kd, kd_ids)
        ctx.student_shape, ctx.student_dtype = student.shape, student.dtype
        return ce, kd

    @staticmethod
    def backward(ctx, grad_ce, grad_kd):
        rows, g_ce, g_kd, kd_ids = ctx.saved_tensors
        if g_kd is None:
            return (None,) * 10
        vocab = ctx.student_shape[-1]
        grad = g_kd.new_zeros((math.prod(ctx.student_shape[:-1]), vocab), dtype = ctx.student_dtype)
        for i, j in _dense_chunks(rows.numel(), vocab):
            g = 0.0
            if grad_ce is not None and g_ce is not None:
                g = g + grad_ce * g_ce[i:j].float()
            if grad_kd is not None:
                part = g_kd[i:j].float()
                if kd_ids is not None:
                    # Expand before applying upstream scales, including Inf/NaN.
                    part = part.new_zeros((j - i, vocab)).scatter_(1, kd_ids[i:j], part)
                g = g + grad_kd * part
                del part
            if torch.is_tensor(g):
                grad.index_copy_(0, rows[i:j], g.to(grad.dtype))
        return (grad.view(ctx.student_shape),) + (None,) * 9


def dense_qat_distill_losses(
    student_logits,
    teacher_logits,
    shift_labels,
    divisor,
    beta,
    temperature,
    scale = 1.0,
    softcap = 0.0,
    candidate_k = None,
    ce_grad = True,
):
    """(CE sum, KD sum) / divisor from full logits: the fallback, and the formula the fused path computes."""
    flat_labels = shift_labels.reshape(-1)
    rows = torch.nonzero(flat_labels != -100).reshape(-1)
    ce, kd = _ChunkedDenseQAD.apply(
        student_logits,
        teacher_logits.detach(),
        rows,
        flat_labels.index_select(0, rows),
        beta,
        temperature,
        scale,
        softcap,
        candidate_k,
        ce_grad,
    )
    return ce / divisor, kd / divisor


def _scaler(trainer):
    scaler = getattr(getattr(trainer, "accelerator", None), "scaler", None)
    if scaler is not None and scaler.is_enabled():
        return scaler.get_scale()
    return None


def qat_distill_compute_loss(
    trainer,
    model,
    inputs,
    num_items_in_batch = None,
    return_outputs = False,
    config = None,
):
    """The QAD training loss for one micro batch (see the module docstring), as Trainer.compute_loss returns it."""
    config = config or qat_distill_config(model)
    coef, beta, temperature = config["coef"], config["beta"], config["temperature"]
    candidate_k = config.get("candidate_k")
    unwrapped = _unwrap(model)
    try:
        unwrapped = trainer.accelerator.unwrap_model(model)
    except Exception:
        pass
    shift_labels = _shifted_labels(inputs)
    # Without labels the forward may slice to the last logits_to_keep positions; the losses score every shifted
    # label, so drop the slicing arguments too (a labelled training forward ignores them anyway).
    forward_inputs = {
        k: v
        for k, v in inputs.items()
        if k
        not in (
            "labels",
            "shift_labels",
            "num_items_in_batch",
            "logits_to_keep",
            "num_logits_to_keep",
        )
    }
    forward_inputs.setdefault("use_cache", False)
    # Structured outputs for both forwards: a config with return_dict = False would hand back tuples.
    forward_inputs["return_dict"] = True

    from .rl_replacements import (
        _unsloth_gkd_logit_transforms,
        _unsloth_grpo_returns_hidden_states,
        _unsloth_head_vocab_padded,
    )

    head = _head(unwrapped)
    fused = None
    try:
        from unsloth_zoo.fused_losses.fused_linear import (
            fused_linear_cross_entropy,
            fused_linear_jsd,
        )
        fused = (fused_linear_cross_entropy, fused_linear_jsd)
    except Exception:
        fused = None
    reason = None
    if fused is None:
        reason = "unsloth_zoo has no fused_linear_jsd / fused_linear_cross_entropy"
    elif not _fusable_head(head):
        reason = "the output head is not a plain dense projection"
    elif _unsloth_head_vocab_padded(unwrapped, head.weight):
        reason = "the output head is padded past unpadded_vocab_size"
    elif os.environ.get("UNSLOTH_FUSED_LINEAR", "1") == "0":
        reason = "UNSLOTH_FUSED_LINEAR=0"

    prior = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES")
    # Set either way: a caller's UNSLOTH_RETURN_HIDDEN_STATES=1 would hand the dense path hidden states as logits.
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1" if reason is None else "0"
    try:
        outputs = model(**forward_inputs)
        with torch.no_grad(), qat_teacher(unwrapped):
            teacher_outputs = model(**forward_inputs)
    finally:
        if prior is None:
            os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
        else:
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = prior
    student_states, teacher_states = outputs.logits, teacher_outputs.logits
    if reason is None and not (
        _unsloth_grpo_returns_hidden_states(unwrapped, student_states, head.weight)
        and _unsloth_grpo_returns_hidden_states(unwrapped, teacher_states, head.weight)
    ):
        reason = "the forward returned logits, not hidden states"

    scale, softcap = _unsloth_gkd_logit_transforms(unwrapped)
    device = head.weight.device if head is not None else student_states.device
    shift_labels = shift_labels.to(device)
    if num_items_in_batch is None:
        divisor = (shift_labels != -100).sum()
    else:
        divisor = num_items_in_batch
    divisor = (
        torch.as_tensor(divisor, device = device, dtype = torch.float32).reshape(-1)[:1].reshape(())
    )
    divisor = torch.where(divisor == 0, torch.ones_like(divisor), divisor)

    if reason is None:
        from .llama import fake_quantize_lm_head_inputs

        fused_ce, fused_jsd = fused
        student_states = student_states.to(device)
        teacher_states = teacher_states.to(device)
        # The student head runs fake-quantized, as the model's own fused CE does; the teacher reads the 16-bit base.
        s_hidden, s_weight = fake_quantize_lm_head_inputs(head, student_states, head.weight)
        scaling = _scaler(trainer)
        kd_extra = {}
        if candidate_k is not None:
            import inspect
            if "candidate_k" not in inspect.signature(fused_jsd).parameters:
                raise RuntimeError(
                    "Unsloth: qat_distill candidate_k needs a newer unsloth_zoo (fused_linear_jsd has no "
                    "candidate_k). Update unsloth_zoo, or drop candidate_k for the full-vocabulary KD."
                )
            kd_extra["candidate_k"] = min(candidate_k, head.weight.shape[0])
        # Fused CE computes gradients during forward. Pure KD only logs the CE scalar.
        with torch.set_grad_enabled(torch.is_grad_enabled() and coef < 1.0):
            ce = fused_ce(
                s_hidden,
                s_weight,
                head.bias,
                shift_labels,
                divisor = divisor,
                scaling = scaling,
                logit_scale_multiply = scale if scale != 1.0 else 0.0,
                logit_softcapping = softcap,
            )
        kd = fused_jsd(
            s_hidden,
            s_weight,
            teacher_states.detach(),
            head.weight.detach(),
            labels = shift_labels,
            beta = beta,
            temperature = temperature,
            student_bias = head.bias,
            teacher_bias = None if head.bias is None else head.bias.detach(),
            student_logit_scale = scale,
            student_logit_softcapping = softcap,
            teacher_logit_scale = scale,
            teacher_logit_softcapping = softcap,
            num_items_in_batch = divisor,
            scaling = scaling,
            **kd_extra,
        )
        _STATS["fused"] += 1
    else:
        from transformers.utils import logging

        logging.get_logger(__name__).warning_once(
            f"Unsloth: qat_distill computes full logits for both models ({reason}); expect much more memory."
        )
        if student_states.shape[-1] != teacher_states.shape[-1]:
            raise RuntimeError(
                "Unsloth: qat_distill could not obtain logits from the student and the teacher."
            )
        # The forward already applied the logit scale and softcapping to the logits it returned.
        ce, kd = dense_qat_distill_losses(
            student_states.to(device),
            teacher_states.to(device),
            shift_labels,
            divisor,
            beta,
            temperature,
            candidate_k = candidate_k,
            ce_grad = coef < 1.0,
        )
        _STATS["dense"] += 1

    loss = (1.0 - coef) * ce + coef * kd if coef < 1.0 else kd
    args = getattr(trainer, "args", None)
    if getattr(args, "average_tokens_across_devices", False) and num_items_in_batch is not None:
        processes = int(getattr(getattr(trainer, "accelerator", None), "num_processes", 1) or 1)
        tp_size = trainer.get_tp_size() if callable(getattr(trainer, "get_tp_size", None)) else 1
        loss = loss * (processes // max(int(tp_size or 1), 1))
    _STATS["steps"] += 1
    # Detached tensors, not floats: reading them here would sync the device every micro batch.
    _STATS["last_ce"], _STATS["last_kd"] = ce.detach(), kd.detach()
    loss = loss.to(inputs["labels"].device if "labels" in inputs else loss.device)
    if not return_outputs:
        return loss
    from ._utils import EMPTY_LOGITS

    outputs.loss = loss
    outputs.logits = EMPTY_LOGITS
    return loss, outputs
