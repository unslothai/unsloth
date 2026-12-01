# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Score ServerDistillationTrainer's support ids from hidden states, never forming a tokens x vocab tensor."""

import functools
import inspect
import os

import torch

__all__ = ["wrap_server_distillation", "SCORING_ROUTES"]

SCORING_ROUTES = {"hidden_states": 0, "logits": 0}

_SOURCE_MARKERS = (
    'inputs["prompt_ids"], inputs["prompt_mask"]',
    'inputs["completion_ids"], inputs["completion_mask"]',
    "self._compute_prompt_length(inputs)",
    "self._get_teacher_token_logprobs_from_server(inputs, prompt_length)",
    "student_outputs.logits[:, prompt_length - 1 : -1, :]",
    "F.log_softmax(student_logits / self.temperature, dim=-1)",
    "self._compute_server_sparse_top_1_divergence_loss(",
    "self._compute_server_forward_kl_loss(",
    "loss / self.current_gradient_accumulation_steps",
)


_TRL_CLASS_NAMES = ("ServerDistillationTrainer", "_UnslothServerDistillationTrainer")
_TRL_MODULE = "trl.experimental.server_distillation.server_distillation_trainer"


def _compute_loss_source(function):
    try:
        return inspect.getsource(inspect.unwrap(function))
    except (OSError, TypeError):
        pass
    try:
        import ast
        import sys

        path = sys.modules[_TRL_MODULE].__file__
        with open(path, encoding = "utf-8") as file:
            text = file.read()
        for node in ast.parse(text).body:
            if isinstance(node, ast.ClassDef) and node.name == "ServerDistillationTrainer":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "compute_loss":
                        return "\n".join(text.split("\n")[item.lineno - 1 : item.end_lineno])
    except Exception:
        pass
    return None


def _fallback(trainer, reason):
    try:
        notes = trainer.__dict__.setdefault("_unsloth_server_distillation_fallbacks", {})
        notes[reason] = notes.get(reason, 0) + 1
    except Exception:
        pass


def _route(trainer, model):
    if os.environ.get("UNSLOTH_SERVER_DISTILLATION_FUSED", "1") == "0":
        return None, "UNSLOTH_SERVER_DISTILLATION_FUSED=0"
    if trainer.__dict__.get("_unsloth_server_distillation_fused_off"):
        return None, "forward returned logits, not hidden states"
    if getattr(trainer, "is_fsdp_enabled", False) or getattr(
        trainer, "is_deepspeed_enabled", False
    ):
        return None, "FSDP / DeepSpeed"
    if getattr(trainer, "reverse_kl_top_1_mode", "sampled") != "sampled":
        return None, "reverse_kl_top_1_mode needs the student argmax"
    from ._fused_rl_logprobs import _unwrap, fused_head

    try:
        unwrapped = trainer.accelerator.unwrap_model(model)
    except Exception:
        unwrapped = _unwrap(model)
    head, transforms, reason = fused_head(unwrapped)
    if head is None:
        return None, reason
    if getattr(model, "find_unused_parameters", False) and any(
        p is not None and p.requires_grad for p in (head.weight, head.bias)
    ):
        return None, "DDP find_unused_parameters with a trainable head"
    return (unwrapped, head, transforms), None


def _gather_chunk(n_rows, K, H):
    return max(1, min(n_rows, (1 << 24) // max(K * H, 1)))


class _GatheredLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, ids):
        N, K = ids.shape
        H = hidden.shape[-1]
        dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        out = torch.empty((N, K), device = hidden.device, dtype = dtype)
        step = _gather_chunk(N, K, H)
        for s in range(0, N, step):
            e = min(s + step, N)
            rows = weight.index_select(0, ids[s:e].reshape(-1)).view(e - s, K, H).to(dtype)
            out[s:e] = torch.bmm(rows, hidden[s:e].to(dtype).unsqueeze(-1)).squeeze(-1)
        if bias is not None:
            out = out + bias.to(dtype)[ids]
        ctx.save_for_backward(hidden, weight, ids)
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out

    @staticmethod
    def backward(ctx, grad):
        hidden, weight, ids = ctx.saved_tensors
        N, K = ids.shape
        H = hidden.shape[-1]
        grad = grad.contiguous()
        dtype = grad.dtype
        grad_h = grad_w = grad_b = None
        step = _gather_chunk(N, K, H)
        if ctx.needs_input_grad[0]:
            grad_h = torch.empty((N, H), device = hidden.device, dtype = hidden.dtype)
            for s in range(0, N, step):
                e = min(s + step, N)
                rows = weight.index_select(0, ids[s:e].reshape(-1)).view(e - s, K, H).to(dtype)
                grad_h[s:e] = torch.bmm(grad[s:e].unsqueeze(1), rows).squeeze(1).to(hidden.dtype)
        if ctx.needs_input_grad[1]:
            acc = torch.zeros(weight.shape, device = weight.device, dtype = dtype)
            for s in range(0, N, step):
                e = min(s + step, N)
                source = grad[s:e].unsqueeze(-1) * hidden[s:e].to(dtype).unsqueeze(1)
                acc.index_add_(0, ids[s:e].reshape(-1), source.reshape(-1, H))
            grad_w = acc.to(weight.dtype)
        if ctx.bias_dtype is not None and ctx.needs_input_grad[2]:
            acc = torch.zeros(weight.shape[0], device = weight.device, dtype = dtype)
            grad_b = acc.index_add_(0, ids.reshape(-1), grad.reshape(-1)).to(ctx.bias_dtype)
        return grad_h, grad_w, grad_b, None


def _transformed_logits(hidden, head, ids, temperature, multiply, divide, softcap):
    bias = head.bias.reshape(-1) if head.bias is not None else None
    # Autocast would round the fp32 gather to 16 bits.
    with torch.autocast(device_type = hidden.device.type, enabled = False):
        x = _GatheredLogits.apply(hidden, head.weight, bias, ids)
        scale = 1.0
        if multiply:
            scale *= float(multiply)
        if divide:
            scale /= float(divide)
        if scale != 1.0:
            x = x * scale
        if softcap:
            x = float(softcap) * torch.tanh(x / float(softcap))
        return x * (1.0 / float(temperature))


def _student_support_logps(trainer, route, hidden, ids):
    from ._fused_rl_logprobs import _kernel

    _, head, (multiply, divide, softcap) = route
    B, T, K = ids.shape
    H = hidden.shape[-1]
    device = head.weight.device
    kwargs = dict(
        bias = head.bias,
        temperature = float(trainer.temperature),
        logit_scale_multiply = multiply,
        logit_scale_divide = divide,
        logit_softcapping = softcap,
    )
    # A trainable 16-bit head stays per-id: its reference-row grad would cancel in 16 bits.
    half_head_grad = torch.is_grad_enabled() and any(
        p is not None and p.requires_grad and p.dtype in (torch.float16, torch.bfloat16)
        for p in (head.weight, head.bias)
    )
    one_pass = (
        K > 1
        and not half_head_grad
        and os.environ.get("UNSLOTH_SERVER_DISTILLATION_ONE_PASS", "1") != "0"
    )
    if not one_pass:
        rows = hidden.unsqueeze(2).expand(B, T, K, H).reshape(B * T * K, H)
        logps = _kernel()(rows.to(device), head.weight, ids.reshape(-1).to(device), **kwargs)
    else:
        # log p_k = log p_r + z_k - z_r, r = in-support argmax so z_k - z_r <= 0.
        rows = hidden.reshape(B * T, H).to(device)
        # Upcast so the kernel and shift grads into rows sum in fp32, rounded once.
        if rows.dtype in (torch.float16, torch.bfloat16):
            rows = rows.float()
        flat = ids.reshape(B * T, K).to(device)
        vocab = head.weight.shape[0]
        valid = (flat >= 0) & (flat < vocab)
        safe = torch.where(valid, flat, torch.zeros_like(flat))
        z = _transformed_logits(rows, head, safe, kwargs["temperature"], multiply, divide, softcap)
        pick = torch.where(valid, z.detach(), torch.full_like(z, float("-inf"))).argmax(
            -1, keepdim = True
        )
        ref = safe.gather(-1, pick).squeeze(-1)
        logp_ref = _kernel()(rows, head.weight, ref, **kwargs)
        shift = z - z.gather(-1, pick)
        logps = logp_ref.to(z.dtype).unsqueeze(-1) + shift
        logps = torch.where(valid, logps, torch.zeros_like(logps))
    if not torch.compiler.is_compiling():
        trainer.__dict__["_unsloth_server_distillation_kernel_rows"] = trainer.__dict__.get(
            "_unsloth_server_distillation_kernel_rows", 0
        ) + int(rows.shape[0])
    logps = logps.to(hidden.device).reshape(B, T, K)
    return logps.float() if logps.dtype in (torch.float16, torch.bfloat16) else logps


_TEACHER_KEYS = ("input_ids", "attention_mask", "labels", "prompt_attention_mask")


def _teacher_overlap_enabled():
    return os.environ.get("UNSLOTH_SERVER_DISTILLATION_OVERLAP", "1") != "0"


def _teacher_call(trainer, inputs, prompt_length):
    # Grad mode is per thread, so the worker sets no_grad itself.
    with torch.no_grad():
        return trainer._get_teacher_token_logprobs_from_server(inputs, prompt_length)


def _start_teacher(trainer, inputs, prompt_length):
    """Copy inputs to CPU here: a GPU sync in the worker would wait on the student's queued work."""
    if not _teacher_overlap_enabled():
        return None
    import concurrent.futures

    pool = trainer.__dict__.get("_unsloth_server_distillation_teacher_pool")
    if pool is None:
        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers = 1, thread_name_prefix = "unsloth-teacher"
        )
        trainer.__dict__["_unsloth_server_distillation_teacher_pool"] = pool
    cpu_inputs = dict(inputs)
    for key in _TEACHER_KEYS:
        value = cpu_inputs.get(key)
        if torch.is_tensor(value):
            cpu_inputs[key] = value.to("cpu")
    return pool.submit(_teacher_call, trainer, cpu_inputs, prompt_length)


def _finish_teacher(future):
    # Wait so the request never outlives a failed step. Its error is dropped: the caller re-raises.
    if future is not None:
        try:
            future.result()
        except BaseException:
            pass


def _join_teacher(trainer, future, inputs, prompt_length, device):
    if future is None:
        return trainer._get_teacher_token_logprobs_from_server(inputs, prompt_length)
    result = future.result()
    trainer.__dict__["_unsloth_server_distillation_teacher_overlapped"] = (
        trainer.__dict__.get("_unsloth_server_distillation_teacher_overlapped", 0) + 1
    )
    return {
        key: value.to(device) if torch.is_tensor(value) else value for key, value in result.items()
    }


def _fused_compute_loss(self, model, inputs, route):
    from ._fused_rl_logprobs import hidden_states_forward
    from .rl_replacements import _unsloth_pref_returns_hidden_states

    prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
    completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
    input_ids = torch.cat([prompt_ids, completion_ids], dim = 1)
    attention_mask = torch.cat([prompt_mask, completion_mask], dim = 1)
    completion_labels = torch.where(
        completion_mask.bool(), completion_ids, torch.full_like(completion_ids, -100)
    )
    labels = torch.cat([torch.full_like(prompt_ids, -100), completion_labels], dim = 1)
    inputs = {
        **inputs,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_attention_mask": prompt_mask,
    }

    prompt_length = self._compute_prompt_length(inputs)
    pending = _start_teacher(self, inputs, prompt_length)
    try:
        with hidden_states_forward():
            student_outputs = model(input_ids = input_ids, attention_mask = attention_mask)
        hidden = student_outputs.logits
        unwrapped, head, _ = route
        dense = not _unsloth_pref_returns_hidden_states(unwrapped, hidden, head.weight)
        if dense:
            self.__dict__["_unsloth_server_distillation_fused_off"] = True
            _fallback(self, "forward returned logits, not hidden states")

        labels = inputs["labels"][:, prompt_length:]
        completion_tokens = inputs["input_ids"][:, prompt_length:]
        teacher_result = _join_teacher(self, pending, inputs, prompt_length, input_ids.device)
    except BaseException:
        _finish_teacher(pending)
        raise

    comp_len = teacher_result["actual_logprobs"].shape[1]
    completion_tokens = completion_tokens[:, :comp_len]
    trimmed_labels = labels[:, :comp_len]
    student = hidden[:, prompt_length - 1 : -1, :][:, :comp_len, :]

    topk_ids = teacher_result["topk_token_ids"].to(completion_tokens.device)
    if self.beta > 0:
        # Sampled token is 0 where it equals top-1, else 1: TRL's column-1 != column-0 test is unchanged.
        top1 = topk_ids[..., 0]
        support = torch.stack([top1, completion_tokens], dim = -1)
        local_topk = torch.zeros_like(topk_ids[..., :1])
        local_tokens = (completion_tokens != top1).to(completion_tokens.dtype)
    else:
        support = topk_ids
        local_topk = torch.arange(
            topk_ids.shape[-1], device = topk_ids.device, dtype = topk_ids.dtype
        ).expand_as(topk_ids)
        local_tokens = completion_tokens

    if dense:
        student_log_probs = torch.nn.functional.log_softmax(student / self.temperature, dim = -1)
        local_result, local_tokens = teacher_result, completion_tokens
        SCORING_ROUTES["logits"] += 1
    else:
        student_log_probs = _student_support_logps(self, route, student, support)
        local_result = {**teacher_result, "topk_token_ids": local_topk}
        SCORING_ROUTES["hidden_states"] += 1
        if not torch.compiler.is_compiling():
            self.__dict__["_unsloth_server_distillation_fused_calls"] = (
                self.__dict__.get("_unsloth_server_distillation_fused_calls", 0) + 1
            )

    if self.beta > 0:
        loss = self._compute_server_sparse_top_1_divergence_loss(
            teacher_result = local_result,
            student_log_probs = student_log_probs,
            completion_tokens = local_tokens,
            labels = trimmed_labels,
        )
    else:
        loss = self._compute_server_forward_kl_loss(
            teacher_result = local_result,
            student_log_probs = student_log_probs,
            labels = trimmed_labels,
        )
    if self.model.training:
        loss = loss / self.current_gradient_accumulation_steps
    return loss


def wrap_server_distillation(trainer_cls):
    original = getattr(trainer_cls, "compute_loss", None)
    if original is None or getattr(original, "_unsloth_server_distillation", False):
        return False
    # Only TRL's compute_loss (or Unsloth's generated copy) counts, not a user subclass's override.
    owner = next((k for k in trainer_cls.__mro__ if "compute_loss" in k.__dict__), None)
    if owner is None or owner.__name__ not in _TRL_CLASS_NAMES:
        return False
    source = _compute_loss_source(owner.__dict__["compute_loss"])
    if source is None or not all(marker in source for marker in _SOURCE_MARKERS):
        return False
    for name in (
        "_compute_prompt_length",
        "_get_teacher_token_logprobs_from_server",
        "_compute_server_sparse_top_1_divergence_loss",
        "_compute_server_forward_kl_loss",
    ):
        if not callable(getattr(trainer_cls, name, None)):
            return False

    @functools.wraps(original)
    def compute_loss(
        self,
        model,
        inputs,
        return_outputs = False,
        num_items_in_batch = None,
    ):
        if return_outputs:
            reason = "return_outputs needs the student logits"
            route = None
        else:
            route, reason = _route(self, model)
        if route is None:
            _fallback(self, reason)
            SCORING_ROUTES["logits"] += 1
            return original(
                self,
                model,
                inputs,
                return_outputs = return_outputs,
                num_items_in_batch = num_items_in_batch,
            )
        return _fused_compute_loss(self, model, inputs, route)

    compute_loss._unsloth_server_distillation = True
    trainer_cls.compute_loss = compute_loss
    return True
