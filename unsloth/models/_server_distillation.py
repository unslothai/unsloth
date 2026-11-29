# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""ServerDistillationTrainer (TRL >= 1.17) scored from hidden states.

TRL's ``compute_loss`` takes a full-vocabulary ``log_softmax`` of the student logits, although its server losses only
ever gather the student log-probs of a few ids per token: the teacher's top-k ids (``beta = 0``), or the teacher's
top-1 id and the sampled token (``beta > 0``, top-1 support). Here the student forward returns its final hidden
states, unsloth_zoo's fused head kernel scores only those ids, chunk by chunk, and TRL's own loss methods run on the
resulting ``[B, T, K]`` tensor with the ids renumbered into it. No ``tokens x vocab`` tensor is formed in the forward
or the backward. ``UNSLOTH_SERVER_DISTILLATION_FUSED=0`` keeps TRL's dense path."""

import functools
import inspect
import os

import torch

__all__ = ["wrap_server_distillation", "SCORING_ROUTES"]

# compute_loss calls per route (an engagement count): "hidden_states" = fused head, "logits" = TRL's dense path.
SCORING_ROUTES = {"hidden_states": 0, "logits": 0}

# Every name the re-implemented compute_loss relies on, checked against TRL's source once.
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
    """The source of ``function`` (through profiling_decorator's wraps), else TRL's own text of it."""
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
    """``(head, transforms)`` when the student can be scored from hidden states, else ``(None, reason)``."""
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


def _student_support_logps(trainer, route, hidden, ids):
    """``log_softmax(head(hidden) / T)`` at ``ids`` ``[B, T, K]`` from hidden states ``[B, T, H]``, float32."""
    from ._fused_rl_logprobs import _kernel

    _, head, (multiply, divide, softcap) = route
    B, T, K = ids.shape
    # Each token's hidden state once per support id; the kernel reads [rows, H] and one target per row.
    rows = (
        hidden.unsqueeze(2).expand(B, T, K, hidden.shape[-1]).reshape(B * T * K, hidden.shape[-1])
    )
    logps = _kernel()(
        rows.to(head.weight.device),
        head.weight,
        ids.reshape(-1).to(head.weight.device),
        bias = head.bias,
        temperature = float(trainer.temperature),
        logit_scale_multiply = multiply,
        logit_scale_divide = divide,
        logit_softcapping = softcap,
    )
    logps = logps.to(hidden.device).reshape(B, T, K)
    # The kernel returns float32; the dense path's log_softmax is float32 under autocast too.
    return logps.float() if logps.dtype in (torch.float16, torch.bfloat16) else logps


def _fused_compute_loss(self, model, inputs, route):
    """TRL's ServerDistillationTrainer.compute_loss with the student scored at its support ids only."""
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

    with hidden_states_forward():
        student_outputs = model(input_ids = input_ids, attention_mask = attention_mask)
    hidden = student_outputs.logits
    unwrapped, head, _ = route
    dense = not _unsloth_pref_returns_hidden_states(unwrapped, hidden, head.weight)
    if dense:
        # The forward ignored the flag: these are logits. Score them as TRL does and stop asking.
        self.__dict__["_unsloth_server_distillation_fused_off"] = True
        _fallback(self, "forward returned logits, not hidden states")

    prompt_length = self._compute_prompt_length(inputs)
    labels = inputs["labels"][:, prompt_length:]
    completion_tokens = inputs["input_ids"][:, prompt_length:]
    teacher_result = self._get_teacher_token_logprobs_from_server(inputs, prompt_length)

    comp_len = teacher_result["actual_logprobs"].shape[1]
    completion_tokens = completion_tokens[:, :comp_len]
    trimmed_labels = labels[:, :comp_len]
    student = hidden[:, prompt_length - 1 : -1, :][:, :comp_len, :]

    topk_ids = teacher_result["topk_token_ids"].to(completion_tokens.device)
    if self.beta > 0:
        # Top-1 support: the teacher's top-1 id and the sampled token. Column 1 is renumbered to 0 where the two ids
        # coincide, so TRL's ``support[..., 1] != support[..., 0]`` test sees the same equalities as on real ids.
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
    """Route ``trainer_cls.compute_loss`` through the hidden-state scorer; False when TRL's source differs."""
    original = getattr(trainer_cls, "compute_loss", None)
    if original is None or getattr(original, "_unsloth_server_distillation", False):
        return False
    # The compute_loss that runs must be TRL's (or Unsloth's generated copy of it, _UnslothServerDistillationTrainer),
    # not a user subclass's override.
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
