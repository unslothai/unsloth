# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""PPO / RLOO log-probs scored from hidden states by unsloth_zoo's fused linear kernel.

The model forward is the stock one, run with ``UNSLOTH_RETURN_HIDDEN_STATES=1`` so ``.logits`` carries the final
hidden states; the kernel then computes ``log_softmax(transform(h @ W.T + b) / T)[target]`` (and the entropy)
without a tokens x vocab tensor. Anything the kernel cannot reproduce keeps TRL's own path."""

import contextlib
import os
import sys

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

__all__ = [
    "fused_head",
    "hidden_states_forward",
    "score_hidden_states",
    "ppo_route",
    "ppo_batch_generation",
    "PPOSampledLogprobs",
    "ppo_forward",
    "ppo_score",
    "rloo_fused_logps",
    "rloo_stock_traits",
    "ppo_policy_logprobs",
]


def _kernel():
    try:
        from unsloth_zoo.fused_losses.fused_linear import fused_linear_logprobs
    except Exception:
        return None
    return fused_linear_logprobs


def _note(owner, key, reason):
    try:
        fallbacks = owner.__dict__.setdefault(key, {})
        fallbacks[reason] = fallbacks.get(reason, 0) + 1
    except Exception:
        pass


def _unwrap(model):
    seen = 0
    while seen < 4 and isinstance(
        model, (torch.nn.parallel.DistributedDataParallel, torch.nn.DataParallel)
    ):
        model = model.module
        seen += 1
    return model


def _vocab_parallel_fused_head(model):
    # A tensor parallel vocab-parallel head: the wrapped fused_linear_logprobs scores its weight per vocab slice.
    tp = sys.modules.get("unsloth.models.tp_native")
    get_head = getattr(model, "get_output_embeddings", None)
    if tp is None or not callable(get_head):
        return None
    try:
        head = get_head()
    except Exception:
        return None
    if not isinstance(head, torch.nn.Module) or not tp.vocab_parallel_active(head):
        return None
    if not tp._vocab_logprobs_enabled():
        return None
    # FSDP2 reshards the head after the forward; it is scored inside the forward instead.
    is_fsdp2 = getattr(sys.modules.get("unsloth.models.fsdp2_native"), "is_native_fsdp2", None)
    if callable(is_fsdp2) and is_fsdp2(model):
        return None
    from .dpo import _global_module_hooks

    if (
        _global_module_hooks()
        or head._forward_hooks
        or head._forward_pre_hooks
        or head._backward_hooks
        or getattr(head, "_backward_pre_hooks", None)
    ):
        return None
    return head


def fused_head(model, vocab_parallel = False):
    """``(head, (multiply, divide, softcap), reason)``; ``head`` is None (with a reason) when the kernel cannot read
    the output head directly, or the model changes the hidden states before it. ``vocab_parallel``: also admit a
    tensor parallel vocab-parallel head, for callers scoring only through the zoo kernel."""
    from .rl_replacements import (
        _unsloth_get_model_config,
        _unsloth_gkd_dense_head,
        _unsloth_pref_logit_transforms,
        _unsloth_text_configs,
    )

    if os.environ.get("UNSLOTH_FUSED_LINEAR", "1") == "0":
        return None, None, "UNSLOTH_FUSED_LINEAR=0"
    if _kernel() is None:
        return None, None, "unsloth_zoo has no fused_linear_logprobs"
    model = _unwrap(model)
    vocab_head = _vocab_parallel_fused_head(model) if vocab_parallel else None
    if vocab_head is not None:
        return vocab_head, _unsloth_pref_logit_transforms(model), None
    head = _unsloth_gkd_dense_head(model)
    if head is None:
        return None, None, "output head is not a dense nn.Linear"
    # Weight and bias are read directly, so a hooked head (own or global hooks) is skipped.
    from .dpo import _global_module_hooks

    if (
        _global_module_hooks()
        or hasattr(head, "_hf_hook")
        or "forward" in vars(head)
        or head._forward_hooks
        or head._forward_pre_hooks
        or head._backward_hooks
        or getattr(head, "_backward_pre_hooks", None)
    ):
        return None, None, "output head has hooks or a patched forward"
    if hasattr(head.weight, "ds_id"):
        return None, None, "DeepSpeed ZeRO-3 head"
    for config in _unsloth_text_configs(_unsloth_get_model_config(model)):
        if getattr(config, "model_type", None) == "minicpm3":
            return None, None, "minicpm3 scales hidden states before the head"
    return head, _unsloth_pref_logit_transforms(model), None


@contextlib.contextmanager
def hidden_states_forward(enabled = True):
    """Unsloth's CausalLM forwards return the final hidden states as ``.logits`` while this is active."""
    if not enabled:
        yield
        return
    prior = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES")
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
    try:
        yield
    finally:
        if prior is None:
            os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
        else:
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = prior


def score_hidden_states(
    model,
    tensor,
    targets,
    temperature,
    mask = None,
    entropy = False,
    head_info = None,
    *,
    entropy_requires_grad = False,
):
    """Returns (logps, entropy or None) from the final hidden states, else None; rows outside mask are 0.
    The entropy is detached by default since PPO / RLOO log it under no_grad; ``entropy_requires_grad=None``
    keeps it differentiable (the kernel recomputes its gradient only if one arrives)."""
    from .rl_replacements import _unsloth_pref_returns_hidden_states

    head, transforms, _ = head_info if head_info is not None else fused_head(model)
    if head is None:
        return None
    if not _unsloth_pref_returns_hidden_states(_unwrap(model), tensor, head.weight):
        return None
    multiply, divide, softcap = transforms
    out = _kernel()(
        tensor.to(head.weight.device),
        head.weight,
        targets,
        bias = head.bias,
        mask = mask,
        temperature = float(temperature),
        logit_scale_multiply = multiply,
        logit_scale_divide = divide,
        logit_softcapping = softcap,
        return_entropy = bool(entropy),
        entropy_requires_grad = entropy_requires_grad,
    )
    if entropy:
        logps, ent = out
        if entropy_requires_grad is False:
            ent = ent.detach()
        return logps.to(targets.device), ent.to(targets.device)
    return out.to(targets.device), None


class _PPORoute:
    __slots__ = ("trainer",)

    def __init__(self, trainer):
        self.trainer = trainer


def ppo_route(trainer):
    """A route object when PPOTrainer.train can score from hidden states, else None (TRL's logits path runs).
    The policy head is checked here; the reference model is checked per call."""
    reason = None
    if getattr(trainer, "is_fsdp_enabled", False) or getattr(
        trainer, "is_deepspeed_enabled", False
    ):
        reason = "FSDP / DeepSpeed"
    if reason is None:
        try:
            wrapper = trainer.accelerator.unwrap_model(trainer.model)
            policy = wrapper.policy
        except Exception:
            policy = None
            reason = "no PolicyAndValueWrapper.policy"
    if reason is None:
        head, _, reason = fused_head(policy)
    if reason is None and getattr(trainer.model, "find_unused_parameters", False):
        if any(p is not None and p.requires_grad for p in (head.weight, head.bias)):
            reason = "DDP find_unused_parameters with a trainable head"
    if reason is not None:
        _note(trainer, "_unsloth_ppo_fused_fallbacks", reason)
        return None
    return _PPORoute(trainer)


def _right_pad_cat(tensors, value):
    width = max(t.shape[1] for t in tensors)
    return torch.cat(
        [torch.nn.functional.pad(t, (0, width - t.shape[1]), value = value) for t in tensors], dim = 0
    )


def _ppo_scores_are_tempered_logits(model, queries, generation_config):
    """Whether generation scores can be recomputed as logits / temperature."""
    from transformers import LogitsProcessorList, TemperatureLogitsWarper
    from unsloth.models.rl import _caller_sampling_only

    kwargs = {"generation_config": generation_config}
    if getattr(getattr(model, "generate", None), "_unsloth_caller_sampling_only", False):
        kwargs = _caller_sampling_only(model, kwargs)
    config, model_kwargs = model._prepare_generation_config(
        kwargs.pop("generation_config"), **kwargs
    )
    model._prepare_special_tokens(config, True, device = queries.device)
    processors = model._get_logits_processor(
        generation_config = config,
        input_ids_seq_length = queries.shape[1],
        encoder_input_ids = queries,
        prefix_allowed_tokens_fn = None,
        logits_processor = LogitsProcessorList(),
        device = queries.device,
        model_kwargs = model_kwargs,
    )
    temperature = getattr(generation_config, "temperature", None)
    if len(processors) == 0:
        return temperature == 1.0
    return (
        len(processors) == 1
        and type(processors[0]) is TemperatureLogitsWarper
        and processors[0].temperature == temperature
    )


class PPOSampledLogprobs:
    __slots__ = ("logprobs",)

    def __init__(self, logprobs):
        self.logprobs = logprobs


def _select_logprob(scores, tokens):
    # Bit-matches TRL's selective_log_softmax, which also branches on dtype.
    if scores.dtype in (torch.float32, torch.float64):
        return scores.gather(-1, tokens[:, None]).squeeze(-1) - torch.logsumexp(scores, dim = -1)
    return torch.log_softmax(scores, dim = -1).gather(-1, tokens[:, None]).squeeze(-1)


class _SampledScores(StoppingCriteria):
    """Keeps each step's sampled log-prob, frees its scores; a one-step tuple starts a new decode (eager OOM redo)."""

    _unsloth_restartable = True

    def __init__(self):
        self.steps = []
        self.vocab = None

    def __call__(self, input_ids, scores, **kwargs):
        if scores:
            if len(scores) == 1:
                self.steps = []
            step = scores[-1]
            if step.numel() != 0:
                self.vocab = (step.shape[-1], step.dtype)
                self.steps.append(_select_logprob(step, input_ids[:, -1]))
                step.set_()
        return torch.zeros(input_ids.shape[0], dtype = torch.bool, device = input_ids.device)


def _ppo_single_sequence_sampling(model, queries, generation_config):
    """Only _sample modes (sampling or greedy, one sequence per row) give one (rows, vocab) score tensor per step."""
    from transformers.generation.configuration_utils import GenerationMode

    kwargs = {"generation_config": generation_config}
    if getattr(getattr(model, "generate", None), "_unsloth_caller_sampling_only", False):
        from unsloth.models.rl import _caller_sampling_only
        kwargs = _caller_sampling_only(model, kwargs)
    config, _ = model._prepare_generation_config(kwargs.pop("generation_config"), **kwargs)
    if getattr(config, "num_return_sequences", 1) not in (None, 1):
        return False
    return config.get_generation_mode() in (GenerationMode.SAMPLE, GenerationMode.GREEDY_SEARCH)


@torch.no_grad()
def _ppo_sampled_generation(
    model, queries, local_rollout_forward_batch_size, pad_token_id, generation_config
):
    if os.environ.get("UNSLOTH_PPO_SAMPLED_LOGPROBS", "1") == "0" or generation_config is None:
        return None
    try:
        if not _ppo_single_sequence_sampling(model, queries, generation_config):
            return None
    except Exception:
        return None
    query_responses, logprobs, vocab = [], [], None
    for i in range(0, queries.shape[0], local_rollout_forward_batch_size):
        query = queries[i : i + local_rollout_forward_batch_size]
        context_length = query.shape[1]
        attention_mask = query != pad_token_id
        input_ids = torch.masked_fill(query, ~attention_mask, 0)
        recorder = _SampledScores()
        output = model.generate(
            input_ids = input_ids,
            attention_mask = attention_mask,
            generation_config = generation_config,
            return_dict_in_generate = True,
            output_scores = True,
            stopping_criteria = StoppingCriteriaList([recorder]),
        )
        response = output.sequences[:, context_length:]
        del output
        width = response.shape[1]
        if len(recorder.steps) < width:
            raise RuntimeError(
                "Unsloth: PPO generation recorded fewer decoding steps than it returned tokens; "
                "set UNSLOTH_PPO_SAMPLED_LOGPROBS=0 to keep TRL's generation scores."
            )
        # transformers 5.x may record extra steps past the stop; the slice drops them.
        logprobs.append(torch.stack(recorder.steps[:width], dim = 1))
        vocab = recorder.vocab or vocab
        query_responses.append(torch.cat((query, response), dim = 1))
    query_responses = _right_pad_cat(query_responses, pad_token_id)
    # TRL pads scores with zeros, so padded positions hold log_softmax(0)[pad].
    width = max(t.shape[1] for t in logprobs)
    if any(t.shape[1] < width for t in logprobs):
        zeros = torch.zeros((1, vocab[0]), dtype = vocab[1], device = queries.device)
        fill = _select_logprob(zeros, torch.full((1,), pad_token_id, device = queries.device))
        logprobs = [
            torch.cat((t, fill.to(t.dtype).expand(t.shape[0], width - t.shape[1])), dim = 1)
            for t in logprobs
        ]
    return query_responses, PPOSampledLogprobs(torch.cat(logprobs, dim = 0))


@torch.no_grad()
def ppo_batch_generation(
    route,
    batch_generation,
    model,
    queries,
    local_rollout_forward_batch_size,
    pad_token_id,
    generation_config,
):
    """Omit generation scores only when the fused scorer can reproduce them."""
    if route is not None:
        try:
            tempered = _ppo_scores_are_tempered_logits(model, queries, generation_config)
        except Exception:
            tempered = False
        if not tempered:
            _note(
                route.trainer,
                "_unsloth_ppo_fused_fallbacks",
                "generation logits processors besides temperature",
            )
    if route is None or not tempered:
        out = _ppo_sampled_generation(
            model, queries, local_rollout_forward_batch_size, pad_token_id, generation_config
        )
        if out is not None:
            return out
        return batch_generation(
            model, queries, local_rollout_forward_batch_size, pad_token_id, generation_config
        )
    query_responses = []
    for i in range(0, queries.shape[0], local_rollout_forward_batch_size):
        query = queries[i : i + local_rollout_forward_batch_size]
        context_length = query.shape[1]
        attention_mask = query != pad_token_id
        input_ids = torch.masked_fill(query, ~attention_mask, 0)
        output = model.generate(
            input_ids = input_ids,
            attention_mask = attention_mask,
            generation_config = generation_config,
            return_dict_in_generate = True,
        )
        query_responses.append(torch.cat((query, output.sequences[:, context_length:]), dim = 1))
    return _right_pad_cat(query_responses, pad_token_id), None


def ppo_forward(route, forward, model, query_responses, pad_token_id):
    """TRL's ``forward(model, query_responses, pad_token_id)``, with Unsloth's forwards returning hidden states
    only when ``ppo_score`` will score this model's head (a reference model is not checked by ``ppo_route``)."""
    enabled = route is not None and fused_head(_ppo_policy(route, model))[0] is not None
    with hidden_states_forward(enabled):
        return forward(model, query_responses, pad_token_id)


def _ppo_policy(route, model):
    try:
        model = route.trainer.accelerator.unwrap_model(model)
    except Exception:
        model = _unwrap(model)
    return getattr(model, "policy", model)


def ppo_score(
    route,
    model,
    tensor,
    responses,
    temperature,
    entropy = False,
):
    """PPO logps and entropy from the hidden states; None when the route is off or real logits came back."""
    if route is None:
        return None
    model = _ppo_policy(route, model)
    head_info = fused_head(model)
    if head_info[0] is None:
        _note(route.trainer, "_unsloth_ppo_fused_fallbacks", head_info[2])
        return None
    out = score_hidden_states(
        model, tensor, responses, temperature, entropy = entropy, head_info = head_info
    )
    if out is None:
        _note(
            route.trainer,
            "_unsloth_ppo_fused_fallbacks",
            "forward returned logits, not hidden states",
        )
        return None
    if not torch.compiler.is_compiling():
        route.trainer.__dict__["_unsloth_ppo_fused_calls"] = (
            route.trainer.__dict__.get("_unsloth_ppo_fused_calls", 0) + 1
        )
    return out


@torch.no_grad()
def ppo_policy_logprobs(
    route,
    forward,
    selective_log_softmax,
    model,
    query_responses,
    responses,
    context_length,
    pad_token_id,
    temperature,
):
    """Rollout log-probs of the current policy, recomputed by the same forward and scorer as the training pass
    (the stock path reads them off the generation scores, which ``ppo_batch_generation`` no longer keeps). A forward
    that returned real logits is scored with TRL's formula on them."""
    policy = _ppo_policy(route, model)
    output = ppo_forward(route, forward, policy, query_responses, pad_token_id)
    tensor = output.logits[:, context_length - 1 : -1]
    out = ppo_score(route, policy, tensor, responses, temperature)
    if out is not None:
        return out[0]
    return selective_log_softmax(tensor / temperature, responses)


_RLOO_VISION_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "num_images",
    "pixel_attention_mask",
    "spatial_shapes",
    "num_tiles",
    "image_sizes",
    "token_type_ids",
    "mm_token_type_ids",
    "image_position_ids",
    "pixel_position_ids",
)
# Slicing aids TRL reads per chunk; never model inputs.
_RLOO_CHUNK_ONLY_KEYS = ("num_images", "num_tiles")


def rloo_stock_traits(source):
    """What the generated dispatcher bakes in from TRL's body: whether it returns the MoE aux loss (a third value)
    and whether it zeroes the log-probs / entropies of padded completion tokens (TRL 1.14's ``row_mask``)."""
    return {
        "aux": "compute_aux_loss" in source.split(")", 1)[0],
        "row_mask": "row_mask=" in source.replace(" ", ""),
    }


_OFF = ("0", "false", "no", "off")


def _rloo_packing_on():
    value = os.environ.get("UNSLOTH_RLOO_SEQ_PACKING")
    if value is None:
        value = os.environ.get("UNSLOTH_GRPO_SEQ_PACKING", "1")
    return value.strip().lower() not in _OFF


def _rloo_packing_allowed(self, model, unwrapped):
    """Collective (TP/EP/CP) forwards are refused: their rank-local verify would hang."""
    from .rl_replacements import _unsloth_grpo_refuse_boundary_blind_packing

    try:
        from unsloth_zoo.rl_replacements import grpo_forwards_are_collective
        if grpo_forwards_are_collective(unwrapped):
            return False
    except Exception:
        pass
    _unsloth_grpo_refuse_boundary_blind_packing(self, model)
    if getattr(unwrapped, "_unsloth_seq_packing_nograd_ok", None) is False:
        return False
    if getattr(unwrapped, "_unsloth_seq_packing_grad_ok", None) is False:
        return False
    return getattr(unwrapped, "_unsloth_seq_packing_rloo_ok", None) is not False


def _rloo_packed_layout(input_ids, attention_mask, logits_to_keep, unwrapped):
    """Varlen [1, T] plan, or None: each row must be one prompt-started run, so positions stay a constant shift."""
    rows, width = input_ids.shape
    start = width - logits_to_keep
    keep = attention_mask.to(torch.bool)
    live = keep[:, start:].any(dim = 1)
    runs = keep[:, :1].sum(dim = 1) + (keep[:, 1:] & ~keep[:, :-1]).sum(dim = 1)
    first = torch.where(keep.any(dim = 1), keep.int().argmax(dim = 1), width)
    stats = torch.stack((keep.sum(dim = 1), live.long(), runs, first)).tolist()
    lengths, active, n_runs, firsts = stats
    used = [i for i in range(rows) if active[i]]
    if len(used) == 0:
        return None
    for i in used:
        if n_runs[i] != 1 or firsts[i] >= start:
            return None
    seq_lengths = [lengths[i] for i in used]
    total, longest = sum(seq_lengths), max(seq_lengths)
    config = getattr(unwrapped, "config", None)
    window = getattr(config, "sliding_window", None)
    keeps_window = getattr(unwrapped, "_unsloth_packed_rows_keep_window", False) == getattr(
        config, "_attn_implementation", None
    )
    if isinstance(window, int) and window > 0 and longest > window and not keeps_window:
        return None
    unsafe = getattr(unwrapped, "_unsloth_seq_packing_rloo_unsafe_T", None)
    if total < 2 or (unsafe is not None and total >= unsafe):
        return None
    if len(used) < rows:
        keep = keep & live.unsqueeze(1)
    return keep, seq_lengths, total, longest, len(used)


def _rloo_packed_scores(
    self, forward_model, unwrapped, head_info, input_ids, layout, logits_to_keep, compute_entropy
):
    keep, seq_lengths = layout[0], layout[1]
    rows, width = input_ids.shape
    start = width - logits_to_keep
    flat = input_ids[keep].unsqueeze(0)
    position_ids = (keep.cumsum(dim = 1) - 1)[keep].unsqueeze(0)
    where = keep.nonzero(as_tuple = False)
    scored = (where[1:, 0] == where[:-1, 0]) & (where[1:, 1] >= start)
    with hidden_states_forward():
        hidden = forward_model(
            input_ids = flat,
            position_ids = position_ids,
            packed_seq_lengths = torch.tensor(
                seq_lengths, dtype = torch.int32, device = input_ids.device
            ),
            use_cache = False,
        ).logits
    hidden = hidden[0, :-1][scored].unsqueeze(0)
    targets = flat[0, 1:][scored].unsqueeze(0)
    out = score_hidden_states(
        unwrapped,
        hidden,
        targets,
        self.temperature,
        entropy = compute_entropy,
        head_info = head_info,
    )
    if out is None:
        return None
    index = where[1:, 0][scored] * logits_to_keep + (where[1:, 1][scored] - start)

    def scatter(values):
        return (
            values.new_zeros(rows * logits_to_keep)
            .index_put((index,), values[0])
            .view(rows, logits_to_keep)
        )

    return scatter(out[0]), (scatter(out[1]) if compute_entropy else None)


def _rloo_verify(unwrapped, layout, packed, reference, cmask):
    from .rl_replacements import (
        _unsloth_seq_packing_moe_noise,
        _unsloth_seq_packing_shape_noise,
        _unsloth_seq_packing_trusted_bound,
        _unsloth_seq_packing_verify_verdict,
        UNSLOTH_ENABLE_LOGGING,
    )

    total, longest, active = layout[2], layout[3], layout[4]
    diff = float(((packed.float() - reference.float()).abs() * cmask).max())
    if UNSLOTH_ENABLE_LOGGING:
        print(
            f"[Unsloth] RLOO seq-packing verify: T={total} maxseg={longest} packed-vs-padded max|d|={diff:.4f}",
            flush = True,
        )
    if (
        diff < 7e-1
        or _unsloth_seq_packing_moe_noise(unwrapped, packed, reference, cmask)
        or _unsloth_seq_packing_shape_noise(unwrapped, packed, reference, cmask)
    ):
        unwrapped._unsloth_seq_packing_rloo_ok = True
        unwrapped._unsloth_seq_packing_rloo_strikes = 0
        # One scored row cannot show a cross-document leak, so it does not widen the trusted shape.
        if active >= 2:
            for name, value in (("T", total), ("seg", longest)):
                attr = f"_unsloth_seq_packing_rloo_verified_{name}"
                setattr(
                    unwrapped,
                    attr,
                    max(
                        int(getattr(unwrapped, attr, 0) or 0),
                        _unsloth_seq_packing_trusted_bound(unwrapped, value),
                    ),
                )
        return True
    verdict = _unsloth_seq_packing_verify_verdict(unwrapped, "rloo", diff, packed, reference, cmask)
    if verdict == "kill":
        unwrapped._unsloth_seq_packing_rloo_ok = False
    elif verdict == "cap":
        unsafe = getattr(unwrapped, "_unsloth_seq_packing_rloo_unsafe_T", None)
        unwrapped._unsloth_seq_packing_rloo_unsafe_T = (
            total if unsafe is None else min(unsafe, total)
        )
    if UNSLOTH_ENABLE_LOGGING:
        print(f"[Unsloth] RLOO seq-packing fell back at T={total} (diff={diff:.3f})", flush = True)
    return False


def _rloo_trusted(unwrapped, layout):
    return (
        getattr(unwrapped, "_unsloth_seq_packing_rloo_ok", None) is True
        and layout[2] <= int(getattr(unwrapped, "_unsloth_seq_packing_rloo_verified_T", 0) or 0)
        and layout[3] <= int(getattr(unwrapped, "_unsloth_seq_packing_rloo_verified_seg", 0) or 0)
    )


def rloo_fused_logps(
    self,
    traits,
    model,
    input_ids,
    attention_mask,
    logits_to_keep,
    batch_size,
    compute_entropy,
    args,
    kwargs,
):
    """RLOOTrainer._get_per_token_logps_and_entropies (TRL < 1.15, which reads ``model(**inputs).logits``) from
    hidden states. None -> the caller runs TRL's body. Vision batches are scored when one chunk takes every row
    (the policy pass with gradients); TRL slices image rows per chunk with release-specific rules, so a several-chunk
    vision batch and the MoE aux loss keep TRL's path."""
    reason = None
    if self.__dict__.get("_unsloth_rloo_fused_off"):
        return None
    vision = {k: v for k, v in kwargs.items() if k in _RLOO_VISION_KEYS and v is not None}
    if vision:
        from unsloth.models.rl_replacements import _unsloth_drop_empty_images
        vision = _unsloth_drop_empty_images(
            {"input_ids": input_ids, **vision}, vision.get("num_images")
        )
        del vision["input_ids"]
    if args:
        reason = "positional extras"
    elif vision and (batch_size or input_ids.size(0)) < input_ids.size(0):
        reason = "vision inputs over several chunks"
    elif kwargs.get("compute_aux_loss", False):
        reason = "router aux loss needs the stock forward"
    elif set(kwargs) - set(_RLOO_VISION_KEYS) - {"compute_aux_loss"}:
        reason = "unknown keyword arguments"
    elif getattr(self, "is_fsdp_enabled", False) or getattr(self, "is_deepspeed_enabled", False):
        reason = "FSDP / DeepSpeed"
    head_info = None
    if reason is None:
        try:
            unwrapped = self.accelerator.unwrap_model(model)
        except Exception:
            unwrapped = _unwrap(model)
        head_info = fused_head(unwrapped, vocab_parallel = True)
        reason = head_info[2]
    if reason is None and getattr(model, "find_unused_parameters", False):
        head = head_info[0]
        if any(p is not None and p.requires_grad for p in (head.weight, head.bias)):
            reason = "DDP find_unused_parameters with a trainable head"
    if reason is not None:
        _note(self, "_unsloth_rloo_fused_fallbacks", reason)
        return None

    batch_size = batch_size or input_ids.size(0)

    def padded(input_ids_batch, attention_mask_batch):
        model_inputs = {"input_ids": input_ids_batch, "attention_mask": attention_mask_batch}
        # One chunk holds every row, so TRL's per-chunk slices of the image inputs are the inputs themselves.
        model_inputs.update({k: v for k, v in vision.items() if k not in _RLOO_CHUNK_ONLY_KEYS})
        if "logits_to_keep" in getattr(self, "model_kwarg_keys", ()):
            model_inputs["logits_to_keep"] = logits_to_keep + 1
        model_inputs["use_cache"] = False
        with hidden_states_forward():
            hidden = model(**model_inputs).logits
        hidden = hidden[:, :-1, :][:, -logits_to_keep:, :]
        completion_ids = input_ids_batch[:, -logits_to_keep:]
        mask = attention_mask_batch[:, -logits_to_keep:] if traits["row_mask"] else None
        return score_hidden_states(
            unwrapped,
            hidden,
            completion_ids,
            self.temperature,
            mask = mask,
            entropy = compute_entropy,
            head_info = head_info,
        )

    pack = not vision and _rloo_packing_on()
    if pack:
        try:
            pack = _rloo_packing_allowed(self, model, unwrapped)
        except Exception:
            pack = False
    grad = torch.is_grad_enabled()
    if grad and getattr(unwrapped, "_unsloth_seq_packing_rloo_ok", None) is not True:
        pack = False
    all_logps, all_entropies = [], []
    for start in range(0, input_ids.size(0), batch_size):
        input_ids_batch = input_ids[start : start + batch_size]
        attention_mask_batch = attention_mask[start : start + batch_size]
        out = None
        layout = None
        # A kill verdict or non-OOM packed failure on an earlier chunk holds for the rest of this call.
        if pack and getattr(unwrapped, "_unsloth_seq_packing_rloo_ok", None) is False:
            pack = False
        if pack:
            try:
                layout = _rloo_packed_layout(
                    input_ids_batch, attention_mask_batch, logits_to_keep, unwrapped
                )
            except Exception:
                layout = None
        if layout is not None and (_rloo_trusted(unwrapped, layout) or not grad):
            trusted = _rloo_trusted(unwrapped, layout)
            try:
                # No-grad passes run the unwrapped model (no DDP buffer sync), like GRPO's.
                out = _rloo_packed_scores(
                    self,
                    model if grad else unwrapped,
                    unwrapped,
                    head_info,
                    input_ids_batch,
                    layout,
                    logits_to_keep,
                    compute_entropy,
                )
                packed_used = out is not None and trusted
                if out is not None and not trusted:
                    reference = padded(input_ids_batch, attention_mask_batch)
                    cmask = attention_mask_batch[:, -logits_to_keep:].float()
                    packed_used = reference is not None and _rloo_verify(
                        unwrapped, layout, out[0], reference[0], cmask
                    )
                    if not packed_used:
                        out = reference
                if packed_used:
                    self.__dict__["_unsloth_rloo_packed_chunks"] = (
                        self.__dict__.get("_unsloth_rloo_packed_chunks", 0) + 1
                    )
            except Exception as error:
                out = None
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                    unsafe = getattr(unwrapped, "_unsloth_seq_packing_rloo_unsafe_T", None)
                    total = layout[2]
                    unwrapped._unsloth_seq_packing_rloo_unsafe_T = (
                        total if unsafe is None else min(unsafe, total)
                    )
                else:
                    unwrapped._unsloth_seq_packing_rloo_ok = False
                _note(self, "_unsloth_rloo_packing_fallbacks", f"packed forward failed: {error!r}")
        if out is None:
            out = padded(input_ids_batch, attention_mask_batch)
        if out is None:
            # The forward ignored the flag: hand this model to TRL from now on (one wasted forward).
            self.__dict__["_unsloth_rloo_fused_off"] = True
            _note(
                self, "_unsloth_rloo_fused_fallbacks", "forward returned logits, not hidden states"
            )
            return None
        all_logps.append(out[0])
        if compute_entropy:
            all_entropies.append(out[1])
    if not torch.compiler.is_compiling():
        self.__dict__["_unsloth_rloo_fused_calls"] = (
            self.__dict__.get("_unsloth_rloo_fused_calls", 0) + 1
        )
    logps = torch.cat(all_logps, dim = 0)
    entropies = torch.cat(all_entropies, dim = 0) if compute_entropy else None
    if traits["aux"]:
        return logps, entropies, None
    return logps, entropies
