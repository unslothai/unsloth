# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Label smoothing through the fused CE, without full logits; UNSLOTH_FUSED_LABEL_SMOOTHING=0 disables it."""

import inspect
import os
import weakref

import torch

try:
    from peft.tuners.tuners_utils import BaseTunerLayer as _BaseTunerLayer
except Exception:
    _BaseTunerLayer = None
try:
    from peft import PeftMixedModel as _PeftMixedModel, PeftModel as _PeftModel
    _PeftModels = (_PeftModel, _PeftMixedModel)
except Exception:
    _PeftModels = ()
try:
    from transformers.trainer_pt_utils import LabelSmoother as _LabelSmoother
except Exception:
    _LabelSmoother = ()
try:
    # unsloth_zoo's check also catches merged-then-disabled heads; an older zoo lacks it.
    from unsloth_zoo.fused_losses.forward_adapter import (
        lm_head_needs_module_forward as _zoo_head_needs_module_forward,
    )
except Exception:
    _zoo_head_needs_module_forward = None

__all__ = [
    "fused_label_smoothing_compute_loss",
    "ignore_index_in_force",
    "shift_missed_label_smoothing",
]


def _off():
    # Read per call: the variable may be set after `import unsloth`.
    return os.environ.get("UNSLOTH_FUSED_LABEL_SMOOTHING", "1") == "0"


# Models whose forward did not reach the fused CE once; they keep the stock LabelSmoother.
_FALLBACK_MODELS = weakref.WeakSet()
STATS = {"fused": 0, "fallback": 0}


def _override():
    try:
        from unsloth_zoo.fused_losses.cross_entropy_loss import (
            unsloth_label_smoothing_override,
        )
    except Exception:
        return None
    return unsloth_label_smoothing_override


def _transformers_at_least(version):
    try:
        import transformers
        from packaging.version import Version
        return Version(transformers.__version__) >= Version(version)
    except Exception:
        return False


def _accepts_num_items(smoother):
    try:
        return "num_items_in_batch" in inspect.signature(smoother.__call__).parameters
    except (TypeError, ValueError):
        return False


_TRAINER_PASSES_COUNT = bool(_LabelSmoother) and _accepts_num_items(_LabelSmoother)
_TRAINER_COUNTS_TP_RANKS_ONCE = _transformers_at_least("5.10.0")


def _router_logits_requested(trainer, model, inputs):
    # With router logits the model adds the MoE aux loss to its own loss; LabelSmoother never sees it.
    if getattr(trainer, "aux_loss_enabled", False) or inputs.get("output_router_logits", False):
        return True
    for module in (model, getattr(model, "module", None), getattr(trainer, "model", None)):
        config = getattr(module, "config", None)
        if config is None:
            continue
        configs = [config]
        if hasattr(config, "get_text_config"):
            try:
                configs.append(config.get_text_config())
            except Exception:
                pass
        if any(getattr(c, "output_router_logits", False) for c in configs):
            return True
    return False


def ignore_index_in_force(trainer, labels):
    """The label this trainer's loss skips, for labels Unsloth adds or masks; None if nobody can tell."""
    loss = getattr(trainer, "compute_loss_func", None)
    if not callable(loss):  # TRL also sets a text here
        loss = getattr(trainer, "label_smoother", None)
    if loss is None:
        return -100
    index = getattr(loss, "ignore_index", None)
    if index is None:
        try:
            index = inspect.signature(loss).parameters["ignore_index"].default
        except (KeyError, TypeError, ValueError):
            pass
    if type(index) is int:
        return index
    module = getattr(loss, "__module__", None) or type(loss).__module__
    if module.split(".")[0] in ("transformers", "trl", "unsloth", "unsloth_zoo"):
        return -100
    collator = getattr(trainer, "data_collator", None)
    for name in ("label_pad_token_id", "ignore_index"):
        index = getattr(collator, name, None)
        if type(index) is int:
            return index
    # A loss that meets -100 in the batch has to skip it: it is no token.
    if isinstance(labels, torch.Tensor) and (labels == -100).any():
        return -100
    return None


def _output_head(model):
    for module in (model, getattr(model, "module", None)):
        getter = getattr(module, "get_output_embeddings", None)
        head = None
        if callable(getter):
            try:
                head = getter()
            except Exception:
                head = None
        if head is None:
            head = getattr(module, "lm_head", None)
        if isinstance(head, torch.nn.Module):
            return head
    return None


def _head_has_live_adapter(head):
    # An active, unmerged PEFT adapter in the head adds what .weight lacks.
    if not head._modules or _BaseTunerLayer is None:
        return False
    for module in head.modules():
        if not isinstance(module, _BaseTunerLayer):
            continue
        merged = set(getattr(module, "merged_adapters", None) or ())
        if getattr(module, "disable_adapters", False):
            # A disabled forward unmerges first, so a merged weight is not what it computes with.
            if merged:
                return True
            continue
        held = set()
        for layer_name in getattr(module, "adapter_layer_names", None) or ():
            held.update(getattr(module, layer_name, None) or ())
        if any(
            n in held and n not in merged for n in (getattr(module, "active_adapters", None) or ())
        ):
            return True
    return False


def output_head_not_fusable(head):
    # The fused CE reads only lm_head.weight: a live adapter would get no gradient and a bias would be lost.
    if getattr(head, "bias", None) is not None:
        return True
    weight = head._parameters.get("weight")
    if weight is not None and weight.device.type == "meta":
        return True  # accelerate offloaded it: only the head's own call loads it
    if not head._modules:
        return False
    if (
        _zoo_head_needs_module_forward is not None
        and _BaseTunerLayer is not None
        and isinstance(head, _BaseTunerLayer)
    ):
        return bool(_zoo_head_needs_module_forward(head))
    return _head_has_live_adapter(head)


def _head_not_fusable(model):
    head = _output_head(model)
    return head is not None and output_head_not_fusable(head)


def _skip_reason(trainer, model, inputs, return_outputs):
    smoother = getattr(trainer, "label_smoother", None)
    if _off() or smoother is None:
        return "off"
    # Evaluation keeps the stock smoother and its logits.
    if return_outputs or not torch.is_grad_enabled():
        return "eval"
    if getattr(trainer, "compute_loss_func", None) is not None:
        return "compute_loss_func"
    if getattr(trainer.args, "loss_type", None) not in (None, "nll"):
        return "loss_type"
    # A subclass or custom callable may compute another objective.
    if type(smoother).__name__ != "LabelSmoother" or not type(smoother).__module__.startswith(
        "transformers."
    ):
        return "smoother"
    if (
        not float(getattr(smoother, "epsilon", 0.0) or 0.0) > 0.0
        or getattr(smoother, "ignore_index", -100) != -100
    ):
        return "smoother"
    labels = inputs.get("labels", None)
    if not isinstance(labels, torch.Tensor) or labels.dim() < 2:
        return "labels"
    if inputs.get("shift_labels", None) is not None or "fused_lm_head" in inputs:
        return "shift_labels"
    if model in _FALLBACK_MODELS:
        return "fell_back"
    if _router_logits_requested(trainer, model, inputs):
        return "router_logits"
    if _head_not_fusable(model):
        return "head"
    if _override() is None:
        return "zoo"
    return None


_CAUSAL_LM_NAMES = None


def _shift_missed(trainer, model):
    """Trainer shifts only for MODEL_FOR_CAUSAL_LM_MAPPING_NAMES; causal VLMs outside it miss the shift."""
    if os.environ.get("UNSLOTH_LABEL_SMOOTHING_CAUSAL_SHIFT", "1") == "0":
        return False
    global _CAUSAL_LM_NAMES
    if _CAUSAL_LM_NAMES is None:
        try:
            from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
        except Exception:
            return False
        _CAUSAL_LM_NAMES = frozenset(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values())
    try:
        # Inlined accelerator.unwrap_model peel to avoid its per-call cost.
        root = model
        for _ in range(8):
            children = root._modules
            inner = children.get("_orig_mod", None) or children.get("module", None)
            if not isinstance(inner, torch.nn.Module):
                break
            root = inner
        # Name a PEFT model by its base_model.model, as Trainer does.
        if _PeftModels and isinstance(root, _PeftModels):
            root = root.base_model.model
        name = root._get_name()
    except Exception:
        return False
    if name in _CAUSAL_LM_NAMES:
        return False
    config = getattr(root, "config", None)
    # Encoder-decoders score unshifted labels against decoder logits; a custom loss is unknown.
    if config is None or "_loss_function" in vars(root):
        return False
    configs = [config]
    try:
        configs.append(config.get_text_config())
    except Exception:
        pass
    if any(getattr(c, "is_encoder_decoder", False) for c in configs):
        return False
    return getattr(root, "loss_type", None) in ("ForCausalLM", "ForConditionalGeneration")


class _StepLabelSmoother:
    """LabelSmoother averages one micro-batch before Transformers 5.15; this averages over the step."""

    def __init__(
        self,
        original,
        num_items_in_batch,
        count,
        parts = None,
    ):
        self.original = original
        self.num_items_in_batch = num_items_in_batch
        self.count = count
        self.parts = parts
        self.epsilon = original.epsilon
        self.ignore_index = original.ignore_index

    def __call__(
        self,
        model_output,
        labels,
        shift_labels = False,
        num_items_in_batch = None,  # Transformers 5.15+: counts another ignore_index as targets
    ):
        loss = self.original(model_output, labels, shift_labels = shift_labels)
        if shift_labels:
            labels = labels[..., 1:]
        active = (labels != self.ignore_index).sum().to(loss.device)
        if self.parts is not None:
            return (loss / self.parts).masked_fill(active == 0, 0.0)
        divisor = self.num_items_in_batch
        # Before 5.14 the count of an evaluation batch includes the first column, which nothing predicts.
        if self.count is not None and not torch.is_grad_enabled():
            divisor = self.count([{"labels": labels, "shift_labels": labels}], loss.device)
        if isinstance(divisor, torch.Tensor):
            divisor = divisor.to(loss.device)
        return (loss * (active / divisor)).masked_fill(active == 0, 0.0)


def _micro_batches(trainer):
    """How many equal parts Trainer adds up to one loss: micro-batches, times the devices it multiplies by."""
    args = trainer.args
    parts = 1
    if torch.is_grad_enabled():
        parts = getattr(
            trainer, "current_gradient_accumulation_steps", args.gradient_accumulation_steps
        )
    if args.average_tokens_across_devices:
        if args.n_gpu > 1:
            return parts * args.n_gpu
        processes = trainer.accelerator.num_processes
        layout = getattr(trainer.accelerator, "parallelism_config", None)
        if layout is not None and _TRAINER_COUNTS_TP_RANKS_ONCE:
            processes //= layout.tp_size
        parts *= processes
    return parts


def _over_the_step(trainer, smoother, num_items_in_batch):
    if (
        num_items_in_batch is None
        or not isinstance(smoother, _LabelSmoother)
        # Trainer passes the count by version, whatever a subclass accepts.
        or (_TRAINER_PASSES_COUNT and smoother.ignore_index == -100)
        or not getattr(trainer, "model_accepts_loss_kwargs", False)
        or os.environ.get("UNSLOTH_LABEL_SMOOTHING_STEP_COUNT", "1") == "0"
    ):
        return smoother
    return _StepLabelSmoother(
        smoother,
        num_items_in_batch,
        getattr(trainer, "_get_num_items_in_batch", None),
        # Trainer counts labels != -100: with another ignore_index every micro-batch keeps its own mean.
        None if smoother.ignore_index == -100 else _micro_batches(trainer),
    )


class _ShiftedLabelSmoother:
    def __init__(self, original):
        self.original = original
        self.epsilon = original.epsilon
        self.ignore_index = original.ignore_index

    def __call__(
        self,
        model_output,
        labels,
        shift_labels = False,
        **kwargs,
    ):
        return self.original(model_output, labels, shift_labels = True, **kwargs)


class _Injection:
    def __init__(self, labels):
        self.labels = labels
        self.seen = False
        self.done = False
        self.state = None
        self.args = None
        self.kwargs = None


class _FusedLabelSmoother:
    def __init__(
        self,
        original,
        state,
        injection,
        model,
        force_shift = False,
    ):
        self.original = original
        self.force_shift = force_shift
        self.epsilon = original.epsilon
        self.ignore_index = original.ignore_index
        self._state = state
        self._injection = injection
        self._model = model

    def _fallback(self, model_output, labels, shift_labels, kwargs):
        STATS["fallback"] += 1
        _FALLBACK_MODELS.add(self._model)
        if isinstance(model_output, dict):
            logits = model_output.get("logits", None)
        else:
            # A labelled (injected) forward returns (loss, logits, ...); a label-free one (logits, ...).
            has_loss = (
                self._injection.done
                and len(model_output) > 1
                and isinstance(model_output[0], torch.Tensor)
                and model_output[0].dim() == 0
            )
            logits = (
                model_output[1] if has_loss else (model_output[0] if len(model_output) else None)
            )
        if not (
            isinstance(logits, torch.Tensor)
            and logits.dim() == labels.dim() + 1
            and logits.shape[:-1] == labels.shape
        ):
            injection = self._injection
            if injection.args is None:
                return self.original(model_output, labels, shift_labels = shift_labels, **kwargs)
            # No usable logits came back: run the stock label-free forward again.
            del model_output, logits
            model_output = self._model(*injection.args, **injection.kwargs)
            return self.original(model_output, labels, shift_labels = shift_labels, **kwargs)
        # LabelSmoother reads output[0] of a tuple, which is the loss when labels were injected.
        if not isinstance(model_output, dict):
            model_output = (logits,)
        return self.original(model_output, labels, shift_labels = shift_labels, **kwargs)

    def __call__(
        self,
        model_output,
        labels,
        shift_labels = False,
        **kwargs,
    ):
        shift_labels = shift_labels or self.force_shift
        state = self._state
        engaged = state.engaged
        # Later forwards in this compute_loss (TRL's no-grad metrics forward) keep their plain loss.
        state.active = False
        if not (shift_labels and self._injection.done and engaged == 1):
            return self._fallback(model_output, labels, shift_labels, kwargs)
        loss = model_output.get("loss", None) if isinstance(model_output, dict) else model_output[0]
        if not isinstance(loss, torch.Tensor):
            return self._fallback(model_output, labels, shift_labels, kwargs)
        STATS["fused"] += 1
        return loss


def fused_label_smoothing_compute_loss(
    trainer, model, inputs, return_outputs, num_items_in_batch, call
):
    # A custom smoother callable keeps its own alignment (and may lack epsilon / shift_labels).
    force_shift = isinstance(
        getattr(trainer, "label_smoother", None), _LabelSmoother
    ) and _shift_missed(trainer, model)
    reason = _skip_reason(trainer, model, inputs, return_outputs)
    if reason is not None:
        STATS["skip_" + reason] = STATS.get("skip_" + reason, 0) + 1
        return _call_with_repairs(trainer, call, num_items_in_batch, force_shift)
    original = trainer.label_smoother
    stepped = _over_the_step(trainer, original, num_items_in_batch)
    labels = inputs["labels"]
    if num_items_in_batch is not None and (stepped is not original or _accepts_num_items(original)):
        divisor = num_items_in_batch
    else:
        # LabelSmoother's own count: active shifted labels in this micro-batch.
        divisor = (labels[..., 1:] != original.ignore_index).sum()
    injection = _Injection(labels)

    def _inject(module, args, kwargs):
        # Only the step's first forward, and only if it is a label-free training forward.
        if injection.seen:
            return None
        injection.seen = True
        if (
            kwargs.get("labels", None) is not None
            or kwargs.get("fused_lm_head", False)
            or not torch.is_grad_enabled()
        ):
            return None
        injection.done = True
        injection.args, injection.kwargs = args, dict(kwargs)
        injection.state.active = True
        return args, {**kwargs, "labels": injection.labels}

    handle = model.register_forward_pre_hook(_inject, with_kwargs = True)
    try:
        with _override()(original.epsilon, divisor) as state:
            # Armed by the hook, so a forward with its own labels is not smoothed.
            state.active = False
            injection.state = state
            trainer.label_smoother = _FusedLabelSmoother(
                stepped, state, injection, model, force_shift
            )
            return call()
    finally:
        trainer.label_smoother = original
        handle.remove()


def _call_with_repairs(trainer, call, num_items_in_batch, shift):
    original = getattr(trainer, "label_smoother", None)
    smoother = _over_the_step(trainer, original, num_items_in_batch)
    if shift:
        smoother = _ShiftedLabelSmoother(smoother)
    if smoother is original:
        return call()
    trainer.label_smoother = smoother
    try:
        return call()
    finally:
        trainer.label_smoother = original


def shift_missed_label_smoothing(
    trainer,
    model,
    call,
    num_items_in_batch = None,
):
    if not isinstance(trainer.label_smoother, _LabelSmoother):
        return call()
    return _call_with_repairs(trainer, call, num_items_in_batch, _shift_missed(trainer, model))
