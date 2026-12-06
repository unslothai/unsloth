# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Reentrant-checkpoint input grads for a model without ``for_training`` (plain transformers / PEFT):
the generated trainers strip TRL's prepare_peft_model, which otherwise sets this up."""

__all__ = ["prepare_plain_model_for_training"]


def _input_embedding_weight(model):
    try:
        embeddings = model.get_input_embeddings()
    except Exception:
        return None
    return getattr(embeddings, "weight", None)


def prepare_plain_model_for_training(args, model):
    """Returns True if an input-grad hook was installed on a model without ``for_training``."""
    if model is None or hasattr(model, "for_training"):
        return False
    if not getattr(args, "gradient_checkpointing", False):
        return False
    # Only the reentrant checkpoint needs it, as in TRL's enable_gradient_checkpointing.
    gc_kwargs = getattr(args, "gradient_checkpointing_kwargs", None)
    if isinstance(gc_kwargs, dict) and not gc_kwargs.get("use_reentrant", True):
        return False
    weight = _input_embedding_weight(model)
    # A trainable embedding already gives its output a grad_fn.
    if weight is None or getattr(weight, "requires_grad", False):
        return False
    if getattr(model, "_require_grads_hook", None) is not None:
        return False
    if not hasattr(model, "enable_input_require_grads"):
        return False
    model.enable_input_require_grads()
    return True
