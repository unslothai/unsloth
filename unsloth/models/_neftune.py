# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""NEFTune's noise belongs to the trained forward: teacher, reference and rollout scoring read clean embeddings."""

import contextlib
import functools
import sys

import torch

from ._on_policy_distillation import neftune_off

__all__ = ["patch_trl_use_adapter", "wrap_rollout_scoring"]


def patch_trl_use_adapter():
    """TRL scores a frozen "ref" or "teacher" adapter of the student inside use_adapter()."""
    try:
        import trl.trainer.utils as utils
    except ImportError:
        return
    original = getattr(utils, "use_adapter", None)
    if original is None or getattr(original, "_unsloth_neftune_off", False):
        return

    @functools.wraps(original)
    @contextlib.contextmanager
    def use_adapter(model, *args, **kwargs):
        with original(model, *args, **kwargs), neftune_off(model):
            yield

    use_adapter._unsloth_neftune_off = True
    for name, module in list(sys.modules.items()):
        if (
            name.startswith("trl.")
            and getattr(module, "__dict__", {}).get("use_adapter") is original
        ):
            module.use_adapter = use_adapter


def _score_without_noise(function):
    @functools.wraps(function)
    def wrapped(self, model, *args, **kwargs):
        # With gradients on, this is the trained forward.
        with contextlib.nullcontext() if torch.is_grad_enabled() else neftune_off(model):
            return function(self, model, *args, **kwargs)

    wrapped._unsloth_neftune_off = True
    return wrapped


def wrap_rollout_scoring(trainer_cls):
    """The rollout was sampled in eval mode, so its old log-probs are scored without noise too."""
    for name in ("_get_per_token_logps_and_entropies", "_get_per_token_logps"):
        function = getattr(trainer_cls, name, None)
        if function is not None and not getattr(function, "_unsloth_neftune_off", False):
            setattr(trainer_cls, name, _score_without_noise(function))
