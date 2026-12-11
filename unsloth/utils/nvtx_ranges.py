# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Opt-in UNSLOTH_NVTX=1: named phase ranges for nsys and torch.profiler traces.

Ranges: unsloth::forward (compute_loss), unsloth::backward (accelerator.backward), unsloth::optimizer_step
(between the on_pre_optimizer_step and on_optimizer_step callbacks), and for GRPO style trainers
unsloth::grpo_generate_and_score, unsloth::grpo_generate, unsloth::grpo_score (reward functions) and
unsloth::grpo_logprobs.

Each range is a torch.profiler record_function (visible to torch.profiler on CPU, CUDA and ROCm) plus a
torch.cuda.nvtx push / pop when CUDA is available (visible to nsys without emit_nvtx). Under
torch.autograd.profiler.emit_nvtx the record_function also emits NVTX, so the name shows twice there.

The env var is read once at import. When it is off nothing is wrapped and no callback is added, so the
training step runs the exact same code as before. The wrappers sit on trainer methods, outside any
torch.compile region, so they add no graph breaks.
"""

import functools
import os

import torch

__all__ = [
    "NVTX_ENABLED",
    "nvtx_range",
    "install_nvtx_ranges",
    "maybe_install_nvtx_ranges",
]

NVTX_ENABLED = os.environ.get("UNSLOTH_NVTX", "0").strip().lower() not in (
    "",
    "0",
    "false",
    "no",
    "off",
)

_USE_CUDA_NVTX = None


def _use_cuda_nvtx():
    global _USE_CUDA_NVTX
    if _USE_CUDA_NVTX is None:
        try:
            _USE_CUDA_NVTX = bool(torch.cuda.is_available()) and hasattr(torch.cuda, "nvtx")
        except Exception:
            _USE_CUDA_NVTX = False
    return _USE_CUDA_NVTX


class nvtx_range:
    """Context manager: record_function always, plus an NVTX range when CUDA is available."""

    __slots__ = ("name", "_rf", "_nvtx")

    def __init__(self, name):
        self.name = name
        self._rf = None
        self._nvtx = False

    def __enter__(self):
        self._rf = torch.autograd.profiler.record_function(self.name)
        self._rf.__enter__()
        if _use_cuda_nvtx():
            try:
                torch.cuda.nvtx.range_push(self.name)
                self._nvtx = True
            except Exception:
                self._nvtx = False
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._nvtx:
            self._nvtx = False
            try:
                torch.cuda.nvtx.range_pop()
            except Exception:
                pass
        rf, self._rf = self._rf, None
        if rf is not None:
            rf.__exit__(exc_type, exc, tb)
        return False


def _wrap_method(obj, attr, name):
    original = getattr(obj, attr, None)
    if original is None or not callable(original):
        return False
    if getattr(original, "_unsloth_nvtx_wrapped", False):
        return False

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        with nvtx_range(name):
            return original(*args, **kwargs)

    wrapped._unsloth_nvtx_wrapped = True
    # Instance attribute: shadows the bound method for this object only, the class stays untouched.
    setattr(obj, attr, wrapped)
    return True


# (method, range) pairs for GRPO style trainers. _generate is the TRL >= 0.20 entry; older TRL generates inside
# _generate_and_score_completions, which still gets the outer range.
_RL_METHODS = (
    ("_generate_and_score_completions", "unsloth::grpo_generate_and_score"),
    ("_generate", "unsloth::grpo_generate"),
    ("_calculate_rewards", "unsloth::grpo_score"),
    ("_get_per_token_logps_and_entropies", "unsloth::grpo_logprobs"),
)


def _optimizer_callback():
    from transformers import TrainerCallback
    class UnslothNvtxOptimizerCallback(TrainerCallback):
        """Brackets optimizer.step(): Trainer calls on_pre_optimizer_step right before it, on_optimizer_step right after."""

        def __init__(self):
            self._range = None

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            if self._range is None:
                self._range = nvtx_range("unsloth::optimizer_step")
                self._range.__enter__()

        def on_optimizer_step(self, args, state, control, **kwargs):
            r, self._range = self._range, None
            if r is not None:
                r.__exit__(None, None, None)

    return UnslothNvtxOptimizerCallback()


def install_nvtx_ranges(trainer):
    """Wrap this trainer's phases in named ranges. Idempotent. Returns the list of installed range names."""
    if getattr(trainer, "_unsloth_nvtx_installed", False):
        return []
    installed = []
    if _wrap_method(trainer, "compute_loss", "unsloth::forward"):
        installed.append("unsloth::forward")
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None and _wrap_method(accelerator, "backward", "unsloth::backward"):
        installed.append("unsloth::backward")
    handler = getattr(trainer, "callback_handler", None)
    if handler is not None:
        try:
            trainer.add_callback(_optimizer_callback())
            installed.append("unsloth::optimizer_step")
        except Exception:
            pass
    for attr, name in _RL_METHODS:
        if _wrap_method(trainer, attr, name):
            installed.append(name)
    try:
        trainer._unsloth_nvtx_installed = True
    except Exception:
        pass
    return installed


def maybe_install_nvtx_ranges(trainer):
    """Init time hook: a no-op unless UNSLOTH_NVTX=1 was set before import."""
    if not NVTX_ENABLED:
        return []
    try:
        return install_nvtx_ranges(trainer)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning(f"Unsloth: could not enable NVTX ranges ({exc}).")
        return []
