# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Past a card's memory Windows raises nothing: it moves data to system RAM, and training steps take many times longer."""

import logging
import os
import platform
import sys

import torch

from ._windows_commit import _charged_to_windows, ask_windows_early
from .rocm_build import is_rocm_torch

__all__ = ["before_load", "plan_margin", "warn_if_too_large"]

logger = logging.getLogger("unsloth")

# Free bytes shrink between a plan and the training: kernels, driver and desktop took 0.6 GiB more on an RTX 4060 Ti.
_PLAN_MARGIN = 768 << 20


def _spills():
    return sys.platform == "win32" or "microsoft" in platform.release().lower()


def _watched(device):
    return (
        _spills()
        and os.environ.get("UNSLOTH_WINDOWS_CARD_LIMIT", "1").strip() != "0"
        and not is_rocm_torch(torch)
        and not _charged_to_windows(device)
    )


def plan_margin(device = None):
    try:
        return _PLAN_MARGIN if _watched(device) else 0
    except Exception:
        return 0


_OTHERS = {}  # card -> bytes of the desktop, other programs and CUDA itself
_PEAKS = "_unsloth_card_peaks"


def before_load():
    """A full card reads 0 bytes free whatever the other programs hold, so they are measured before the model comes."""
    try:
        if _spills() and torch.cuda.is_available() and _watched(None):
            card = torch.cuda.current_device()
            free, total = torch.cuda.mem_get_info(card)
            # Below 0 when an earlier model of this process is already past the card.
            _OTHERS[card] = max(0, total - free - torch.cuda.memory_reserved(card))
        elif _spills() and torch.cuda.is_available():
            ask_windows_early()
    except Exception as error:
        logger.debug("Unsloth: free GPU memory was not read: %r", error)


def warn_if_too_large(trainer):
    """Called before each micro-batch: one message, from the second step on, when training needs more than the card."""
    if not _OTHERS:
        return
    peaks = trainer.__dict__.setdefault(_PEAKS, [])
    card = torch.cuda.current_device()
    if len(peaks) > 7 or card not in _OTHERS:
        return
    # Once per optimizer step: the optimizer's own memory comes with the first one.
    step = getattr(getattr(trainer, "state", None), "global_step", None)
    if step is not None and peaks and peaks[-1][2] == step:
        return
    allocated = torch.cuda.max_memory_allocated(card)
    reserved = torch.cuda.max_memory_reserved(card)
    peaks.append((allocated, reserved, step))
    # A peak that no step raised is the one of loading the model, or of an earlier training.
    if len(peaks) < 3 or allocated <= peaks[0][0]:
        return
    if reserved <= peaks[0][1]:
        reserved = torch.cuda.memory_reserved(card)
    # PyTorch's cache counts half: a step reuses part of it, and with a little of it outside no step got slower.
    need = (allocated + reserved) // 2
    room = torch.cuda.get_device_properties(card).total_memory - _OTHERS[card]
    if need <= room:
        return
    free = torch.cuda.mem_get_info(card)[0]
    if free > _PLAN_MARGIN:
        # Not full now: another program closed since the load, or a sleeping vLLM engine gave its memory back.
        room = max(room, free + torch.cuda.memory_reserved(card))
        if need <= room:
            return
    peaks.extend([None] * 8)
    logger.warning(
        f"Unsloth: training needs {need / 2**30:.2f} GiB of GPU memory, but only {room / 2**30:.2f} GiB of this "
        "card are free for it. Windows moves the rest to system RAM, so each step can take many times longer. Lower "
        'max_seq_length or the batch size, or keep more layers in RAM with offload_layers ("auto" or a number).'
    )
