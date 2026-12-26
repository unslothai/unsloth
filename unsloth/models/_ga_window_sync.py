# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Backport of transformers 5.27.1's window-end sync: without it, a length-less dataloader leaks grads into the next epoch."""

import inspect
import os
import re
import sys
import textwrap

__all__ = [
    "sync_short_accumulation_windows",
    "patch_trainer_short_window_sync",
]

_SYNC_LINE = re.compile(
    r"do_sync_step = \(step \+ 1\) % (?:self\.)?args\.gradient_accumulation_steps == 0 or \(step \+ 1\) == steps_in_epoch"
)
_ALREADY_SYNCED = re.compile(r"if i == len\(batch_samples\) - 1:\s*\n\s*do_sync_step = True")
_WINDOW_LOOP = "for i, inputs in enumerate(batch_samples):"


def _enabled():
    value = os.environ.get("UNSLOTH_GA_WINDOW_SYNC", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def sync_short_accumulation_windows(source):
    if not _enabled() or _WINDOW_LOOP not in source or _ALREADY_SYNCED.search(source):
        return source
    matches = _SYNC_LINE.findall(source)
    if len(matches) != 1:
        return source
    return source.replace(matches[0], matches[0] + " or i == len(batch_samples) - 1", 1)


def patch_trainer_short_window_sync(Trainer):
    run_epoch = getattr(Trainer, "_run_epoch", None)
    if run_epoch is None or getattr(run_epoch, "_unsloth_ga_window_sync", False):
        return False
    try:
        source = textwrap.dedent(inspect.getsource(run_epoch))
    except (OSError, TypeError):
        return False
    fixed = sync_short_accumulation_windows(source)
    if fixed is source or not fixed.startswith("def _run_epoch("):
        return False
    module = sys.modules.get(run_epoch.__module__)
    if module is None:
        return False
    namespace = {}
    try:
        # Pad to the original line number so tracebacks still point into trainer.py.
        first_line = getattr(getattr(run_epoch, "__code__", None), "co_firstlineno", 1)
        code = compile(
            "\n" * (first_line - 1) + fixed,
            getattr(module, "__file__", None) or "<_run_epoch>",
            "exec",
        )
        exec(code, module.__dict__, namespace)
    except Exception:
        return False
    patched = namespace["_run_epoch"]
    patched.__qualname__ = run_epoch.__qualname__
    patched.__doc__ = run_epoch.__doc__
    patched._unsloth_ga_window_sync = True
    patched._unsloth_original = run_epoch
    Trainer._run_epoch = patched
    return True
