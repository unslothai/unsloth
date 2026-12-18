# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The INT8 LoRA activation-code cache drops its entry from a weakref callback. At interpreter exit that callback
can run after Python cleared the module's globals to None; it must not raise (a TypeError printed on exit)."""

import gc
import sys
import weakref

import torch

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.kernels.int8_lora as m


def test_xq_drop_survives_cleared_module_globals():
    raised = []
    previous_hook = sys.unraisablehook
    sys.unraisablehook = lambda info: raised.append(info.exc_value)
    cache = m._XQ
    root = torch.zeros(4)
    cache[0] = (None, weakref.ref(root, m._xq_drop), None, None)
    try:
        m._XQ = None  # what module teardown does to the global
        del root
        gc.collect()
    finally:
        m._XQ = cache
        sys.unraisablehook = previous_hook
    assert raised == []
    assert cache[0] is None


def test_xq_drop_keeps_a_newer_entry():
    old, new = torch.zeros(4), torch.zeros(4)
    m._XQ[0] = (None, weakref.ref(new, m._xq_drop), None, None)
    ref_old = weakref.ref(old)
    m._xq_drop(ref_old)
    assert m._XQ[0] is not None and m._XQ[0][1]() is new
    m.clear_int8_lora_cache()
