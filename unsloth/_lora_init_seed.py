# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""get_peft_model(random_state = None): seed the LoRA init from a fixed base plus a per-process call counter.

The first omitted seed draws the same adapter as random_state = 3407, so fresh runs and ranks agree; a later call
(LoRA, merge, LoRA again) draws a new basis. The caller's global torch / numpy / random streams are restored after.
The helper lives in unsloth_zoo so the CPU and MLX routes share one counter; no torch or mlx import here.
"""

__all__ = ["seed_default_lora_init"]

try:
    from unsloth_zoo.lora_init_seed import seed_default_lora_init
except ImportError:  # an older unsloth_zoo: an omitted random_state leaves the init unseeded

    def seed_default_lora_init(fn = None, *, backend = "torch"):
        if fn is None:
            return lambda f: f
        return fn
