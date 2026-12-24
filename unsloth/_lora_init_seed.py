# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Default LoRA-init seed for get_peft_model, from unsloth_zoo so CPU and MLX share a counter; no torch/mlx imports."""

__all__ = ["seed_default_lora_init"]

try:
    from unsloth_zoo.lora_init_seed import seed_default_lora_init
except ImportError:

    def seed_default_lora_init(fn = None, *, backend = "torch"):
        if fn is None:
            return lambda f: f
        return fn
