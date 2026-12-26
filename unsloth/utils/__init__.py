# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib

# Import models first, else the CPU route sees attention_dispatch half initialised (import cycle via llama.py).
importlib.import_module("..models", __name__)
from .packing import (
    configure_padding_free,
    configure_sample_packing,
    enable_padding_free_metadata,
    enable_sample_packing,
    mark_allow_overlength,
)
from .attention_dispatch import (
    AttentionConfig,
    AttentionContext,
    FLASH_DENSE,
    FLASH_VARLEN,
    SDPA,
    XFORMERS,
    run_attention,
    select_attention_backend,
)

__all__ = [
    "configure_sample_packing",
    "configure_padding_free",
    "enable_sample_packing",
    "enable_padding_free_metadata",
    "mark_allow_overlength",
    "AttentionConfig",
    "AttentionContext",
    "FLASH_VARLEN",
    "FLASH_DENSE",
    "XFORMERS",
    "SDPA",
    "run_attention",
    "select_attention_backend",
]
