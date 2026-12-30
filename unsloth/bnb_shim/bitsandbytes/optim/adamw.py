# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""bitsandbytes <= 0.50 decays after the Adam step, as UNSLOTH_BNB_DECAY_AFTER_STEP=1 does."""

from .adam import _AdamBase

__all__ = ["AdamW", "AdamW8bit", "AdamW32bit", "PagedAdamW", "PagedAdamW8bit", "PagedAdamW32bit"]


class AdamW(_AdamBase):
    _WEIGHT_DECAY = 1e-2


class AdamW8bit(_AdamBase):
    _WEIGHT_DECAY, _BITS = 1e-2, 8


class AdamW32bit(_AdamBase):
    _WEIGHT_DECAY, _BITS = 1e-2, 32


class PagedAdamW(_AdamBase):
    _WEIGHT_DECAY, _PAGED = 1e-2, True


class PagedAdamW8bit(_AdamBase):
    _WEIGHT_DECAY, _BITS, _PAGED = 1e-2, 8, True


class PagedAdamW32bit(_AdamBase):
    _WEIGHT_DECAY, _BITS, _PAGED = 1e-2, 32, True
