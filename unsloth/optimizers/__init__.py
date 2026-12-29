# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

from .q_galore_projector import GaLoreProjector
from .q_galore_adamw import QGaLoreAdamW8bit

__all__ = [
    "GaLoreProjector",
    "QGaLoreAdamW8bit",
    "AdamWBF16",
    "prepare_bf16_training",
    "enable_bf16_stochastic_rounding",
    "UnslothMuon",
    "muon_param_groups",
]


def __getattr__(name):
    if name in ("AdamWBF16", "prepare_bf16_training"):
        from . import bf16_adamw
        return getattr(bf16_adamw, name)
    if name == "enable_bf16_stochastic_rounding":
        from . import bf16_stochastic_rounding
        return getattr(bf16_stochastic_rounding, name)
    if name in ("UnslothMuon", "muon_param_groups"):
        from . import muon
        return getattr(muon, name)
    raise AttributeError(name)
