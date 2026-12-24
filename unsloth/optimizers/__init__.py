# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
