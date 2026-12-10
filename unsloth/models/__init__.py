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

from .llama import FastLlamaModel
from .loader import FastLanguageModel, FastVisionModel, FastTextModel, FastModel
from .mistral import FastMistralModel
from .qwen2 import FastQwen2Model
from .qwen3 import FastQwen3Model
from .qwen3_moe import FastQwen3MoeModel
from .granite import FastGraniteModel
from .sentence_transformer import FastSentenceTransformer
from .decision import *
from .diffusion import *
from .diffusion_trainer import *

try:
    from .falcon_h1 import FastFalconH1Model
except:
    # falcon_h1 absent before transformers 4.53.0; skip
    pass
from .dpo import PatchDPOTrainer, PatchKTOTrainer
from .speculative import get_mtp_head

try:
    from .speculative import UnslothMTPTrainer, MTPTrainingArguments
    from .speculative import UnslothDSparkTrainer, DSparkTrainingArguments, Qwen3DSparkDrafter
except ImportError:
    pass
from ._utils import is_bfloat16_supported, is_vLLM_available, __version__
from .rl import PatchFastRL, vLLMSamplingParams
from .lora_init import patch_peft_calibration_eager as _patch_peft_calibration_eager

_patch_peft_calibration_eager()
del _patch_peft_calibration_eager
from ._fast_disable_adapter import patch_peft_disable_adapter as _patch_peft_disable_adapter

_patch_peft_disable_adapter()
del _patch_peft_disable_adapter
from .lora_merge import patch_peft_lora_merge as _patch_peft_lora_merge

_patch_peft_lora_merge()
del _patch_peft_lora_merge

__all__ = [
    "FastLlamaModel",
    "FastLanguageModel",
    "FastVisionModel",
    "FastTextModel",
    "FastModel",
    "FastMistralModel",
    "FastQwen2Model",
    "FastQwen3Model",
    "FastQwen3MoeModel",
    "FastGraniteModel",
    "FastSentenceTransformer",
    *decision.__all__,
    *diffusion.__all__,
    *diffusion_trainer.__all__,
    "PatchDPOTrainer",
    "PatchKTOTrainer",
    "get_mtp_head",
    "is_bfloat16_supported",
    "is_vLLM_available",
    "PatchFastRL",
    "vLLMSamplingParams",
    "__version__",
]
# Bound only when the optional imports above succeeded.
__all__ += [
    name
    for name in (
        "FastFalconH1Model",
        "UnslothMTPTrainer",
        "MTPTrainingArguments",
        "UnslothDSparkTrainer",
        "DSparkTrainingArguments",
        "Qwen3DSparkDrafter",
    )
    if name in globals()
]
