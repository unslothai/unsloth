# Copyright 2026 Ideogram AI and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations  # Unsloth patch: PEP 604 annotations must not evaluate on Python 3.9.

from dataclasses import dataclass

import numpy as np
import PIL.Image

from diffusers.utils import BaseOutput


@dataclass
class Ideogram46PipelineOutput(BaseOutput):
    """
    Output class for the Ideogram 4.6 dev pipeline.

    Args:
        images (`list[PIL.Image.Image]` or `np.ndarray`):
            List of denoised PIL images of length `batch_size`, or numpy array of shape `(batch_size, height, width,
            num_channels)`.
    """

    images: list[PIL.Image.Image] | np.ndarray
