# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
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

"""Per-channel activation snapshots of the decoder layers during training.

On about ``captures`` evenly spaced steps, and on the last one, ActivationCaptureCallback averages |hidden state|
over every token and micro-batch, for each channel of each decoder layer, and hands a fixed set of channels to
``on_capture(step, snapshot)``::

    {"channels": [3, 17, ...], "pinned": [17], "layers": {"0": [0.41, ...], "1": [...]}}

The hooks exist only during a captured step. ``None`` stands for a NaN or infinite value.
"""

import math
import random
from typing import Callable, Dict, List, Optional

import torch
from transformers import TrainerCallback

__all__ = ["ActivationCaptureCallback"]

_ROWS = 2048


_NON_TEXT_PARTS = (
    "vision",
    "visual",
    "image",
    "audio",
    "speech",
    "vit",
    "siglip",
    "mm_projector",
    "multi_modal",
)


def _text_decoder_layers(model):
    found = []
    for name, module in model.named_modules():
        parts = name.split(".")
        if parts[-1] != "layers" or not isinstance(module, torch.nn.ModuleList) or len(module) == 0:
            continue
        if any(tag in part.lower() for part in parts[:-1] for tag in _NON_TEXT_PARTS):
            continue
        found.append((name, module))
    if not found:
        return None
    # A multimodal model's text stack sits under language_model; otherwise the outermost list wins.
    found.sort(key = lambda nm: ("language_model" not in nm[0], nm[0].count("."), -len(nm[1])))
    return found[0][1]


class ActivationCaptureCallback(TrainerCallback):
    def __init__(
        self,
        model,
        on_capture: Callable[[int, dict], None],
        captures: int = 30,
        max_channels: int = 64,
        pinned_channels: int = 8,
        seed: int = 42,
    ):
        self._layers = _text_decoder_layers(model)
        if self._layers is None:
            raise ValueError("ActivationCaptureCallback: no decoder `.layers` found on the model.")
        self._on_capture = on_capture
        self._captures = captures
        self._max_channels = max_channels
        self._pinned_channels = pinned_channels
        self._seed = seed
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        # One (rows, sum of |x|) per forward. DataParallel replicas append from their own threads and devices.
        self._sums: Dict[int, list] = {}
        self._channels: Optional[List[int]] = None
        self._pinned: List[int] = []

    def on_step_begin(self, args, state, control, **kwargs):
        # A run that raised inside a captured step left its hooks behind.
        self._remove_hooks()
        step = state.global_step
        interval = max(1, state.max_steps // self._captures)
        if step % interval == 0 or step == state.max_steps - 1:
            self._sums = {i: [] for i in range(len(self._layers))}
            self._hooks = [
                layer.register_forward_hook(self._make_hook(self._sums[i]))
                for i, layer in enumerate(self._layers)
            ]

    def on_step_end(self, args, state, control, **kwargs):
        if self._hooks:
            self._remove_hooks()
            self._emit(state.global_step - 1)

    def on_train_end(self, args, state, control, **kwargs):
        self._remove_hooks()

    def _remove_hooks(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    @staticmethod
    def _make_hook(sums):
        def hook(module, args, output):
            # Gradient checkpointing runs the layer again inside backward: the same tokens a second time.
            if torch._C._current_graph_task_id() != -1:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            with torch.no_grad():
                rows = hidden.detach().flatten(0, -2)
                sums.append(
                    (
                        rows.shape[0],
                        sum(c.abs().sum(dim = 0, dtype = torch.float32) for c in rows.split(_ROWS)),
                    )
                )

        # Layer-major accumulation runs a step with this hook the standard way.
        hook._unsloth_activation_capture = True
        return hook

    def _emit(self, step):
        means = {}
        for i, parts in self._sums.items():
            if parts:
                total = sum(part.cpu() for _, part in parts)
                means[i] = total / sum(rows for rows, _ in parts)
        self._sums = {}
        if not means:
            return
        if self._channels is None:
            self._pick_channels(means)
        layers = {
            str(i): [v if math.isfinite(v) else None for v in mean[self._channels].tolist()]
            for i, mean in means.items()
        }
        self._on_capture(
            step, {"channels": self._channels, "pinned": self._pinned, "layers": layers}
        )

    def _pick_channels(self, means):
        """The channels furthest above their layer's median, which a random sample would miss, plus a random fill."""
        width = min(len(mean) for mean in means.values())
        if width <= self._max_channels:
            self._channels = list(range(width))
            return
        ratio = torch.zeros(width)
        for mean in means.values():
            mean = mean[:width].nan_to_num(0.0, posinf = 0.0)
            ratio = torch.maximum(ratio, mean / mean.median().clamp_min(1e-12))
        self._pinned = sorted(ratio.topk(self._pinned_channels).indices.tolist())
        rest = sorted(set(range(width)) - set(self._pinned))
        fill = random.Random(self._seed).sample(rest, self._max_channels - len(self._pinned))
        self._channels = sorted(self._pinned + fill)
