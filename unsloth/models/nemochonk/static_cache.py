# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""NemoChonk over a transformers StaticCache: every state keeps its address and shape, so generate can record a decode
step as a CUDA graph. Linear attention blocks hold their conv window and state, full attention blocks their keys, and
their values beside the indexer's keys."""

import inspect

import torch

__all__ = ["StaticStep", "fresh", "full_width", "is_static", "static_supported"]


def static_supported():
    """Whether this transformers builds a StaticCache with fixed linear attention layers (5.27)."""
    try:
        from transformers import cache_utils
        layer = cache_utils.STATIC_LAYER_TYPE_MAPPING["linear_attention"]
        return (
            layer is cache_utils.LinearAttentionLayer
            and "conv_kernel_size" in inspect.signature(layer.update_conv_state).parameters
        )
    except (ImportError, AttributeError, KeyError):
        return False


def is_static(cache):
    if cache is None or not static_supported():
        return False
    from transformers import StaticCache
    return isinstance(cache, StaticCache)


def _linear(cache):
    return next((layer for layer in cache.layers if hasattr(layer, "has_previous_state")), None)


def fresh(cache):
    """No token was written yet, read without a wait for the card."""
    layer = _linear(cache)
    return (
        not layer.has_previous_state[0] if layer is not None else int(cache.get_seq_length()) == 0
    )


def _slots(cache, new = 0):
    """Slots of the full attention layers once `new` more tokens are in (a growable layer grows here), else 0."""
    layers = [layer for layer in cache.layers if not hasattr(layer, "has_previous_state")]
    return max((layer.get_mask_sizes(new)[0] for layer in layers), default = 0)


def full_width(cache, mask):
    """The prompt's mask over all slots: one shape for every step. None when it hides nothing."""
    if mask is None or mask.dim() != 2:
        return mask
    if not cache.__dict__.get("_unsloth_prompt_padded", True):
        return None
    return _pad(mask, max(_slots(cache), mask.shape[1]))


def _pad(mask, width):
    return torch.nn.functional.pad(mask, (0, width - mask.shape[1]), value = 1)


class StaticStep:
    """One forward over the cache, in the place of NemoChonkCache: `visible` [b, t, slots] is set after the prompt."""

    def __init__(self, cache, rows, tokens, device):
        self.cache, self.rows, self.tokens, self.device = cache, rows, tokens, device
        self.fresh, self.visible = fresh(cache), None

    @property
    def layers_state(self):
        return self

    def look(self, mask):
        """Sets `visible` from the count on the card; returns the mask of this step's own tokens."""
        slots = _slots(self.cache, self.tokens)
        layer = _linear(self.cache)
        start = layer.cumulative_length_linear if layer is not None else self.cache.get_seq_length()
        device = start.device if isinstance(start, torch.Tensor) else self.device
        new = torch.arange(self.tokens, device = device) + start
        seen = torch.arange(slots, device = device) <= new[:, None]
        self.visible = seen.expand(self.rows, -1, -1)
        if mask is None:
            return None
        mask = _pad(mask.to(device), max(slots, mask.shape[1]))[:, :slots]
        self.visible = seen & (mask != 0)[:, None]
        # A padding token sees itself, so no row is all masked (NaN).
        self.visible = self.visible | (torch.arange(slots, device = device) == new[:, None])
        return mask.index_select(1, new)

    def __getitem__(self, index):
        layer = self.cache.layers[index]
        if self.fresh:
            return None
        return layer.conv_states[0], layer.recurrent_states[0]

    def __setitem__(self, index, state):
        layer = self.cache.layers[index]
        if len(state) == 3:
            self.append(index, *state)
            return
        window, recurrent = state
        if self.fresh:
            layer.update_conv_state(window, conv_kernel_size = window.shape[-1])
            layer.cumulative_length_linear.fill_(self.tokens)
        else:
            layer.conv_states[0].copy_(window)
            layer.increase_count(0)
            if self.tokens > 1:
                layer.cumulative_length_linear.add_(self.tokens - 1)
        layer.update_recurrent_state(recurrent)

    def append(self, index, k, v, index_keys):
        """Writes the new rows and returns every slot of (k, v, index_keys)."""
        both = torch.cat([v, index_keys.to(v.dtype)], dim = -1)
        keys, both = self.cache.layers[index].update(k.unsqueeze(1), both.unsqueeze(1))
        both = both[:, 0]
        return keys[:, 0], both[..., : v.shape[-1]], both[..., v.shape[-1] :]
