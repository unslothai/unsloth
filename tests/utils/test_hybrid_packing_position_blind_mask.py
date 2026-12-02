# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""UNSLOTH_EXPERIMENTAL_HYBRID_PACKING=1 must refuse a hybrid whose attention mask ignores
position_ids: Bamba / FalconH1 / Zamba2 on transformers < 5.2 build it in `_update_causal_mask`,
so a packed row with no attention_mask attends across documents in the attention layers."""

from unsloth import FastLanguageModel  # noqa: F401  (Unsloth before transformers)
import unsloth.utils.packing as packing_module
from unsloth.utils.packing import patch_hybrid_linear_attention_varlen

from types import SimpleNamespace

import pytest
import torch
import transformers
from packaging.version import Version


def _fused():
    def mamba2_split_conv1d_scan_combined(
        *args,
        seq_idx = None,
        **kwargs,
    ):
        return args[0] if args else None

    return mamba2_split_conv1d_scan_combined


class _FakeMamba2Mixer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1d = torch.nn.Conv1d(4, 4, 3, groups = 4)
        self.A_log = torch.nn.Parameter(torch.zeros(4))
        self.dt_bias = torch.nn.Parameter(torch.zeros(4))
        self.mamba2_split_conv1d_scan_combined = _fused()

    def forward(self, hidden_states, **kwargs):
        return self.mamba2_split_conv1d_scan_combined(hidden_states, **kwargs)


class _FakeHybridAttention(torch.nn.Module):
    def forward(
        self,
        hidden_states,
        attention_mask = None,
    ):
        return hidden_states


class _LegacyMaskDecoder(torch.nn.Module):
    """transformers < 5.2 Bamba-style decoder: the mask builder takes no position_ids."""

    def __init__(self, with_attention = True):
        super().__init__()
        self.mixer = _FakeMamba2Mixer()
        self.attn = _FakeHybridAttention() if with_attention else None

    def _update_causal_mask(
        self, attention_mask, input_tensor, cache_position, past_key_values, output_attentions
    ):
        return None

    def forward(
        self,
        input_ids = None,
        position_ids = None,
        **kwargs,
    ):
        mask = self._update_causal_mask(None, input_ids, None, None, False)
        hidden = self.mixer(input_ids.float(), **kwargs)
        return hidden if self.attn is None else self.attn(hidden, attention_mask = mask)


class _PositionAwareDecoder(_LegacyMaskDecoder):
    """transformers >= 5.2 style: the mask builder sees position_ids (per-document mask)."""

    def _update_causal_mask(
        self,
        attention_mask,
        input_tensor,
        cache_position,
        past_key_values,
        position_ids = None,
    ):
        return None


class _FakeHybridModel(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.config = SimpleNamespace()
        self.model = decoder

    def forward(
        self,
        input_ids = None,
        packed_seq_lengths = None,
        use_cache = None,
        **kwargs,
    ):
        return self.model(input_ids = input_ids, **kwargs)


@pytest.fixture(autouse = True)
def _opt_in(monkeypatch):
    monkeypatch.setenv("UNSLOTH_EXPERIMENTAL_HYBRID_PACKING", "1")
    packing_module._HYBRID_WARNED.clear()
    yield
    packing_module._HYBRID_WARNED.clear()


def test_opt_in_refuses_legacy_mask_with_attention_layers():
    model = _FakeHybridModel(_LegacyMaskDecoder(with_attention = True))
    assert patch_hybrid_linear_attention_varlen(model) is False
    assert not getattr(model, "_unsloth_varlen_forward_wrapped", False)
    assert not getattr(model.model.mixer, "_unsloth_varlen_wrapped", False)
    reasons = " ".join(packing_module._HYBRID_WARNED)
    assert "_LegacyMaskDecoder" in reasons and "position_ids" in reasons


def test_opt_in_keeps_legacy_mask_without_attention_layers():
    # Mixer-only stacks never read the mask: seq_idx alone keeps the documents apart.
    model = _FakeHybridModel(_LegacyMaskDecoder(with_attention = False))
    assert patch_hybrid_linear_attention_varlen(model) is True


def test_opt_in_keeps_position_aware_mask():
    model = _FakeHybridModel(_PositionAwareDecoder(with_attention = True))
    assert patch_hybrid_linear_attention_varlen(model) is True


def test_real_bamba_mask_builder_detected_by_version():
    config = transformers.BambaConfig(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        attn_layer_indices = [1],
        mamba_n_heads = 2,
        mamba_d_head = 64,
        mamba_d_state = 16,
        mamba_chunk_size = 16,
        mamba_n_groups = 1,
    )
    model = transformers.BambaForCausalLM(config)
    legacy = Version(transformers.__version__).release < (5, 2)
    assert packing_module._position_blind_mask_builder(model) == ("BambaModel" if legacy else None)
    no_attention = transformers.BambaConfig(**{**config.to_dict(), "attn_layer_indices": []})
    assert (
        packing_module._position_blind_mask_builder(transformers.BambaForCausalLM(no_attention))
        is None
    )
