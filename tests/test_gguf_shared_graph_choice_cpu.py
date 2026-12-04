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

"""The shared-graph choice on CPU: it may claim one graph only where some Linear can run the shared ops."""

import contextlib

import pytest
import torch
from torch import nn

from unsloth.kernels import gguf_reference as ref
from unsloth.models import _block_compile as bc
from unsloth.models import gguf_packed as gp

_NAMES = ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_XS")


def _linear(name, rows, cols):
    t = ref.GGML_TYPE_IDS[name]
    packed = torch.zeros(rows, ref.row_bytes(t, cols), dtype = torch.uint8)
    return gp.UnslothGGUFLinear.from_packed(packed, t, cols, rows, compute_dtype = torch.bfloat16)


class _Layer(nn.Module):
    def __init__(self, mix):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.up = _linear(mix[0], 512, 256)
        self.mlp.down = _linear(mix[1], 256, 512)


@pytest.mark.parametrize("mode", ["auto", "on"])
def test_no_shared_graph_claim_without_the_shared_ops(mode, monkeypatch):
    # UNSLOTH_GGUF_KERNELS=reference (or a zoo without the ops): no Linear can share, so Dynamo still compiles one
    # graph per mix. Neither report sharing nor relax the parameter shape guards.
    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", mode)
    monkeypatch.setattr(gp, "_SHARED_OPS", [None])
    pairs = [(a, b) for a in _NAMES for b in _NAMES][:5]
    layers = [_Layer(pair) for pair in pairs]
    mixes, chosen = gp.choose_shared_graph(layers, 32)
    assert (mixes, chosen) == (5, False)
    for layer in layers:
        assert layer._unsloth_gguf_shared_graph is False
        assert gp._shared_graph_args(layer.mlp.up) is None
        assert isinstance(bc._gguf_dynamic_params(layer), contextlib.nullcontext)
