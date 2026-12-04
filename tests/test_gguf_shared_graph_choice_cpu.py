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
    # UNSLOTH_GGUF_KERNELS=reference: no Linear can share, so neither claim it nor relax the parameter guards.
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


def _fake_ops(types = None):
    import types as _types
    return _types.SimpleNamespace(
        dequantize = None, linear = None, linear_backward_input = None, types = types
    )


def test_cpu_linears_never_claim_a_shared_graph_even_with_the_ops(monkeypatch):
    # The shared ops run on CUDA only (_shared_graph_args): CPU Linears compile per mix whatever the zoo offers.
    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", "on")
    monkeypatch.setattr(gp, "_SHARED_OPS", [_fake_ops()])
    layers = [_Layer(pair) for pair in [(a, b) for a in _NAMES for b in _NAMES][:5]]
    assert gp.choose_shared_graph(layers, 32) == (5, False)
    assert not any(layer._unsloth_gguf_shared_graph for layer in layers)


def test_only_layers_whose_linears_all_share_relax_their_guards(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", "on")
    supported = frozenset(ref.GGML_TYPE_IDS[n] for n in ("Q4_K", "Q5_K", "Q6_K", "Q8_0"))
    monkeypatch.setattr(gp, "_SHARED_OPS", [_fake_ops(supported)])
    monkeypatch.setattr(gp, "_gguf_route", lambda packed: False)
    with FakeTensorMode(allow_non_fake_inputs = True):
        layers = [_Layer(mix) for mix in [("Q4_K", "Q6_K"), ("Q5_K", "Q8_0"), ("Q4_K", "IQ4_XS")]]
        for layer in layers:
            for m in (layer.mlp.up, layer.mlp.down):
                m._parameters["weight_packed"] = torch.nn.Parameter(
                    torch.empty_like(m._parameters["weight_packed"], device = "cuda"),
                    requires_grad = False,
                )
        mixes, chosen = gp.choose_shared_graph(layers, 32)
    assert (mixes, chosen) == (3, True)
    assert [layer._unsloth_gguf_shared_graph for layer in layers] == [True, True, False]
    # The Q4_K Linear of the per-type layer stays per-type too: no shared ops in a layer that compiles per mix.
    assert [m._unsloth_gguf_shared for m in (layers[2].mlp.up, layers[2].mlp.down)] == [
        False,
        False,
    ]
    assert layers[0].mlp.up._unsloth_gguf_shared is True


def test_permuted_linear_needs_the_symbolic_ops(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", "on")
    monkeypatch.setattr(gp, "_SHARED_OPS", [_fake_ops()])
    monkeypatch.setattr(gp, "_gguf_route", lambda packed: False)
    monkeypatch.setattr(gp._dequant_cache, "GGUF_OPS_SYMBOLIC", False)
    with FakeTensorMode(allow_non_fake_inputs = True):
        layers = [_Layer(mix) for mix in [("Q4_K", "Q6_K"), ("Q5_K", "Q8_0")]]
        for layer in layers:
            for m in (layer.mlp.up, layer.mlp.down):
                m._parameters["weight_packed"] = torch.nn.Parameter(
                    torch.empty_like(m._parameters["weight_packed"], device = "cuda"),
                    requires_grad = False,
                )
        layers[1].mlp.down._set_input_permutation(torch.arange(512))
        gp.choose_shared_graph(layers, 32)
    # _shared_graph_args refuses a permuted Linear without the SymInt ops, so that layer keeps per-type graphs.
    assert [layer._unsloth_gguf_shared_graph for layer in layers] == [True, False]
