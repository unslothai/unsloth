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


@pytest.fixture(autouse = True)
def _shared_graph_flag(monkeypatch):
    # _set_type_tag flips the process-wide flag the neighbouring compile tests read.
    monkeypatch.setattr(gp, "SHARED_GRAPH_ACTIVE", [False])


def _to_fake_cuda(layers):
    for layer in layers:
        for m in (layer.mlp.up, layer.mlp.down):
            m._parameters["weight_packed"] = torch.nn.Parameter(
                torch.empty_like(m._parameters["weight_packed"], device = "cuda"),
                requires_grad = False,
            )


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


def test_layers_with_a_sharing_linear_share_and_the_rest_stay_per_type(monkeypatch):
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
    # The IQ4_XS Linear keeps its per-type path; it does not veto its Q4_K sibling.
    assert [layer._unsloth_gguf_shared_graph for layer in layers] == [True, True, True]
    assert [m._unsloth_gguf_shared for m in (layers[2].mlp.up, layers[2].mlp.down)] == [True, False]
    assert layers[0].mlp.up._unsloth_gguf_shared is True


def test_a_fixed_fallback_projection_keeps_its_siblings_on_one_graph(monkeypatch):
    # Every block's down projection is one unsupported type; the varying up projections still share.
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", "on")
    supported = frozenset(ref.GGML_TYPE_IDS[n] for n in ("Q4_K", "Q5_K", "Q6_K", "Q8_0"))
    monkeypatch.setattr(gp, "_SHARED_OPS", [_fake_ops(supported)])
    monkeypatch.setattr(gp, "_gguf_route", lambda packed: False)
    with FakeTensorMode(allow_non_fake_inputs = True):
        layers = [_Layer((up, "IQ4_XS")) for up in ("Q4_K", "Q5_K", "Q6_K", "Q8_0")]
        _to_fake_cuda(layers)
        assert gp.choose_shared_graph(layers, 32) == (4, True)
    assert all(layer._unsloth_gguf_shared_graph for layer in layers)
    assert [(l.mlp.up._unsloth_gguf_shared, l.mlp.down._unsloth_gguf_shared) for l in layers] == [
        (True, False)
    ] * 4


def test_a_linear_built_on_cpu_shares_once_moved_to_cuda(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(gp, "_SHARED_GRAPH_MODE", "on")
    monkeypatch.setattr(gp, "_SHARED_OPS", [_fake_ops()])
    monkeypatch.setattr(gp, "_gguf_route", lambda packed: False)
    # Built on real CPU tensors: a FakeTensor parameter makes Module._apply swap it in place, which fails when the
    # mode's converter memo holds a weakref to it (the first tensor a process converts), so the test depended on what ran before it.
    linear = _linear("Q4_K", 512, 256)
    assert linear._unsloth_gguf_shared is False
    with FakeTensorMode(allow_non_fake_inputs = True):
        # Module._apply with a fake CUDA copy: CPU-only torch refuses .to("cuda") even on fake tensors.
        linear._apply(lambda t: torch.empty_like(t, device = "cuda"))
        assert linear.weight_packed.is_cuda
        assert linear._unsloth_gguf_shared is True and linear._ggml_tag.is_cuda
        assert gp._shared_graph_args(linear) is not None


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
    # _shared_graph_args refuses a permuted Linear without the SymInt ops: it keeps its per-type path.
    assert [layer._unsloth_gguf_shared_graph for layer in layers] == [True, True]
    assert (
        layers[1].mlp.down._unsloth_gguf_shared is False
        and layers[1].mlp.up._unsloth_gguf_shared is True
    )
