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

import contextlib

import pytest
import torch
from torch import nn

from unsloth.kernels import gguf_reference as ref
from unsloth.models import _block_compile as bc
from unsloth.models import gguf_packed as gp


def _linear(name, rows, cols):
    t = ref.GGML_TYPE_IDS[name]
    packed = torch.zeros(rows, ref.row_bytes(t, cols), dtype = torch.uint8)
    return gp.UnslothGGUFLinear.from_packed(packed, t, cols, rows, compute_dtype = torch.bfloat16)


class _MLP(nn.Module):
    # A model's own class: a bare nn.Module container keeps its tensors' shapes static whatever the config says.
    pass


class _Layer(nn.Module):
    def __init__(
        self,
        up,
        down,
        int8 = (True, True),
    ):
        super().__init__()
        self.mlp = _MLP()
        self.mlp.up = _linear(up, 512, 256)
        self.mlp.down = _linear(down, 256, 512)
        for m, ok in zip((self.mlp.up, self.mlp.down), int8):
            m.__dict__["_unsloth_gguf_int8_ok"] = ok
        # What choose_shared_graph leaves on a compiled layer that keeps per-type graphs.
        self.__dict__["_unsloth_gguf_shared_graph"] = False

    def forward(self, x):
        # Reads the packed blocks as a traced block does (the LoRA kernels take them as `W`).
        return x + self.mlp.down._parameters["weight_packed"].float().mean()


@pytest.fixture(autouse = True)
def _shared_graph_flag(monkeypatch):
    monkeypatch.setattr(gp, "SHARED_GRAPH_ACTIVE", [False])
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _frames(layers):
    counter = torch._dynamo.testing.CompileCounter()

    # A module call, as the block compile runs it: the layer is an unspecialized module, its blocks graph inputs.
    block = torch.compile(lambda layer, x: layer(x), backend = counter, dynamic = None)
    x = torch.ones(4)
    for layer in layers:
        with bc._gguf_dynamic_params(layer):
            block(layer, x)
    return counter.frame_count


def test_int8_layers_of_two_widths_compile_once():
    layers = nn.ModuleList([_Layer("Q4_K", "Q4_K"), _Layer("Q4_K", "Q6_K"), _Layer("Q4_K", "Q4_K")])
    gp._mark_int8_layer_dims(layers)
    assert all(gp.int8_layer_dynamic(layer) for layer in layers)
    assert _frames(layers) == 1


def test_packed_path_keeps_static_widths():
    layers = nn.ModuleList([_Layer("Q4_K", "Q4_K"), _Layer("Q4_K", "Q6_K")])
    gp._mark_int8_layer_dims(layers)
    # int8 turned off (inference switch, drop_gguf_int8_codes): parameter guards are static again.
    for layer in layers:
        for m in (layer.mlp.up, layer.mlp.down):
            m.__dict__.pop("_unsloth_gguf_int8_ok")
    for layer in layers:
        assert not gp.int8_layer_dynamic(layer)
        assert isinstance(bc._gguf_dynamic_params(layer), contextlib.nullcontext)
    assert _frames(layers) == 2


def test_one_width_and_partial_int8_are_left_alone():
    same = nn.ModuleList([_Layer("Q8_0", "Q8_0"), _Layer("Q8_0", "Q8_0")])
    gp._mark_int8_layer_dims(same)
    assert not any(gp.int8_layer_dynamic(layer) for layer in same)
    # A Linear left on the packed path reads its ggml type: that layer keeps per-type graphs.
    mixed = nn.ModuleList([_Layer("Q4_K", "Q4_K"), _Layer("Q4_K", "Q6_K", int8 = (True, False))])
    gp._mark_int8_layer_dims(mixed)
    assert gp.int8_layer_dynamic(mixed[0])
    assert not gp.int8_layer_dynamic(mixed[1])
    assert isinstance(bc._gguf_dynamic_params(mixed[1]), contextlib.nullcontext)


def test_layers_of_other_real_shapes_are_left_alone():
    layers = nn.ModuleList([_Layer("Q4_K", "Q4_K"), _Layer("Q4_K", "Q6_K")])
    layers[1].mlp.down = _linear("Q6_K", 128, 512)
    layers[1].mlp.down.__dict__["_unsloth_gguf_int8_ok"] = True
    gp._mark_int8_layer_dims(layers)
    assert not any(gp.int8_layer_dynamic(layer) for layer in layers)
    assert _frames(layers) == 2


def test_shared_graph_layers_are_not_marked():
    layers = nn.ModuleList([_Layer("Q4_K", "Q4_K"), _Layer("Q4_K", "Q6_K")])
    for layer in layers:
        layer.__dict__["_unsloth_gguf_shared_graph"] = True
    gp._mark_int8_layer_dims(layers)
    assert not any("_unsloth_gguf_int8_linears" in layer.__dict__ for layer in layers)


def test_replaced_linears_are_released():
    # Densify replaces each packed Linear: the layer's record must not keep the old ones (blocks, int8 codes) alive.
    import gc
    import weakref

    layers = nn.ModuleList([_Layer("Q4_K", "Q4_K"), _Layer("Q4_K", "Q6_K")])
    gp._mark_int8_layer_dims(layers)
    old = [weakref.ref(layer.mlp.down) for layer in layers]
    for layer in layers:
        layer.mlp.down = nn.Linear(512, 256)
    gc.collect()
    assert all(ref() is None for ref in old)
    assert not any(gp.int8_layer_dynamic(layer) for layer in layers)


def test_block_compile_marks_layers_int8_prepared_first():
    # Adapter loads prepare int8 before the block compile decides shared graphs: it marks them then.
    layers = nn.ModuleList([_Layer("Q4_K", "Q4_K"), _Layer("Q4_K", "Q6_K")])
    for layer in layers:
        layer.__dict__.pop("_unsloth_gguf_shared_graph")
    gp._mark_int8_layer_dims(layers)
    assert not any(gp.int8_layer_dynamic(layer) for layer in layers)
    bc._choose_gguf_shared_graph(list(layers), {_Layer: {bc._layer_kind(layers[0])}})
    assert all(layer.__dict__.get("_unsloth_gguf_shared_graph") is False for layer in layers)
    assert all(gp.int8_layer_dynamic(layer) for layer in layers)
    assert _frames(layers) == 1


def test_missing_packed_weight_leaves_class_alone():
    layers = nn.ModuleList([_Layer("Q4_K", "Q4_K"), _Layer("Q4_K", "Q6_K")])
    layers[1].mlp.up._parameters["weight_packed"] = None
    gp._mark_int8_layer_dims(layers)
    assert not any(gp.int8_layer_dynamic(layer) for layer in layers)
