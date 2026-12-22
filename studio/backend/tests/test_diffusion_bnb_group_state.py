# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Group offload keeps a bitsandbytes 4-bit weight's scales on the card.

Ideogram 4 nf4 has 4-bit layers outside its blocks. Their group has no stream, so diffusers offloads it with
``module.to("cpu")``, which also moves the scales, and onloads ``.data`` alone."""

import pytest

torch = pytest.importorskip("torch")
go = pytest.importorskip("diffusers.hooks.group_offloading")
bnb = pytest.importorskip("bitsandbytes")

from core.inference import diffusion_memory as dm  # noqa: E402


class _State:
    """Stands in for ``QuantState``: records where the scales were sent last."""

    def __init__(self):
        self.device = "cuda"

    def to(self, device):
        self.device = torch.device(device).type


def _linear4bit():
    if not hasattr(getattr(bnb, "nn", None), "Params4bit"):
        pytest.skip("bitsandbytes is stubbed here")
    linear = torch.nn.Linear(4, 4, bias = False)
    linear.weight = bnb.nn.Params4bit(
        torch.zeros(8, 1, dtype = torch.uint8),
        requires_grad = False,
        quant_state = _State(),
        bnb_quantized = True,
    )
    return linear


def _group(**kwargs):
    linear = _linear4bit()
    group = go.ModuleGroup(
        modules = [linear],
        offload_device = torch.device("cpu"),
        onload_device = torch.device("cuda"),
        offload_leader = linear,
        onload_leader = linear,
        **kwargs,
    )
    return linear, group


def test_an_offload_without_a_stream_leaves_the_4bit_scales_on_the_card():
    dm.install_group_offload_buffer_restore()
    linear, group = _group()
    group._offload_to_memory()
    assert linear.weight.data.device.type == "cpu"
    assert linear.weight.quant_state.device == "cuda"


def test_the_group_parameters_of_a_model_are_covered_too():
    dm.install_group_offload_buffer_restore()
    weight = _linear4bit().weight
    weight.quant_state.to("cpu")
    leader = torch.nn.Identity()
    group = go.ModuleGroup(
        modules = [],
        offload_device = torch.device("cpu"),
        onload_device = torch.device("cuda"),
        offload_leader = leader,
        onload_leader = leader,
        parameters = [weight],
    )
    group._offload_to_memory()
    assert weight.quant_state.device == "cuda"
