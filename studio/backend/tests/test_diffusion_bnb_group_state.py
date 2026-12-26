# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Group offload moves 4-bit scales via module.to but onloads only .data; keep scales on the card."""

import types

import pytest

torch = pytest.importorskip("torch")
go = pytest.importorskip("diffusers.hooks.group_offloading")
bnb = pytest.importorskip("bitsandbytes")

from core.inference import diffusion_memory as dm  # noqa: E402


class _State:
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


def _plan(policy, backend = "cuda"):
    return dm.MemoryPlan(
        requested_mode = "auto",
        offload_policy = policy,
        vae_tiling = True,
        vae_slicing = True,
        device_memory = dm.DeviceMemory(backend, backend, "discrete_vram", 11600, 12288),
        estimates = {},
    )


def _tower(quantized = True):
    return _linear4bit() if quantized else torch.nn.Linear(4, 4)


@pytest.mark.parametrize(
    "case, streamed",
    [
        ("4bit", True),
        ("dense", False),
        ("one_tower", False),
        ("group", False),
        ("xpu", False),
        ("off", False),
    ],
)
def test_two_4bit_towers_stream_instead_of_whole_module_offload(case, streamed, monkeypatch):
    if case == "off":
        monkeypatch.setenv(dm.TWO_TOWER_STREAM_ENV, "0")
    pipe = types.SimpleNamespace(transformer = _tower(case != "dense"))
    if case != "one_tower":
        pipe.unconditional_transformer = _tower(case != "dense")
    plan = _plan("group" if case == "group" else "model", "xpu" if case == "xpu" else "cuda")
    got = dm.stream_two_tower_plan(pipe, plan)
    assert (got is not plan) == streamed
    if streamed:
        assert got.offload_policy == "group" and got.stream_text_encoders and got.stream_transformer
        assert got.vae_tiling and "two 4-bit denoisers" in got.reasons[-1]
