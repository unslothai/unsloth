# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Balanced and Low VRAM kept LTX-2.5's text connectors on the card, so a card on which Automatic loads was refused."""

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import core.inference.video as V  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference import host_pinning  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_video_backend import (  # noqa: E402, F401 - fixtures by name
    _assume_the_restricted_load_is_available,
    _FakePipe,
    _FakePipeline,
    _pin_video_fetch_to_the_named_repo,
    _roomy_host_ram,
    fake_runtime,
)


def _linear(mib):
    """The size of a layer without its memory."""
    layer = torch.nn.Linear(1, 1, bias = False)
    weight = torch.zeros((), dtype = torch.bfloat16).expand(1024, mib * 512)
    layer.weight = torch.nn.Parameter(weight, requires_grad = False)
    return layer


class LTX2TextConnectors(torch.nn.Module):
    def __init__(self, mib):
        super().__init__()
        self.layers = torch.nn.ModuleList([_linear(50) for _ in range(mib // 50)])


class Gemma3(torch.nn.Module):
    def __init__(self, mib):
        super().__init__()
        self.layers = torch.nn.ModuleList([_linear(100) for _ in range(mib // 100)])


def _components():
    dit = torch.nn.Module()
    dit.transformer_blocks = torch.nn.ModuleList([_linear(498) for _ in range(48)])
    return {
        "transformer": dit,
        "connectors": LTX2TextConnectors(6050),
        "vae": _linear(776),
        "vocoder": _linear(246),
    }


def _card(free_mib, total_mib):
    return dm.DeviceMemory("cuda", "cuda", "discrete_vram", free_mib, total_mib)


CARDS = {8: _card(7488, 8188), 10: _card(9540, 10240), 16: _card(15676, 16376)}


@pytest.fixture(autouse = True)
def _discrete(monkeypatch):
    for env in (dm.GROUP_RUN_ONCE_COMPANIONS_ENV, dm.STREAM_RUN_ONCE_COMPANIONS_ENV):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(host_pinning, "device_is_integrated", lambda device = None: False)


@pytest.fixture
def components():
    return _components()


@pytest.fixture
def load(components, fake_runtime, monkeypatch):  # noqa: F811
    """load_pipeline on a card of this size: the plan that reaches the placement, or its refusal."""
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SDPA_PIN", "0")
    fake = {name: sys.modules[name] for name in ("torch", "diffusers")}

    def sized(function):
        """Sizes are read off real tensors, the rest of the load runs on the stand-in torch."""

        def call(*args, **kwargs):
            with monkeypatch.context() as patch:
                patch.setitem(sys.modules, "torch", torch)
                patch.delitem(sys.modules, "diffusers")
                return function(*args, **kwargs)

        return call

    for name in ("_video_offload_vram_floor_mib", "refine_memory_plan_for_components"):
        monkeypatch.setattr(V, name, sized(getattr(V, name)))
    pipe = _FakePipe()
    pipe.components = components
    pipe.transformer = pipe.components["transformer"]
    monkeypatch.setattr(_FakePipeline, "from_pretrained", classmethod(lambda cls, *a, **k: pipe))
    placed = []

    def place(pipe, plan, **_kwargs):
        """What the real placement leaves hooked with too little RAM to pin the connectors."""
        placed.append(plan)
        streamed = ["transformer"]
        if dm.streams_companions_unpinned(plan):
            streamed.append("connectors")
        if plan.stream_text_encoders and "text_encoder" in pipe.components:
            streamed.append("text_encoder")
        for name in streamed:
            hooks = types.SimpleNamespace(hooks = {"group_offloading": object()})
            object.__setattr__(pipe.components[name], "_diffusers_hook", hooks)
        return plan.offload_policy, plan.vae_tiling

    monkeypatch.setattr(V, "apply_memory_plan", place)

    def run(card, mode):
        backend = V.VideoBackend()
        target = DiffusionDeviceTarget(
            device = "cuda",
            dtype = fake["torch"].bfloat16,
            backend = "cuda",
            vendor = "nvidia",
            supports_model_cpu_offload = True,
            supports_default_torch_compile = False,
            supports_pinned_transfer = True,
        )
        monkeypatch.setattr(backend, "_device_target", lambda *a, **k: target)
        monkeypatch.setattr(V, "settled_snapshot_device_memory", lambda _t: card)
        backend.load_pipeline(
            "Lightricks/LTX-2.5-Diffusers",
            model_kind = "pipeline",
            memory_mode = mode,
            transformer_quant = "none",
        )
        return placed[-1]

    yield run
    from core.inference.video_ltx25_stg_gates import processor_class

    processor_class.cache_clear()


@pytest.mark.parametrize("card", [8, 10])
@pytest.mark.parametrize("mode", ["balanced", "low_vram"])
def test_a_card_on_which_automatic_loads_loads_in_every_memory_mode(load, card, mode):
    plan = load(CARDS[card], mode)
    assert plan.offload_policy == dm.OFFLOAD_GROUP
    assert dm.streams_companions_unpinned(plan)
    assert "text connectors" in plan.reasons[-1]


@pytest.mark.parametrize("card", [8, 10])
def test_balanced_streams_the_encoder_of_ltx_2_as_well(load, components, card):
    """LTX-2 and 2.3 hold their encoder in the pipeline: neither move is enough alone."""
    components["text_encoder"] = Gemma3(12000)
    plan = load(CARDS[card], "balanced")
    assert plan.offload_policy == dm.OFFLOAD_GROUP
    assert plan.stream_text_encoders and dm.streams_companions_unpinned(plan)


def test_automatic_streams_on_the_same_card(load):
    assert load(CARDS[8], "auto").offload_policy == dm.OFFLOAD_STREAMING


@pytest.mark.parametrize("mode", ["balanced", "low_vram"])
def test_a_load_that_fits_keeps_its_placement(load, mode):
    plan = load(CARDS[16], mode)
    assert plan.offload_policy == dm.OFFLOAD_GROUP
    assert not dm.streams_companions_unpinned(plan)


def test_a_card_too_small_for_automatic_is_still_refused(load):
    with pytest.raises(RuntimeError, match = "needs about"):
        load(_card(4000, 4096), "low_vram")


def _plan(**changes):
    plan = dm.plan_diffusion_memory(
        target = types.SimpleNamespace(device = "cuda", supports_model_cpu_offload = True),
        device_memory = CARDS[8],
        model_dense_mib = 32000,
        runtime_headroom_mib = 4096,
        companion_dense_mib = 8000,
        requested_mode = "low_vram",
    )
    assert plan.offload_policy == dm.OFFLOAD_GROUP
    for name, value in changes.items():
        object.__setattr__(plan, name, value)
    return plan


@pytest.mark.parametrize(
    "why", ["another policy", "two cards", "integrated", "switched off", "no connectors"]
)
def test_the_refusal_stands_where_streaming_does_not_apply(components, monkeypatch, why):
    changes = {}
    if why == "another policy":
        changes = {"offload_policy": dm.OFFLOAD_MODEL}
    elif why == "two cards":
        changes = {"secondary_ordinal": 1}
    elif why == "integrated":
        monkeypatch.setattr(host_pinning, "device_is_integrated", lambda device = None: True)
    elif why == "switched off":
        monkeypatch.setenv(dm.GROUP_RUN_ONCE_COMPANIONS_ENV, "0")
    else:
        del components["connectors"]
    plan = _plan(**changes)
    pipe = types.SimpleNamespace(components = components, transformer = components["transformer"])
    assert V._stream_companions_plan(pipe, plan, "cuda:0", lambda floor: None) is plan
