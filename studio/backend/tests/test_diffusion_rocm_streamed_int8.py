# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import mmap
import os
import sys

import pytest

from core.inference import diffusion_memory as dm

from .test_diffusion_rocm_discrete_lora_int8 import (
    KLEIN,
    KLEIN_BASE,
    KREA,
    LORA,
    RX9060XT,
    RX9070,
    ZIMAGE,
    fake_runtime,  # noqa: F401 - used by load
    load,  # noqa: F401
)

RX9070GRE = ("gfx1201", 12_272)
RX9060XT_8GB = ("gfx1200", 8_176)
RX7800XT = ("gfx1101", 16_368)
RX7700XT = ("gfx1101", 12_272)


def _pc(
    monkeypatch,
    available,
    total = 31_415,
):
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: total)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: available)
    monkeypatch.setattr(dm, "_pin_available_mib", lambda mib: mib)
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)
    monkeypatch.setattr(dm, "_is_wsl2_nvidia", lambda: False)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a: True)
    monkeypatch.setattr(dm.sys, "platform", "linux")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_GROUP_OFFLOAD_PIN", raising = False)


@pytest.fixture(autouse = True)
def pc_with_32_gb(monkeypatch):
    _pc(monkeypatch, available = 26_000)


@pytest.mark.parametrize("loras", [None, LORA])
@pytest.mark.parametrize("asked", [None, "int8"])
@pytest.mark.parametrize("card", [RX9060XT, RX9070])
def test_krea_streams_int8_with_int8_products(load, card, asked, loras):  # noqa: F811
    status, build, attached = load(KREA, card, loras, transformer_quant = asked)
    assert status["transformer_quant"] == "int8"
    assert build == [True]
    assert attached == ([0] if loras else [])
    assert status["speed_mode"] == "default"
    assert (status["resolved"]["transformer_quant"]["source"] == "auto") is (asked is None)


@pytest.mark.parametrize("card", [RX9060XT_8GB, RX7800XT])
def test_whole_module_offload_or_another_chip_keeps_16_bits(load, card):  # noqa: F811
    status, build, _ = load(KREA, card)
    assert (status["transformer_quant"], build) == (None, [])


@pytest.mark.parametrize(
    "total_mib, streams", [(6_128, False), (8_176, True), (12_272, True), (16_304, True)]
)
def test_int8_streams_from_7_gib_of_card_memory(monkeypatch, total_mib, streams):
    from types import SimpleNamespace

    from core.inference import diffusion_rocm_discrete as rd

    monkeypatch.setattr(rd, "_card_discrete", lambda _target: True)
    monkeypatch.setattr(rd, "rocm_discrete_int8_family", lambda *_a: True)
    memory = dm.DeviceMemory("rocm", "cuda", "discrete_vram", total_mib - 70, total_mib)
    target = SimpleNamespace(device = "cuda", backend = "rocm", vendor = "amd", ordinal = 0)
    plan = SimpleNamespace(device_memory = memory, offload_policy = "group")
    assert rd.rocm_discrete_streams_int8("krea-2", target, plan) is streams


def _loaded_pipe(monkeypatch, transformer_mib):
    from core.inference import diffusion as d

    seen = []

    def refine(
        pipe,
        plan,
        *,
        headroom_mib = 0,
        sizes_mib = None,
    ):
        size = (sizes_mib or {}).get("transformer", transformer_mib)
        budget = int(plan.estimates.get("safe_device_budget_mib") or 0)
        streams = plan.offload_policy == "model" and 0 < budget < size
        seen.append((plan.offload_policy, sizes_mib, streams))
        return d.replace(plan, offload_policy = "streaming") if streams else plan

    monkeypatch.setattr(d, "refine_memory_plan_for_components", refine)
    for name in ("_apply_streaming_offload", "_apply_group_offload"):
        monkeypatch.setattr(dm, name, lambda *a, **k: True)
    return seen


@pytest.mark.parametrize("asked", [None, "int8"])
def test_whole_module_offload_that_lands_as_streaming_takes_int8(load, monkeypatch, asked):  # noqa: F811
    seen = _loaded_pipe(monkeypatch, 24_454)
    status, build, _ = load(KREA, RX9060XT_8GB, transformer_quant = asked)
    assert (status["transformer_quant"], build) == ("int8", [True])
    assert status["offload_policy"] == "streaming"
    policy, sizes, streams = seen[0]
    assert (policy, streams) == ("model", True) and 11_000 < sizes["transformer"] < 14_000
    assert seen[1][0] == "streaming"


@pytest.mark.parametrize("asked", [None, "int8"])
@pytest.mark.parametrize(
    "repo, card", [(KLEIN, RX7700XT), (KLEIN_BASE, RX9070GRE), (ZIMAGE, RX9070GRE)]
)
def test_without_a_ready_file_nothing_builds_streamed_int8(load, monkeypatch, repo, card, asked):  # noqa: F811
    """Built at the load, INT8 made the first picture come later than 16 bits."""
    _loaded_pipe(monkeypatch, 11_740)
    status, build, _ = load(repo, card, transformer_quant = asked)
    assert status["transformer_quant"] == asked
    # Picked by hand: the weight-only build, as before.
    assert build == ([] if asked is None else [False])


@pytest.mark.parametrize("card", [RX9060XT_8GB, RX9070GRE])
@pytest.mark.parametrize("loras", [None, LORA])
@pytest.mark.parametrize("picked", [None, "int8"])
def test_the_ready_file_of_klein_streams_and_nothing_is_built(  # noqa: F811
    load, monkeypatch, card, loras, picked
):
    from core.inference import diffusion as d
    from core.inference import diffusion_denoiser_prequant as dp

    from . import test_diffusion_backend as tb

    read = []

    def seed(*_a, **kwargs):
        read.append(kwargs["scheme"])
        return {"transformer": tb._FakeDenoiser()}

    _loaded_pipe(monkeypatch, 10_584)
    monkeypatch.setattr(dp, "denoiser_prequant_pipe_kwargs", seed)
    monkeypatch.setattr(d, "_rocm_hosted_int8_route_reason", lambda *_a, **_k: "planned")
    status, build, attached = load(
        KLEIN, card, loras, _pipeline_prequant_planned = "int8", transformer_quant = picked
    )
    assert (read, build, status["transformer_quant"]) == (["int8"], [], "int8")
    assert status["offload_policy"] in ("streaming", "group")
    assert attached == ([0] if loras else [])
    # Uncompiled it is faster than 16 bits, so the first picture does not wait for the compile.
    assert status["resolved"]["speed_mode"]["value"] == "deferred"
    asked = load(KLEIN, card, loras, _pipeline_prequant_planned = "int8", speed_mode = "default")[0]
    assert (asked["transformer_quant"], asked["speed_mode"]) == ("int8", "default")
    read.pop()
    monkeypatch.setenv("UNSLOTH_ROCM_DISCRETE_STREAMED_INT8", "0")
    assert load(KLEIN, card, _pipeline_prequant_planned = "int8")[0]["transformer_quant"] is None
    assert len(read) == 1


@pytest.mark.parametrize(
    "repo, card, planned, nvidia, speed",
    [
        (KLEIN, RX9070GRE, "int8", False, "deferred"),  # the only load that this rule moves
        (KLEIN, RX9070GRE, "int8", True, "default"),
        (KLEIN, RX9060XT, "int8", False, "default"),  # whole on the card
        (KREA, RX9060XT, None, False, "default"),  # streamed INT8, built at the load
        (KLEIN, RX7700XT, None, False, "deferred"),  # 16 bits
        (ZIMAGE, RX9070GRE, None, False, "deferred"),
    ],
)
def test_only_the_streamed_ready_file_compiles_later(
    load,  # noqa: F811
    monkeypatch,
    repo,
    card,
    planned,
    nvidia,
    speed,
):
    from core.inference import diffusion as d
    from core.inference import diffusion_denoiser_prequant as dp

    from . import test_diffusion_backend as tb

    def seed(*_a, **_k):
        if nvidia:  # its torchao build, from here on
            monkeypatch.setattr(d, "dense_transformer_supported", lambda _target: True)
        return {"transformer": tb._FakeDenoiser()}

    if repo != KREA:
        _loaded_pipe(monkeypatch, 10_584)
    monkeypatch.setattr(dp, "denoiser_prequant_pipe_kwargs", seed)
    monkeypatch.setattr(d, "_rocm_hosted_int8_route_reason", lambda *_a, **_k: "planned")
    status = load(repo, card, _pipeline_prequant_planned = planned)[0]
    assert (status["transformer_quant"] == "int8") is (planned is not None or repo == KREA)
    assert status["resolved"]["speed_mode"]["value"] == speed


def test_only_klein_streams_its_ready_file(monkeypatch):
    from types import SimpleNamespace

    from core.inference import diffusion_rocm_discrete as rd

    monkeypatch.setattr(rd, "_card_discrete", lambda _target: True)
    monkeypatch.setattr(rd, "rocm_discrete_int8_family", lambda *_a: True)
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)
    memory = dm.DeviceMemory("rocm", "cuda", "discrete_vram", 12_202, 12_272)
    target = SimpleNamespace(device = "cuda", backend = "rocm", vendor = "amd", ordinal = 0)

    def placed(
        family,
        policy = "model",
        where = target,
    ):
        plan = dm.MemoryPlan("auto", policy, True, True, memory, {})
        out = rd.rocm_hosted_int8_placement(family, where, plan)
        return out and out.offload_policy

    assert [placed("flux.3-klein", p) for p in ("model", "group", "none")] == [
        "streaming",
        "group",
        "none",
    ]
    for family in ("z-image", "flux.3-klein-base", "krea-2", "qwen-image-2.1"):
        assert (placed(family), placed(family, "none")) == (None, "none"), family
    nvidia = SimpleNamespace(device = "cuda", backend = "cuda", vendor = "nvidia", ordinal = 0)
    assert placed("flux.3-klein", where = nvidia) is None
    # ROCm on Windows and WSL2 page-locks nothing, and nobody measured it there.
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: True)
    assert placed("flux.3-klein") is None
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)
    monkeypatch.setenv("UNSLOTH_ROCM_DISCRETE_STREAMED_INT8", "0")
    assert placed("flux.3-klein") is None


def test_the_landing_is_sized_with_the_int8_weights():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(1024, 1024, bias = False)

    class Denoiser(torch.nn.Module):
        _no_split_modules = ["Block"]
        _repeated_blocks = ["Block"]

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(Block() for _ in range(5))

    net = Denoiser()
    pipe = SimpleNamespace(transformer = net, components = {"transformer": net})
    memory = dm.DeviceMemory("rocm", "cuda", "discrete_vram", 8_106, 8_176)
    for budget, sizes, policy in (
        (15, None, "streaming"),
        (15, {"transformer": 10}, "model"),
        (8, {"transformer": 10}, "streaming"),
        (0, {"transformer": 10}, "model"),
        (8, {"vae": 10_000}, "streaming"),
    ):
        plan = dm.MemoryPlan(
            "auto", "model", True, True, memory, {"safe_device_budget_mib": budget}
        )
        assert (
            dm.refine_memory_plan_for_components(pipe, plan, sizes_mib = sizes).offload_policy
            == policy
        ), (budget, sizes)


@pytest.mark.parametrize(
    "name", ["UNSLOTH_ROCM_DISCRETE_STREAMED_INT8", "UNSLOTH_ROCM_DISCRETE_AUTO_INT8"]
)
def test_the_switches_keep_16_bits(load, monkeypatch, name):  # noqa: F811
    monkeypatch.setenv(name, "0")
    status, build, _ = load(KREA, RX9060XT)
    assert (status["transformer_quant"], build) == (None, [])


@pytest.mark.parametrize("card", [RX9060XT, RX9070GRE, RX9060XT_8GB])
@pytest.mark.parametrize(
    "total, available, int8",
    [
        (15_800, 12_500, False),
        (31_415, 15_000, False),
        (31_415, 17_000, False),
        (31_415, 27_000, True),
        (23_800, 20_000, True),
    ],
)
def test_auto_needs_the_ram_to_page_lock_int8(load, monkeypatch, card, total, available, int8):  # noqa: F811
    _loaded_pipe(monkeypatch, 24_454)
    _pc(monkeypatch, available, total)
    status, build, _ = load(KREA, card)
    assert (status["transformer_quant"], build) == (("int8", [True]) if int8 else (None, []))
    assert load(KREA, card, transformer_quant = "int8")[0]["transformer_quant"] == "int8"


def test_precision_off_and_low_vram_are_not_touched(load):  # noqa: F811
    status, build, _ = load(KREA, RX9060XT, transformer_quant = "none")
    assert (status["transformer_quant"], build) == (None, [])
    status, build, _ = load(KREA, RX9060XT, memory_mode = "low_vram")
    assert (status["transformer_quant"], build) == (None, [])


def test_other_models_keep_the_rule_that_int8_stays_on_the_card(load):  # noqa: F811
    status, build, _ = load(KLEIN, RX9070GRE)
    assert (status["transformer_quant"], build) == (None, [])


def _int8_model(layers = 6, width = 1024):
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_native_quant as nq

    model = torch.nn.Sequential(
        *(torch.nn.Linear(width, width, bias = False, dtype = torch.bfloat16) for _ in range(layers))
    )
    nq.apply_native_weight_quant(
        model, nq.NATIVE_INT8, filter_fn = lambda m, _n: hasattr(m, "weight"), act_int8 = True
    )
    return model


def test_int8_built_in_ram_is_page_locked_in_a_pc_with_32_gb(monkeypatch):
    _pc(monkeypatch, available = 12_240 + 4_712)
    assert dm._streamed_pin_plan(12_672, 4_128) == (False, True)
    assert dm._streamed_pin_plan(12_672, 4_128, reclaimable_mib = 12_500) == (True, True)
    assert dm._streamed_pin_plan(25_081, 4_128) == (False, True)


@pytest.mark.parametrize("available, total", [(2_000, 31_415), (500, 15_800)])
def test_ram_the_int8_weights_keep_is_not_given_to_the_encoders(monkeypatch, available, total):
    _pc(monkeypatch, available, total)
    assert dm._streamed_pin_plan(12_672, 4_128, reclaimable_mib = 12_500) == (False, False)


@pytest.mark.parametrize("built_in_ram", [True, False])
@pytest.mark.parametrize("place", ["_apply_group_offload", "_apply_streaming_offload"])
def test_both_streamed_placements_count_the_int8_built_in_ram(monkeypatch, place, built_in_ram):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers.hooks")
    from types import SimpleNamespace

    class Denoiser(torch.nn.Module):
        _no_split_modules = ["Sequential"]

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([_int8_model()])

    net = Denoiser()
    pipe = SimpleNamespace(transformer = net, components = {"transformer": net})
    if built_in_ram:
        dm.mark_host_int8(pipe)
    asked = []

    class Stop(BaseException):
        pass

    def plan(
        *_args,
        reclaimable_mib = 0,
        **_kwargs,
    ):
        asked.append(reclaimable_mib)
        raise Stop

    monkeypatch.setattr(dm, "_streamed_pin_plan", plan)
    with pytest.raises(Stop):
        getattr(dm, place)(pipe, "cuda", None)
    assert asked and (asked[0] >= 6 if built_in_ram else asked[0] == 0)


def test_only_int8_layers_in_ordinary_ram_count():
    torch = pytest.importorskip("torch")
    model = _int8_model()
    dense = torch.nn.Linear(1024, 1024)
    assert dm._host_int8_mib([dense]) == 0
    assert 6 <= dm._host_int8_mib([model, dense]) <= 7


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "page-cache drop is Linux-only")
@pytest.mark.parametrize("budget, dropped", [(1, True), (1 << 20, False)])
def test_the_dense_file_leaves_the_ram_while_int8_is_built(monkeypatch, tmp_path, budget, dropped):
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_native_quant as nq

    from .test_background_pin_drops_copied_pages import _fs_drops_pages, _mincore_pages

    if not _fs_drops_pages(tmp_path):
        pytest.skip("this file system keeps its pages")
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *a, **k: budget)
    monkeypatch.setattr(nq._HostLinearMover, "_staging", lambda self, slot, nbytes: None)
    monkeypatch.setattr(nq._HostLinearMover, "_shared_source", lambda self, tensor: None)
    width, layers = 2048, 4
    path = tmp_path / "dense.bin"
    data = torch.randn(layers, width, width).to(torch.bfloat16)
    with open(path, "wb") as fh:
        fh.write(data.view(torch.int16).numpy().tobytes())
        fh.flush()
        os.fsync(fh.fileno())
    storage = torch.UntypedStorage.from_file(str(path), False, data.numel() * 2)
    mapped = torch.tensor([], dtype = torch.bfloat16).set_(storage).view(layers, width, width)
    models = []
    for weights in (mapped, data):
        model = torch.nn.Sequential(*(torch.nn.Linear(width, width, bias = False) for _ in weights))
        for layer, weight in zip(model, weights):
            layer.weight = torch.nn.Parameter(weight, requires_grad = False)
        with nq.drop_dense_file_pages(weights is mapped), nq.quantise_host_linears_on("cpu"):
            nq.apply_native_weight_quant(
                model, nq.NATIVE_INT8, filter_fn = lambda m, _n: hasattr(m, "weight"), act_int8 = True
            )
        models.append(model.state_dict())
    whole = os.path.getsize(path) // mmap.PAGESIZE
    left = _mincore_pages(str(path))
    assert left <= whole // 8 if dropped else left >= whole * 0.9
    assert all(torch.equal(models[0][k], models[1][k]) for k in models[1])
    assert torch.equal(mapped, data)
