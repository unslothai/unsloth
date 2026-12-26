# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A copy of an INT8 image model on the second card is priced at the bytes it stores.

A torchao INT8 weight says it is bfloat16, so its nominal size is twice what it holds. Two RTX 3060 logs refused FLUX.3
Klein's copy with "replica needs 11067 MiB, 8273 MiB free on cuda:1", while the first card held the model in 6124 MiB."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_diffusion_backend import _loaded_backend, fake_runtime  # noqa: E402,F401

Flux3Transformer2DModel = getattr(diffusers, "Flux3Transformer2DModel", None)
needs_flux3 = pytest.mark.skipif(
    Flux3Transformer2DModel is None, reason = "diffusers < 0.42 has no Flux3Transformer2DModel"
)


class _Int8SaysBf16(torch.Tensor):
    """The shape of torchao's Int8Tensor without torchao: bfloat16 outside, int8 inside."""

    @staticmethod
    def __new__(cls, inner):
        return torch.Tensor._make_wrapper_subclass(
            cls, inner.shape, dtype = torch.bfloat16, device = inner.device
        )

    def __init__(self, inner):
        self.inner = inner

    def __tensor_flatten__(self):
        return ["inner"], None

    @classmethod
    def __torch_dispatch__(
        cls,
        func,
        types_,
        args = (),
        kwargs = None,
    ):
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return cls(args[0].inner)
        raise NotImplementedError(str(func))


def _int8(model):
    for linear in [m for m in model.modules() if isinstance(m, torch.nn.Linear)]:
        inner = torch.empty(linear.weight.shape, dtype = torch.int8, device = linear.weight.device)
        linear._parameters["weight"] = torch.nn.Parameter(_Int8SaysBf16(inner), requires_grad = False)
    return model


def _klein():
    """FLUX.3 Klein at its real size, on the meta device."""
    with torch.device("meta"):
        model = Flux3Transformer2DModel().to(torch.bfloat16)
    return _int8(model)


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (
        mg.MULTIGPU_ENV,
        mg.CFG_PARALLEL_ENV,
        mg.CFG_REPLICA_PLACEMENT_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(mg, "_rocm_torch", lambda: False)
    monkeypatch.setattr(mg, "_smi_util_pct", lambda o: 0.0)


def _cards(monkeypatch, free):
    probes = {
        0: mg.DeviceProbe(0, "RTX 3060", 12288, 5200, util_pct = 0.0),
        1: mg.DeviceProbe(1, "RTX 3060", 12288, free, util_pct = 0.0),
    }
    monkeypatch.setattr(mg, "probe_devices", lambda ordinals, **_: {o: probes[o] for o in ordinals})
    monkeypatch.setattr(mg, "_execution_device", lambda module: torch.device("cuda", 0))
    # the parked encoder is this load's own use of the card, not another program's
    monkeypatch.setattr(mg, "_own_mib_on_cards", lambda pipe, names: {1: 11911 - free})
    monkeypatch.setattr(
        mg.CfgParallelRouter, "_secondary_free_total_mib", lambda self: (free, 12288)
    )


def _arm(pipe):
    with mg.selection_scope(mg.MultiGpuSelection(0, (1,), automatic = True)):
        return mg.install_cfg_parallel(pipe, offload_policy = "group")


def _pipe(model):
    encoder = torch.nn.Module()
    pipe = type("Pipe", (), {})()
    pipe.transformer, pipe.text_encoder = model, encoder
    pipe.components = {"transformer": model, "text_encoder": encoder}
    # the text encoder waits on the second card, as in the log
    mg._PLACEMENTS[pipe] = {"placement": {"transformer": "cuda:0", "text_encoder": "cuda:1"}}
    return pipe


def test_a_real_torchao_int8_copy_takes_what_it_is_priced_at():
    quantization = pytest.importorskip("torchao.quantization")
    model = torch.nn.Sequential(*[torch.nn.Linear(2048, 2048, bias = False) for _ in range(4)])
    model = model.to(torch.bfloat16)
    assert mg.replica_need_mib(model) == 32
    quantization.quantize_(model, quantization.Int8WeightOnlyConfig(version = 2))
    weight = model[0].weight
    assert type(weight.data).__name__ == "Int8Tensor" or type(weight).__name__ == "Int8Tensor"
    assert weight.element_size() == 2  # what misled the price
    copy = mg.build_replica(model, torch.device("cpu"))
    held = sum(sum(dm._storage_nbytes(p)) for p in copy.parameters()) >> 20
    assert held == 16
    assert mg.replica_need_mib(model) == held


@needs_flux3
def test_klein_gets_its_copy_beside_the_text_encoder_on_two_12gb_cards(monkeypatch):
    _cards(monkeypatch, free = 8273)
    model = _klein()
    pipe = _pipe(model)
    try:
        assert _arm(pipe) is None
        router = mg._CFG_ROUTERS[pipe]
        assert router.secondary == torch.device("cuda:1") and router.encoder_card
        assert mg.flux3_rows_pair_refusal(pipe) is None  # four pictures go two at a time
    finally:
        mg.uninstall_cfg_parallel(pipe)
        mg._PLACEMENTS.pop(pipe, None)


@needs_flux3
def test_a_card_without_room_for_the_stored_copy_still_refuses(monkeypatch):
    _cards(monkeypatch, free = 6000)
    pipe = _pipe(_klein())
    try:
        assert "6000 MiB free on cuda:1" in str(_arm(pipe))
    finally:
        mg.uninstall_cfg_parallel(pipe)
        mg._PLACEMENTS.pop(pipe, None)


@needs_flux3
def test_guidance_plans_its_second_branch_on_the_second_12gb_card(monkeypatch):
    """The real load wrote "no card for a replica (cuda:1 short of the 11067 MiB replica)" with 11.9 GB free there."""
    _cards(monkeypatch, free = 11911)
    monkeypatch.setattr(dm, "_offload_cost_measurements", lambda: (11.0, 30.0))
    monkeypatch.setattr(mg, "_gemm_tflops", lambda ordinal, dtype: 11.0)
    pipe = _pipe(_klein())
    mg.note_default_request(pipe, guided = True, steps = 28, tokens = 4096, why = "default guidance 4")
    plan = types.SimpleNamespace(
        offload_policy = "group", stream_transformer = True, resident_transformer_mib = 6124
    )
    chosen, why = mg.replica_layout(
        pipe,
        plan,
        {"transformer": (6124, "dit"), "text_encoder": (3826, "text_encoder")},
        mg.MultiGpuSelection(0, (1,), automatic = True),
        alternative = "one_card",
    )
    assert why is None and chosen.startswith("one card plus a CFG replica on cuda:1"), why


def test_int8_parts_in_ram_are_sized_as_stored_on_a_windows_ryzen():
    from core.inference import rocm_card_room

    model = _int8(torch.nn.Sequential(torch.nn.Linear(4096, 1024, bias = False)))
    state = types.SimpleNamespace(pipe = types.SimpleNamespace(transformer = model))
    assert rocm_card_room._offloaded_parts_mib(state) == (4, 4)


def test_plain_weights_keep_their_price():
    model = torch.nn.Linear(4096, 1024, bias = False, dtype = torch.bfloat16)
    model.register_buffer("codes", torch.zeros(1 << 20, dtype = torch.int8))
    assert mg.replica_need_mib(model) == 9


@needs_flux3
def test_the_real_load_arms_the_copy(fake_runtime, monkeypatch, tmp_path):
    """load_pipeline with only the cards, the placement and the weights made up."""
    from core.inference import diffusion as D

    _cards(monkeypatch, free = 8273)
    monkeypatch.setattr(mg, "_torch", lambda: torch)
    monkeypatch.setattr(
        mg, "install_compile_recorder", lambda: False
    )  # the fake torch compiles nothing
    klein, reasons = _klein(), []
    real = D.install_cfg_parallel

    def install(pipe, **kwargs):
        pipe.transformer = klein
        mg._PLACEMENTS[pipe] = {"placement": {"transformer": "cuda:0", "text_encoder": "cuda:1"}}
        reasons.append(real(pipe, **kwargs))
        return reasons[-1]

    monkeypatch.setattr(D, "install_cfg_parallel", install)
    monkeypatch.setattr(D, "refine_plan_for_multigpu", lambda pipe, plan, logger = None: plan)
    with mg.selection_scope(mg.MultiGpuSelection(0, (1,), automatic = True)):
        _loaded_backend(tmp_path)
    assert reasons == [None]
