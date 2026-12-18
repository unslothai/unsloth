# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Automatic on two cards of one model whose one-card plan streams the denoiser in groups: a layer split that puts
nearly every block on one card adds a hop without capacity or speed when the stream hides behind compute. Measured
case, Kaggle 2x T4: Qwen-Image-2.1-Turbo int8 split 2 blocks (418 MiB) on cuda:0 and 30 (6270 MiB) on cuda:1 and ran
3-8% slower than one card streaming. Balanced splits, exposed streams and mixed pairs keep the split."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from core.inference import diffusion_layer_split_plan as lsp
from core.inference import diffusion_memory as dm
from core.inference import diffusion_multigpu as mg

# Loaded sizes from the 2x T4 server log: int8 denoiser, int8 Qwen3-VL encoder.
QWEN_TURBO_INT8 = {
    "transformer": (6976, "dit"),
    "text_encoder": (8960, "text_encoder"),
    "vae": (1290, "other"),
}
T4_ENCODERS_LIMIT = 14930 - 1200
T4_RESIDENT_LIMIT = 10900
# T4: pinned H2D ~11.5 GiB/s (PCIe 3 x16), fp16 GEMM ~25 TFLOPS; ~7e9 logical weights (0.59 s against 2.29 s).
T4_H2D_GIB_S = 11.5
T4_TFLOPS = 25.0
QWEN_PARAMS = 7.0e9


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for env in (mg.MULTIGPU_ENV, mg.CFG_PARALLEL_ENV, mg.PARK_ENCODERS_ENV, mg.STREAM_GATE_ENV):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.delenv(lsp.LAYER_SPLIT_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(mg, "_capability", lambda o: None)
    monkeypatch.setattr(mg, "_rocm_torch", lambda: False)
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: QWEN_TURBO_INT8)
    monkeypatch.setattr(mg, "secondary_resident_limit_mib", lambda o, mode: T4_RESIDENT_LIMIT)
    monkeypatch.setattr(mg, "encoder_card_limit_mib", lambda o: T4_ENCODERS_LIMIT)
    monkeypatch.setattr(mg, "best_secondary", lambda selection, probes = None, **_: 1)
    monkeypatch.setattr(mg, "replica_layout", lambda *a, **k: (None, None))
    monkeypatch.setattr(mg, "_hidden_stream_reason", lambda *a, **k: None)
    monkeypatch.setattr(mg, "_free_total_mib", lambda o: (14930, 15360))
    monkeypatch.setattr(mg, "_smi_util_pct", lambda o: 0.0)
    monkeypatch.setattr(dm, "_offload_cost_measurements", lambda: (T4_H2D_GIB_S, 30.0))
    monkeypatch.setattr(mg, "_gemm_tflops", lambda o, dtype: T4_TFLOPS)
    monkeypatch.setattr(mg, "logical_weight_elements", lambda module: QWEN_PARAMS)
    _names(monkeypatch, {0: "Tesla T4", 1: "Tesla T4"})
    yield


def _names(monkeypatch, names):
    monkeypatch.setattr(
        mg,
        "probe_devices",
        lambda ords: {int(o): mg.DeviceProbe(int(o), names[int(o)], 15360, 14930) for o in ords},
    )


def _split(
    cuda0_mib,
    cuda1_mib,
    n0 = 2,
    n1 = 30,
):
    return lsp.LayerSplit(
        primary = 0,
        cards = (0, 1),
        ranges = (
            lsp.BlockRange("transformer", 0, n0, 0, cuda0_mib),
            lsp.BlockRange("transformer", n0, n0 + n1, 1, cuda1_mib),
        ),
        text_encoders_card = 0,
        card_required_mib = ((0, 12550), (1, 8524)),
        card_limit_mib = ((0, 12712), (1, 11027)),
        text_encoders_streamed = True,
    )


def _planner(monkeypatch, split):
    monkeypatch.setattr(
        lsp,
        "refine_plan_for_layer_split",
        lambda pipe, plan, **kw: dataclasses.replace(plan, layer_split = split),
    )


def _group_plan():
    memory = dm.DeviceMemory(
        backend = "cuda", device = "cuda", memory_kind = "discrete_vram", free_mib = 14930, total_mib = 15360
    )

    @dataclasses.dataclass
    class _Target:
        supports_model_cpu_offload: bool = True
        ordinal: int = 0
        device: str = "cuda"
        backend: str = "cuda"
        is_cuda_torch_device: bool = True

    plan = dm.plan_diffusion_memory(
        target = _Target(),
        device_memory = memory,
        model_dense_mib = 31566,
        companion_dense_mib = 18024,
        text_encoder_dense_mib = 16689,
        runtime_headroom_mib = 6963,
    )
    return dataclasses.replace(
        plan, offload_policy = dm.OFFLOAD_GROUP, stream_text_encoders = True, resident_transformer_mib = 0
    )


class _Pipe:
    def __init__(self):
        self.transformer = torch.nn.Linear(4, 4).to(torch.float16)


def _refine(plan = None, *, automatic = True):
    pipe = _Pipe()
    with mg.selection_scope(mg.make_selection(0, [0, 1], automatic = automatic)):
        return pipe, mg.refine_plan_for_multigpu(pipe, plan or _group_plan())


def test_lopsided_split_with_a_hidden_stream_keeps_one_card(monkeypatch):
    _planner(monkeypatch, _split(418, 6270))
    pipe, refined = _refine()
    assert refined.layer_split is None
    assert refined.offload_policy == dm.OFFLOAD_GROUP
    decision = mg.placement_decision(pipe)
    assert decision.chosen == "offload"
    reasons = {c.kind: c.reason for c in decision.rejected}
    assert "94% of its blocks on cuda:1" in reasons["layer_split"]
    assert "hidden behind compute" in reasons["layer_split"]
    # the idle second card still keeps the encoder resident instead of streaming it per prompt
    assert refined.parked_ordinal == 1 and refined.parked_components == ("text_encoder",)


def test_balanced_split_is_kept(monkeypatch):
    # FLUX.2-klein-9B / Z-Image on 2x T4 split close to evenly and ran faster split
    _planner(monkeypatch, _split(3300, 3388, 16, 16))
    pipe, refined = _refine()
    assert refined.layer_split is not None
    assert mg.placement_decision(pipe).chosen == "layer_split"


def test_exposed_stream_keeps_the_split(monkeypatch):
    # a slow host link (x4 riser, PCIe 2): the one-card plan waits on the stream, the split keeps the blocks resident
    monkeypatch.setattr(dm, "_offload_cost_measurements", lambda: (1.0, 30.0))
    _planner(monkeypatch, _split(418, 6270))
    pipe, refined = _refine()
    assert refined.layer_split is not None
    assert mg.placement_decision(pipe).chosen == "layer_split"


def test_mixed_pair_keeps_the_split(monkeypatch):
    # the busy card may be the faster one: unpriced, so main's split stays
    _names(monkeypatch, {0: "NVIDIA GeForce RTX 3060", 1: "NVIDIA GeForce RTX 4090"})
    _planner(monkeypatch, _split(418, 6270))
    _pipe, refined = _refine()
    assert refined.layer_split is not None


def test_kill_switch_keeps_the_split(monkeypatch):
    monkeypatch.setenv(mg.STREAM_GATE_ENV, "0")
    _planner(monkeypatch, _split(418, 6270))
    _pipe, refined = _refine()
    assert refined.layer_split is not None


def test_forced_layer_split_is_kept(monkeypatch):
    monkeypatch.setenv(lsp.LAYER_SPLIT_ENV, "force")
    _planner(monkeypatch, _split(418, 6270))
    _pipe, refined = _refine()
    assert refined.layer_split is not None


def test_cards_picked_by_hand_keep_the_split(monkeypatch):
    _planner(monkeypatch, _split(418, 6270))
    _pipe, refined = _refine(automatic = False)
    assert refined.layer_split is not None


def test_a_stream_near_the_compute_ceiling_keeps_the_split(monkeypatch):
    # 0.6 s against 0.8 s: hidden on paper, but past the 0.7 margin, so main's split stays
    monkeypatch.setattr(mg, "_gemm_tflops", lambda o, dtype: T4_TFLOPS * 2.29 / 0.8)
    _planner(monkeypatch, _split(418, 6270))
    _pipe, refined = _refine()
    assert refined.layer_split is not None


def test_every_block_on_the_secondary_counts_as_lopsided(monkeypatch):
    split = dataclasses.replace(
        _split(0, 6688), ranges = (lsp.BlockRange("transformer", 0, 32, 1, 6688),)
    )
    _planner(monkeypatch, split)
    pipe, refined = _refine()
    assert refined.layer_split is None
    assert mg.placement_decision(pipe).chosen == "offload"


@pytest.mark.parametrize(
    "label,dit_mib,params,h2d,tflops",
    [
        # T4 FLUX.1-dev / FLUX.2-klein-9B fp16 partly streamed: the stream prices at 0.86-0.89 of compute (tight)
        ("t4_flux1_tight", 23800 - 5800, 12.0e9, 11.5, 55.0),
        ("t4_klein9b_tight", 18200 - 4200, 9.0e9, 11.5, 55.0),
        # T4 Z-Image fp32 priced at fp16: the stream is exposed
        ("t4_zimage_exposed", 23000, 6.0e9, 11.5, 55.0),
        # RTX 4090 pair, Qwen-Image-2.1 int8 over PCIe 4: compute is fast, the stream is exposed
        ("rtx4090_q21_int8_exposed", 7448, 7.1e9, 24.0, 280.0),
    ],
)
def test_tight_or_exposed_streams_keep_even_a_lopsided_split(
    monkeypatch, label, dit_mib, params, h2d, tflops
):
    sizes = {
        "transformer": (dit_mib, "dit"),
        "text_encoder": (4000, "text_encoder"),
        "vae": (500, "other"),
    }
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: sizes)
    monkeypatch.setattr(dm, "_offload_cost_measurements", lambda: (h2d, 30.0))
    monkeypatch.setattr(mg, "_gemm_tflops", lambda o, dtype: tflops)
    monkeypatch.setattr(mg, "logical_weight_elements", lambda module: params)
    _planner(monkeypatch, _split(dit_mib // 20, dit_mib - dit_mib // 20))
    _pipe, refined = _refine()
    assert refined.layer_split is not None, label


def test_unpriced_stream_keeps_the_split(monkeypatch):
    monkeypatch.setattr(dm, "_offload_cost_measurements", lambda: None)
    _planner(monkeypatch, _split(418, 6270))
    _pipe, refined = _refine()
    assert refined.layer_split is not None
