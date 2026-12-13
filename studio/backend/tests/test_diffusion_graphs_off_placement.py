# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A graphs-on load that stays streamed places from the graph-free learned peak; CPU only.

A streamed denoiser whose guidance branches pair per streamed block never arms CUDA graphs
(arm_graphs_after_placement), so the graphs-on envelope (graphs:step / graphs:blocks peaks recorded at a larger budget
on the same card) must not size it. Numbers from the Qwen-Image-2.1 int8 8 GB load log: 6922 MiB int8 DiT, 8917 MiB
int8 text encoder, 645 MiB VAE, 625 MiB prefetch window, 5224 MiB safe budget, graphs:step peak 2488 MiB."""

from __future__ import annotations

import types

import pytest

import core.inference.diffusion_measured_peaks as mp
import core.inference.diffusion_memory as dm

LOADED = {
    "transformer": (6922, "dit"),
    "text_encoder": (8917, "text_encoder"),
    "vae": (645, "other"),
}
FAMILY = "qwen-image-2.1"
LABEL = "torchao:Int8Tensor"
FREE_8G = 7272  # 5224 MiB safe budget, as logged
FREE_16G = 16000
GRAPHS_OFF_ENV = "UNSLOTH_DIFFUSION_GRAPHS_OFF_PLACEMENT"
BUCKET = dict(family = FAMILY, speed_mode = "default", width = 1024, height = 1024)


@pytest.fixture
def pipe(tmp_path, monkeypatch):
    monkeypatch.setenv(mp.LEARNED_PEAKS_FILE_ENV, str(tmp_path / "peaks.json"))
    for env in (
        mp.LEARNED_PEAKS_ENV,
        dm.MEASURED_ACTIVATION_ENV,
        dm.DENOISE_PHASE_RESIDENCY_ENV,
        dm.STREAMED_RESIDENCY_ENV,
        GRAPHS_OFF_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    mp._cache.update(path = None, mtime = None, data = None)
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: dict(LOADED))
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda pipe: True)
    monkeypatch.setattr(dm, "denoiser_quant_label", lambda pipe: LABEL)
    monkeypatch.setattr(dm, "_stream_window_mib", lambda pipe: 625)
    monkeypatch.setattr(dm, "_top_level_group_mib", lambda pipe: 300)
    monkeypatch.setattr(dm, "planned_vae_saver_tag", lambda pipe, plan: "tiled")
    # the guidance branches would pair once a block streams (the Qwen-Image-2.1 route)
    monkeypatch.setattr(dm, "graphs_off_when_streamed", lambda pipe: True, raising = False)
    return types.SimpleNamespace(_unsloth_phase_seeds = True, _unsloth_peak_expects_cfg = True)


def _place(
    pipe,
    free = FREE_8G,
    total = 8192,
    graphs = "on",
):
    memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", free, total)
    plan = dm.plan_diffusion_memory(
        target = types.SimpleNamespace(supports_model_cpu_offload = True),
        device_memory = memory,
        runtime_headroom_mib = dm.estimate_image_runtime_mib(width = None, height = None, family = FAMILY),
        requested_mode = None,
        model_dense_mib = 18128,
        companion_dense_mib = 10680,
        text_encoder_dense_mib = 9345,
    )
    if plan.offload_policy == dm.OFFLOAD_MODEL:
        plan = dm.torchao_streaming_plan(plan)
    return dm.refine_plan_from_loaded_weights(
        pipe, plan, family = FAMILY, speed_mode = "default", graphs = graphs
    )


def _planned(pipe) -> bool:
    return bool(getattr(pipe, "_unsloth_planned_graphs_off", False))


def _prime(
    mode: str,
    peak: int,
    phases: dict = None,
) -> None:
    assert mp.record(**BUCKET, quant = f"{LABEL}|graphs:{mode}", peak_mib = peak, phases = phases)


# the graph-free 8 GB render's own record (Colab A100, ballast to 7787 MiB free, 8188 MiB total)
OFF_8G = {"pre_decode": 1188, "decode": 1831, "decode_unpadded": 1831, "unpadded": 1831}


def test_streamed_load_keeps_the_fresh_store_residency_after_a_graphs_on_peak(pipe):
    fresh = _place(pipe)
    assert fresh.resident_transformer_mib < 6922  # partly streamed at 8 GB
    assert fresh.estimates["measured_runtime_headroom_mib"] == 2304  # static seed
    _prime("step", 2488)  # a 12 / 16 GB render on the same card, graphs armed
    primed = _place(pipe)
    assert primed.resident_transformer_mib == fresh.resident_transformer_mib
    assert primed.estimates["measured_runtime_headroom_mib"] == 2304
    assert _planned(pipe)
    # the render records, and the next load reads, under the key it actually ran
    assert pipe._unsloth_peak_identity[1].endswith("|graphs:off")


def test_a_store_with_both_graph_modes_reads_the_graph_free_record(pipe, monkeypatch):
    _prime("step", 2488)
    _prime("off", 1831, OFF_8G)
    head = _place(pipe)
    assert _planned(pipe)
    assert head.estimates["measured_learned_peak_mib"] == 1831
    # the pre-fix read: the graph envelope
    monkeypatch.setenv(GRAPHS_OFF_ENV, "0")
    before = _place(pipe)
    assert before.estimates["measured_runtime_headroom_mib"] == 3072
    assert head.resident_transformer_mib > before.resident_transformer_mib


def test_only_8gb_records_keep_the_seed_placement(pipe):
    # a user who only ever renders at this budget: no graph peak recorded, so the envelope read is the seed, and the
    # graph-free record (its denoise phase above the seed's) must not shrink the placement the seed gave before
    fresh = _place(pipe)
    _prime("off", 1831, OFF_8G)
    kept = _place(pipe)
    assert kept.resident_transformer_mib == fresh.resident_transformer_mib
    assert not _planned(pipe)


def test_graphs_that_still_arm_keep_the_graph_envelope(pipe, monkeypatch):
    fresh = _place(pipe)
    _prime("step", 2488)
    # pairing declined for another reason (two experts, compiled whole, a step cache): graphs arm, so pay for them
    monkeypatch.setattr(dm, "graphs_off_when_streamed", lambda pipe: False, raising = False)
    kept = _place(pipe)
    assert kept.estimates["measured_runtime_headroom_mib"] == 3072
    assert kept.resident_transformer_mib < fresh.resident_transformer_mib
    assert not _planned(pipe)


def test_a_budget_that_keeps_the_denoiser_resident_reads_the_graph_envelope(pipe):
    _prime("step", 2488)
    _prime("off", 1831)
    whole = _place(pipe, free = FREE_16G, total = 16384)
    assert whole.resident_transformer_mib == 6922
    assert whole.estimates["measured_runtime_headroom_mib"] == 3072
    assert not _planned(pipe)


def test_a_larger_graph_free_peak_is_never_under_reserved(pipe):
    _prime("step", 2488)
    _prime("off", 3500)
    placed = _place(pipe)
    assert _planned(pipe)
    assert placed.estimates["measured_runtime_headroom_mib"] >= 3500


def test_kill_switch_restores_the_graph_envelope(pipe, monkeypatch):
    _prime("step", 2488)
    monkeypatch.setenv(GRAPHS_OFF_ENV, "0")
    assert _place(pipe).estimates["measured_runtime_headroom_mib"] == 3072
    assert not _planned(pipe)


def test_a_graphs_off_load_is_unchanged(pipe):
    _prime("step", 2488)
    placed = _place(pipe, graphs = "off")
    assert placed.estimates["measured_runtime_headroom_mib"] == 2304
    assert not _planned(pipe)


def test_planned_graph_free_load_never_arms_graphs(monkeypatch):
    import core.inference.diffusion_cfg_batch as cb
    import core.inference.diffusion_cuda_graph as cg
    import core.inference.diffusion_speed as ds

    removed = []
    monkeypatch.setattr(cg, "offload_graphs_enabled", lambda: True)
    monkeypatch.setattr(cg, "uninstall_all", lambda handles, logger = None: removed.append(handles))
    monkeypatch.setattr(cb, "cfg_pair_decline", lambda pipe, **kw: "a block carries its own hook")
    monkeypatch.setattr(
        cg, "arm_after_placement", lambda pipe, logger = None: pytest.fail("graphs armed")
    )
    pipe = types.SimpleNamespace(
        _unsloth_cuda_graph_after_placement = True,
        _unsloth_cuda_graphs = (),
        _unsloth_planned_graphs_off = True,
    )
    applied = ds.arm_graphs_after_placement(pipe, {"cuda_graph": False})
    assert applied["cuda_graph"] is False
    assert pipe._unsloth_cuda_graph_reason == "placed from the graph-free peak"
    # nor per block
    pipe._unsloth_cuda_graphs = ("handle",)
    applied = {"cuda_graph": True}
    assert (
        cg.arm_block_graphs(pipe, applied, target = None, family = None, hooked = True, pinned = True) == ()
    )
    assert applied["cuda_graph"] is False and pipe._unsloth_cuda_graphs == ()
    assert ("handle",) in removed


def test_pairing_is_predicted_before_placement(monkeypatch):
    torch = pytest.importorskip("torch")
    import core.inference.diffusion_cfg_batch as cb
    import core.inference.diffusion_cfg_pair as cp

    monkeypatch.delenv(cp.CFG_PAIR_ENV, raising = False)
    monkeypatch.delenv(cp.CFG_PAIR_Q21_ENV, raising = False)

    class QwenImage21Transformer2DModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])

    QwenImage21Transformer2DModel.__module__ = "diffusers.models.fake"
    dit = QwenImage21Transformer2DModel()
    # unplaced: the hook checks wait for the placement, the class checks answer now
    assert cp.pair_decline(dit, dit.forward) is not None
    assert cp.pair_decline(dit, dit.forward, placed = False) is None
    pipe = types.SimpleNamespace(transformer = dit)
    assert cb.cfg_pair_decline_before_placement(pipe) is None
    monkeypatch.setenv(cp.CFG_PAIR_ENV, "0")
    assert cb.cfg_pair_decline_before_placement(pipe) is not None
    monkeypatch.delenv(cp.CFG_PAIR_ENV)
    assert (
        cb.cfg_pair_decline_before_placement(
            types.SimpleNamespace(transformer = dit, transformer_2 = dit)
        )
        == "two-expert denoiser"
    )


FREE_6G, TOTAL_6G = 5300, 6144


def test_a_graph_envelope_that_streams_everything_still_tries_the_graph_free_peak(
    pipe, monkeypatch
):
    # 6 GB: the graphs:step envelope leaves no room for a resident group, so its plan comes back unrefined
    fresh = _place(pipe, free = FREE_6G, total = TOTAL_6G)
    assert fresh.resident_transformer_mib
    _prime("step", 2488)
    head = _place(pipe, free = FREE_6G, total = TOTAL_6G)
    assert _planned(pipe)
    assert head.resident_transformer_mib == fresh.resident_transformer_mib
    monkeypatch.setenv(GRAPHS_OFF_ENV, "0")
    assert not _place(pipe, free = FREE_6G, total = TOTAL_6G).resident_transformer_mib


def test_requested_block_graphs_are_not_planned_off(monkeypatch):
    import core.inference.diffusion_block_graph as bg
    import core.inference.diffusion_cuda_graph as cg

    monkeypatch.setattr(cg, "offload_graphs_enabled", lambda: False)
    monkeypatch.setattr(bg, "block_graphs_requested", lambda: True)
    assert dm.graphs_off_when_streamed(types.SimpleNamespace()) is False
    monkeypatch.setattr(bg, "block_graphs_requested", lambda: False)
    assert dm.graphs_off_when_streamed(types.SimpleNamespace()) is True


def test_a_load_a_second_card_could_split_keeps_the_graph_envelope(pipe, monkeypatch):
    # refine_plan_for_multigpu sizes a resident split from the same estimates, and graphs arm on it
    _prime("step", 2488)
    monkeypatch.setattr(dm, "_may_split_across_cards", lambda plan: True)
    kept = _place(pipe)
    assert kept.estimates["measured_runtime_headroom_mib"] == 3072
    assert not _planned(pipe)


@pytest.mark.parametrize("off_peak", [None, 1831])
def test_a_budget_with_no_room_for_any_group_keeps_its_labels(pipe, off_peak):
    # both reads leave nothing resident: the same placement, so nothing is planned off or relabelled
    if off_peak:
        _prime("off", off_peak, OFF_8G)
    placed = _place(pipe, free = 2800, total = 4096)
    assert not placed.resident_transformer_mib
    assert not _planned(pipe)
    assert not str(pipe._unsloth_peak_identity[1]).endswith("|graphs:off")


def test_uninstalled_block_graphs_report_the_graph_free_reason(monkeypatch):
    import core.inference.diffusion_cuda_graph as cg

    monkeypatch.setattr(cg, "uninstall_all", lambda handles, logger = None: None)
    pipe = types.SimpleNamespace(
        _unsloth_cuda_graphs = ("handle",),
        _unsloth_cuda_graph_reason = "armed after placement",
        _unsloth_planned_graphs_off = True,
    )
    applied = {"cuda_graph": True}
    cg.arm_block_graphs(pipe, applied, target = None, family = None, hooked = True, pinned = True)
    assert pipe._unsloth_cuda_graph_reason == "placed from the graph-free peak"


def test_a_graph_free_peak_that_would_pin_the_whole_denoiser_keeps_the_envelope(pipe):
    # the envelope streams part of the denoiser, the graph-free peak would keep all of it: graphs arm there
    _prime("step", 2488)
    _prime("off", 1831, OFF_8G)
    kept = _place(pipe, free = 11500, total = 12288)
    assert kept.resident_transformer_mib < 6922
    assert kept.estimates["measured_runtime_headroom_mib"] == 3072
    assert not _planned(pipe)


def test_the_reserve_compared_is_the_streamed_one():
    plan = types.SimpleNamespace(
        estimates = {"measured_runtime_headroom_mib": 7168, "measured_streamed_headroom_mib": 4096}
    )
    assert dm._headroom_mib(plan) == 4096
    assert (
        dm._headroom_mib(types.SimpleNamespace(estimates = {"measured_runtime_headroom_mib": 3072}))
        == 3072
    )


def test_a_second_card_in_the_selection_keeps_the_graph_envelope(monkeypatch):
    import core.inference.diffusion_multigpu as mg

    monkeypatch.setattr(mg, "current_selection", lambda: types.SimpleNamespace(secondaries = (1,)))
    assert dm._may_split_across_cards(None) is True
    monkeypatch.setattr(mg, "current_selection", lambda: types.SimpleNamespace(secondaries = ()))
    assert dm._may_split_across_cards(None) is False
    monkeypatch.setattr(mg, "current_selection", lambda: None)
    assert dm._may_split_across_cards(None) is False


def test_a_small_host_plan_counts_as_partly_streamed():
    plan = types.SimpleNamespace(
        stream_transformer = True,
        offload_policy = dm.OFFLOAD_GROUP,
        resident_transformer_mib = 1500,
        estimates = {"small_host_loaded_transformer_mib": 6922},
    )
    assert dm._denoiser_partly_streamed(plan)


def _denoise_reserve(plan) -> int:
    est = plan.estimates
    return int(
        est.get("measured_denoise_phase_headroom_mib")
        or est.get("measured_streamed_headroom_mib")
        or est.get("measured_runtime_headroom_mib")
        or 0
    )


@pytest.mark.parametrize(
    "off_phases",
    [{"pre_decode": 2100, "decode": 2200, "decode_unpadded": 2200, "unpadded": 2200}, None],
    ids = ["higher_graph_free_denoise_phase", "phase_less_graph_free_record"],
)
def test_a_graph_free_denoise_phase_is_never_under_reserved(pipe, monkeypatch, off_phases):
    # the graph peak splits a small denoise phase from a larger decode; the graph-free record's whole-render peak is
    # lower, but its denoise phase (or, phase-less, its whole render) needs more room than the graph split reserves
    _prime(
        "step",
        2488,
        {"pre_decode": 1200, "decode": 2488, "decode_unpadded": 2488, "unpadded": 2488},
    )
    _prime("off", 2200, off_phases)
    off = _place(pipe, graphs = "off")
    monkeypatch.setenv(GRAPHS_OFF_ENV, "0")
    envelope = _place(pipe)
    assert _denoise_reserve(off) > _denoise_reserve(envelope)
    monkeypatch.delenv(GRAPHS_OFF_ENV)
    placed = _place(pipe)
    # streamed, so graphs stay off: the denoise phase gets at least the graph-free room
    assert _planned(pipe)
    assert _denoise_reserve(placed) >= _denoise_reserve(off)


@pytest.mark.parametrize(
    "budget", [(FREE_8G, 8192), (5300, 6144)], ids = ["8gb", "6gb_envelope_unrefined"]
)
def test_a_guided_graph_peak_beside_an_unguided_graph_free_record_keeps_the_envelope(pipe, budget):
    # an earlier guidance-free render recorded only graphs:off|cfg:off: sizing from it would make every guided render
    # fall back to the flat estimate and onload the resident groups again before each request (at 6 GB the guided
    # envelope leaves no room for a group, so it reads no reserve)
    free, total = budget
    _prime("step", 2488)
    assert mp.record(
        **BUCKET, quant = f"{LABEL}|graphs:off|{dm.CFG_OFF_PART}", peak_mib = 1831, phases = OFF_8G
    )
    placed = _place(pipe, free = free, total = total)
    assert not _planned(pipe)
    assert not placed.estimates.get("measured_learned_cfg_off")


def test_an_unrefined_graph_free_small_host_plan_never_wins(monkeypatch):
    # a small-host plan already carries a flat resident figure; unrefined (no graph-free reserve read) it must not
    # beat a refined graph envelope on residency
    raw = types.SimpleNamespace(
        stream_transformer = True,
        offload_policy = dm.OFFLOAD_GROUP,
        resident_transformer_mib = 2139,
        estimates = {"small_host_loaded_transformer_mib": 6922},
    )
    on = types.SimpleNamespace(
        stream_transformer = True,
        offload_policy = dm.OFFLOAD_GROUP,
        resident_transformer_mib = 1627,
        estimates = {
            "small_host_loaded_transformer_mib": 6922,
            "measured_runtime_headroom_mib": 9216,
            "measured_learned_peak_mib": 8800,
        },
    )
    monkeypatch.delenv(GRAPHS_OFF_ENV, raising = False)
    monkeypatch.setattr(dm, "graphs_off_when_streamed", lambda pipe: True, raising = False)
    monkeypatch.setattr(dm, "_may_split_across_cards", lambda plan: False)
    monkeypatch.setattr(
        dm,
        "_refine_chain",
        lambda pipe, plan, family, speed_mode, logger, labels: raw
        if labels.get("graphs") == "off"
        else on,
    )
    target = types.SimpleNamespace()
    chosen = dm.refine_plan_from_loaded_weights(
        target, raw, family = FAMILY, speed_mode = "default", graphs = "on"
    )
    assert chosen is on
    assert not _planned(target)


def test_an_unguided_graph_free_record_never_displaces_a_guided_split_peak(pipe, monkeypatch):
    # the phase-less unguided record reads a larger denoise reserve than the guided split: it must still not win, or
    # every guided render sizes from the flat estimate
    _prime(
        "step",
        2488,
        {"pre_decode": 1200, "decode": 2488, "decode_unpadded": 2488, "unpadded": 2488},
    )
    assert mp.record(**BUCKET, quant = f"{LABEL}|graphs:off|{dm.CFG_OFF_PART}", peak_mib = 2200)
    placed = _place(pipe)
    assert not placed.estimates.get("measured_learned_cfg_off")
    assert not _planned(pipe)
    monkeypatch.setenv(GRAPHS_OFF_ENV, "0")
    assert placed.resident_transformer_mib == _place(pipe).resident_transformer_mib


def test_a_graph_free_peak_too_large_for_any_group_never_adds_residency(pipe):
    # streamed, so graphs stay off: a graph-free peak that leaves no room for a resident group must not keep the
    # envelope's groups, sized from the smaller graph peak (a larger learned peak never adds residency)
    _prime("step", 2488)
    _prime("off", 4100)
    below = _place(pipe)
    assert _planned(pipe) and below.resident_transformer_mib
    _prime("off", 4800)
    starved = _place(pipe)
    assert _planned(pipe)
    assert not starved.resident_transformer_mib
    assert pipe._unsloth_peak_identity[1].endswith("|graphs:off")
    assert not hasattr(pipe, "_unsloth_starved_headroom")
