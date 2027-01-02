# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import dataclasses
import types

import pytest
import torch

import unsloth  # noqa: F401
from unsloth import parallel_capabilities as caps
from unsloth.parallel_env import ParallelLayout

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"

_ENV = (
    "UNSLOTH_PARALLEL",
    "UNSLOTH_TP_SIZE",
    "UNSLOTH_PP_SIZE",
    "UNSLOTH_CP_SIZE",
    "UNSLOTH_FSDP2",
    "UNSLOTH_PARALLEL_STRICT",
    "WORLD_SIZE",
)


@pytest.fixture(autouse = True)
def clean_env(monkeypatch):
    for key in _ENV:
        monkeypatch.delenv(key, raising = False)
    yield monkeypatch


def _tiny():
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        config = AutoConfig.from_pretrained(TINY)
    except Exception as e:  # offline host without the tiny repo cached
        pytest.skip(f"{TINY}: {e}")
    config.num_hidden_layers = 2
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config)


def _packed(**kw):
    base = dict(
        trainer = "sft",
        family = "qwen3",
        packing = True,
        cp = 2,
        dp = 1,
        cp_backend = "ulysses",
        attention = "sdpa",
        compile = "eager",
        mode = "lora",
        torch = (2, 13),
    )
    base.update(kw)
    return caps.Query(**base)


def _hybrid(**kw):
    base = dict(
        trainer = "sft",
        family = "qwen3_5",
        hybrid = True,
        cp = 2,
        dp = 2,
        fsdp2 = True,
        cp_backend = "ulysses",
        attention = "sdpa",
        compile = "eager",
        mode = "lora",
        torch = (2, 13),
    )
    base.update(kw)
    return caps.Query(**base)


def test_hybrid_qwen3_5_cp_x_native_fsdp2_is_supported_under_strict(clean_env):
    status, cell = caps.cell_status(_hybrid())
    assert status == "supported", cell
    assert "hybrid" in cell.name and not cell.missing()
    assert "test_hybrid_qwen3_5_cp_with_native_fsdp2_matches_one_process" in cell.parity
    clean_env.setenv("UNSLOTH_PARALLEL_STRICT", "1")
    caps.check(_hybrid())


@pytest.mark.parametrize(
    "kw",
    [
        {"family": "qwen3_next"},
        {"attention": "eager"},
        {"dp": 4},
        {"mode": "full"},
        {"memory": "gc"},
        {"compile": "block"},
    ],
)
def test_hybrid_cp_x_native_fsdp2_outside_the_measured_cell_stays_unverified(kw, clean_env):
    assert caps.cell_status(_hybrid(**kw))[0] == "unverified"
    clean_env.setenv("UNSLOTH_PARALLEL_STRICT", "1")
    with pytest.raises(NotImplementedError, match = "no numeric parity"):
        caps.check(_hybrid(**kw))


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"family": "gemma3", "windowed": True, "attention": "eager"},
        {"family": "mistral", "windowed": True},
        {"family": "gemma2", "windowed": True, "attention": "eager"},
        {"mode": "full"},
    ],
)
def test_packed_rows_under_generic_ulysses_eager_are_supported(kw):
    status, cell = caps.cell_status(_packed(**kw))
    assert status == "supported", cell
    assert "packed rows x cp Ulysses" in cell.name and not cell.missing()
    assert "test_generic_ulysses_matches_one_process" in cell.parity
    caps.check(_packed(**kw))


def test_packed_rows_through_query_from_reach_the_eager_cell():
    model = _tiny()
    layout = types.SimpleNamespace(dp = 1, tp = 1, pp = 1, cp = 2, fsdp2 = False, cp_backend = "ulysses")
    args = types.SimpleNamespace(packing = False, padding_free = True, gradient_checkpointing = False)
    trl = pytest.importorskip("trl")
    query = caps.query_from(
        layout, trl.SFTTrainer, model, args, cp_backend = "ulysses", peft_config = object()
    )
    assert query.packing and query.family == "qwen3" and query.memory == "none"
    status, cell = caps.cell_status(query)
    assert status == "supported" and "packed rows" in cell.name, (status, cell)


@pytest.mark.parametrize("family", ["qwen3", "llama"])
def test_packed_rows_under_block_compile_are_supported_on_torch_2_13(family, clean_env):
    query = _packed(compile = "block", family = family)
    status, cell = caps.cell_status(query)
    assert (
        status == "supported" and cell.name.endswith("Unsloth block compile") and not cell.missing()
    )
    for kind in (cell.parity, cell.engagement, cell.compile):
        assert "test_block_compile_packed_rows_under_cp_match_one_process" in kind
    clean_env.setenv("UNSLOTH_PARALLEL_STRICT", "1")
    caps.check(query)


@pytest.mark.parametrize(
    "kw",
    [
        {"torch": (2, 12)},  # the compile test passes on torch >= 2.13 only
        {"family": "gemma3", "windowed": True, "attention": "eager"},
        {"family": "llama", "torch": (2, 12)},
        {"mode": "full"},
        {"attention": "eager"},
    ],
)
def test_packed_rows_under_block_compile_outside_the_measured_cell_stay_unverified(kw, clean_env):
    query = _packed(compile = "block", **kw)
    status, detail = caps.cell_status(query)
    assert status == "unverified", detail
    assert "lacks engagement, compile evidence" in detail and "torch >= 2.13 only" in detail, detail
    clean_env.setenv("UNSLOTH_PARALLEL_STRICT", "1")
    with pytest.raises(NotImplementedError):
        caps.check(query)


@pytest.mark.parametrize(
    "kw",
    [
        {"dp": 2},  # dp 2 x cp 2 was not measured
        {"fsdp2": True},
        {"family": "llama"},
        {"kernels": True, "loss": "fused_ce"},  # Unsloth's fast attention is not the generic path
        {"memory": "unsloth_offload"},
    ],
)
def test_packed_rows_outside_the_measured_cell_are_not_supported(kw):
    assert caps.cell_status(_packed(**kw))[0] != "supported"


def test_kept_refusals_flex_and_ring_with_packing_or_window():
    with pytest.raises(NotImplementedError, match = "flex attention block masks"):
        caps.check(_packed(attention = "flex"))
    with pytest.raises(NotImplementedError, match = "ring context parallel with packed rows"):
        caps.check(_packed(cp_backend = "ring", sm = 9))
    with pytest.raises(NotImplementedError, match = "sliding window"):
        caps.check(_packed(cp_backend = "ring", packing = False, windowed = True, sm = 9))


@pytest.mark.parametrize(
    "fn_name, offloads, want",
    [
        ("unsloth_checkpoint", None, "unsloth_offload"),  # path A (UnslothCheckpointFunction)
        ("_nonre_checkpoint", True, "unsloth_offload"),  # path B with offload hooks
        # path B without offload: a plain non-reentrant checkpoint
        ("_nonre_checkpoint", False, "gc"),
        ("unsloth_offloaded_gradient_checkpoint", None, "unsloth_offload_legacy"),  # not measured
        ("unsloth_gradient_checkpoint", None, "unsloth_gc"),
        ("checkpoint", None, "gc"),
    ],
)
def test_memory_reports_unsloth_checkpoints(monkeypatch, fn_name, offloads, want):
    import torch.utils.checkpoint as checkpoint

    def fn(function, *args, **kwargs):
        return function(*args, **kwargs)

    fn.__name__ = fn_name
    if offloads is not None:
        fn._unsloth_offloads = offloads
    monkeypatch.setattr(checkpoint, "checkpoint", fn)
    args = types.SimpleNamespace(gradient_checkpointing = True)
    assert caps._memory(None, args) == want
    assert caps._memory(None, types.SimpleNamespace(gradient_checkpointing = False)) == "none"


def test_memory_reports_the_zoo_unsloth_checkpoint(monkeypatch):
    zoo = pytest.importorskip("unsloth_zoo.gradient_checkpointing")
    import torch.utils.checkpoint as checkpoint

    monkeypatch.setattr(checkpoint, "checkpoint", zoo.unsloth_checkpoint)
    assert (
        caps._memory(None, types.SimpleNamespace(gradient_checkpointing = True)) == "unsloth_offload"
    )


def test_unsloth_checkpoint_is_seen_and_covered_by_the_cells_that_measured_it(monkeypatch):
    zoo = pytest.importorskip("unsloth_zoo.gradient_checkpointing")
    import torch.utils.checkpoint as checkpoint

    monkeypatch.setattr(checkpoint, "checkpoint", zoo.unsloth_checkpoint)
    memory = caps._memory(None, types.SimpleNamespace(gradient_checkpointing = True))
    assert memory == "unsloth_offload"
    for kw, name in (
        (dict(family = "llama", tp = 2), "cp x tp (DDP dp), eager"),
        (dict(family = "llama", tp = 2, dp = 2, fsdp2 = True), "cp x tp (FSDP2 dp), eager"),
        (dict(family = "llama", tp = 2, compile = "block"), "cp x tp, Unsloth block compile"),
        (dict(family = "llama", fsdp2 = True), "cp x native FSDP2 (dp_shard x cp), eager"),
        (
            dict(family = "qwen3_moe", moe = True, expert_lora = True),
            "cp on MoE models, sft/dpo/grpo, eager",
        ),
        (
            dict(family = "qwen3_moe", moe = True, mode = "full", compile = "block"),
            "cp on MoE models, full finetuning, two cards, block",
        ),
    ):
        query = caps.Query(
            trainer = "sft", cp = 2, cp_backend = "ulysses", memory = memory, torch = (2, 13), **kw
        )
        status, cell = caps.cell_status(query)
        assert status == "supported" and cell.name == name, (kw, status, cell)
        assert "unsloth_checkpointing" in cell.note, cell.note
        caps.check(query)


@pytest.mark.parametrize(
    "mode, expert_lora",
    [("full", False), ("lora", False), ("lora", True)],
    ids = ["full", "lora", "lora+experts"],
)
def test_kimi_linear_moe_under_cp_follows_its_gloo_evidence(mode, expert_lora):
    # Evidence: tests/test_ulysses_kimi.py::test_kimi_moe_under_ulysses_matches_one_process
    kw = dict(
        trainer = "sft",
        family = "kimi_linear",
        moe = True,
        mode = mode,
        expert_lora = expert_lora,
        cp = 2,
        cp_backend = "ulysses",
        torch = (2, 13),
    )
    for extra in ({}, {"memory": "gc"}, {"attention": "eager"}, {"dp": 2}):
        query = caps.Query(**kw, **extra)
        status, cell = caps.cell_status(query)
        assert status == "supported" and "test_kimi_moe_under_ulysses" in cell.parity, (extra, cell)
        caps.check(query)
    for extra, match in (
        ({"memory": "unsloth_offload"}, "Unsloth checkpoint"),
        ({"fsdp2": True}, "fsdp2_cp"),
        ({"router_aux_loss": True}, "router auxiliary loss"),
        ({"compile": "block"}, "no numeric parity"),
    ):
        with pytest.raises(NotImplementedError, match = match):
            caps.check(caps.Query(**kw, **extra))


@pytest.mark.parametrize("family", ["minimax", "minimax_m2"])
@pytest.mark.parametrize(
    "mode, expert_lora",
    [("full", False), ("lora", False), ("lora", True)],
    ids = ["full", "lora", "lora+experts"],
)
def test_minimax_moe_under_cp_follows_its_gloo_evidence(family, mode, expert_lora):
    # Evidence: tests/test_ulysses_minimax_parity.py::test_minimax_model_matches_upstream
    kw = dict(
        trainer = "sft",
        family = family,
        moe = True,
        mode = mode,
        expert_lora = expert_lora,
        cp = 2,
        cp_backend = "ulysses",
        torch = (2, 13),
    )
    for extra in ({}, {"memory": "gc"}, {"attention": "eager"}, {"dp": 2}):
        query = caps.Query(**kw, **extra)
        status, cell = caps.cell_status(query)
        assert status == "supported" and "test_minimax_model_matches_upstream" in cell.parity, (
            extra,
            cell,
        )
        caps.check(query)
    for extra, match in (
        ({"memory": "unsloth_offload"}, "Unsloth checkpoint"),
        ({"fsdp2": True}, "fsdp2_cp"),
        ({"router_aux_loss": True}, "router auxiliary loss"),
        ({"compile": "block"}, "no numeric parity"),
        ({"mode": "qlora"}, "4-bit experts"),
    ):
        with pytest.raises(NotImplementedError, match = match):
            caps.check(caps.Query(**{**kw, **extra}))


def test_minimax_evidence_ids_are_real_parity_cases():
    # A renamed parity case must not leave a MiniMax cell pointing at nothing.
    import re

    from tests import test_ulysses_minimax_parity as parity
    for cell in caps.CELLS:
        if cell.parity and "test_minimax_model_matches_upstream[" in cell.parity:
            ids = re.search(r"\[(.*)\]", cell.parity).group(1).split("|")
            assert set(ids) <= set(parity.MODEL_CASES), (cell.name, ids)


@pytest.mark.parametrize("family", ["deepseek_v2", "deepseek_v3", "deepseek_v32", "deepseek_v4"])
@pytest.mark.parametrize(
    "mode, expert_lora",
    [("full", False), ("lora", False), ("lora", True)],
    ids = ["full", "lora", "lora+experts"],
)
def test_deepseek_moe_under_cp_follows_its_gloo_evidence(family, mode, expert_lora):
    # Evidence: tests/test_ulysses_deepseek_reference.py::test_deepseek_cp_matches_fp64_reference
    kw = dict(
        trainer = "sft",
        family = family,
        moe = True,
        mode = mode,
        expert_lora = expert_lora,
        cp = 2,
        cp_backend = "ulysses",
        torch = (2, 13),
        attention = "eager",
    )
    for extra in ({}, {"memory": "gc"}, {"attention": "sdpa"}, {"dp": 2}, {"cp": 4}):
        if family == "deepseek_v4" and extra.get("attention") == "sdpa":
            continue
        query = caps.Query(**{**kw, **extra})
        status, cell = caps.cell_status(query)
        assert status == "supported" and "test_deepseek_cp_matches_fp64_reference" in cell.parity, (
            extra,
            cell,
        )
        caps.check(query)
    refused = [
        ({"memory": "unsloth_offload"}, "Unsloth checkpoint"),
        ({"fsdp2": True}, "fsdp2_cp"),
        ({"router_aux_loss": True}, "router auxiliary loss"),
        ({"compile": "block"}, "no numeric parity"),
        ({"mode": "qlora"}, "4-bit experts"),
    ]
    if family == "deepseek_v4":
        refused.append(({"attention": "sdpa"}, "no numeric parity"))
    for extra, match in refused:
        with pytest.raises(NotImplementedError, match = match):
            caps.check(caps.Query(**{**kw, **extra}))


def test_deepseek_evidence_ids_are_real_parity_cases():
    import re

    parity = pytest.importorskip("tests.test_ulysses_deepseek_reference")
    named = 0
    for cell in caps.CELLS:
        if cell.parity and "test_deepseek_cp_matches_fp64_reference[" in cell.parity:
            ids = re.search(r"\[(.*)\]", cell.parity).group(1).split("|")
            assert set(ids) <= set(parity.CASES), (cell.name, ids)
            named += 1
    assert named >= 12


@pytest.mark.parametrize(
    "mode, expert_lora",
    [("full", False), ("lora", False), ("lora", True)],
    ids = ["full", "lora", "lora+experts"],
)
def test_gemma4_moe_under_cp_follows_its_gloo_evidence(mode, expert_lora):
    kw = dict(
        trainer = "sft",
        family = "gemma4",
        moe = True,
        windowed = True,
        mode = mode,
        expert_lora = expert_lora,
        cp = 2,
        cp_backend = "ulysses",
        torch = (2, 13),
        attention = "sdpa",
    )
    for extra in ({}, {"memory": "gc"}, {"attention": "eager"}, {"dp": 2}, {"cp": 4}):
        query = caps.Query(**{**kw, **extra})
        status, cell = caps.cell_status(query)
        ran = (
            "vision_language_and_moe_models"
            if mode == "lora"
            else "test_two_cards_match_one_process"
        )
        if extra == {"cp": 4} and mode == "lora":
            ran = "test_three_or_four_cards_match_one_process"
        elif extra == {"cp": 4} or mode == "full" and extra == {"dp": 2}:
            ran = "test_gemma4_cp_matches_fp64_reference"
        elif extra == {"dp": 2}:
            ran = "test_context_parallel_with_replicas_or_expert_parallel"
        assert status == "supported" and ran in cell.parity, (extra, cell)
        caps.check(query)
    refused = [({"fsdp2": True}, "fsdp2_cp"), ({"router_aux_loss": True}, "router auxiliary loss")]
    if mode == "full":
        four = {"cp": 4}
        refused += [
            ({"memory": "unsloth_offload", **four}, "Unsloth checkpoint"),
            ({"compile": "block", **four}, "no numeric parity|nearest"),
            ({"multimodal": True, **four}, "bidirectional"),
        ]
    for extra, match in refused:
        with pytest.raises(NotImplementedError, match = match):
            caps.check(caps.Query(**{**kw, **extra}))


@pytest.mark.parametrize("family", ["gemma4", "qwen3_moe"])
def test_sft_in_16_bit_over_four_cp_cards_still_runs_uncompiled(family):
    query = caps.Query(
        trainer = "sft",
        family = family,
        moe = True,
        mode = "lora",
        expert_lora = True,
        cp = 4,
        cp_backend = "ulysses",
        torch = (2, 13),
    )
    block = dataclasses.replace(query, compile = "block")
    assert caps.cell_status(query)[0] == "supported"
    assert caps.cell_status(block)[0] == "unverified"
    for other in (dict(trainer = "dpo"), dict(mode = "qlora")):
        assert caps.cell_status(dataclasses.replace(block, **other))[0] == "supported", other


def test_gemma4_evidence_ids_are_real_parity_cases():
    import re

    parity = pytest.importorskip("tests.test_ulysses_gemma4")
    named = 0
    for cell in caps.CELLS:
        if cell.parity and "test_gemma4_cp_matches_fp64_reference[" in cell.parity:
            ids = re.search(r"\[(.*)\]", cell.parity).group(1).split("|")
            assert set(ids) <= set(parity.CASES), (cell.name, ids)
            assert all(parity.CASES[i]["kind"] == "moe" for i in ids), (cell.name, ids)
            named += 1
    assert named >= 3


@pytest.mark.parametrize(
    "mode, expert_lora",
    [("full", False), ("lora", False), ("lora", True)],
    ids = ["full", "lora", "lora+experts"],
)
def test_gpt_oss_moe_under_cp_follows_its_gloo_evidence(mode, expert_lora):
    kw = dict(
        trainer = "sft",
        family = "gpt_oss",
        moe = True,
        windowed = True,
        mode = mode,
        expert_lora = expert_lora,
        cp = 2,
        cp_backend = "ulysses",
        torch = (2, 13),
        attention = "eager",
    )
    for extra in ({}, {"memory": "gc"}, {"dp": 2}, {"cp": 4}):
        query = caps.Query(**{**kw, **extra})
        status, cell = caps.cell_status(query)
        assert status == "supported" and "test_gpt_oss_cp_matches_fp64_reference" in cell.parity, (
            extra,
            cell,
        )
        caps.check(query)
    for extra, match in (
        ({"memory": "unsloth_offload"}, "Unsloth checkpoint"),
        ({"fsdp2": True}, "fsdp2_cp"),
        ({"compile": "block"}, "no numeric parity"),
        ({"attention": "sdpa"}, "no numeric parity"),
        ({"mode": "qlora"}, "4-bit experts"),
        ({"cp": 1, "tp": 2, "direct_params": True}, "attention sinks aside"),
    ):
        with pytest.raises(NotImplementedError, match = match):
            caps.check(caps.Query(**{**kw, **extra}))
    # Router aux loss under cp has gloo parity for full and lora, not for expert LoRA.
    aux = caps.Query(**{**kw, "router_aux_loss": True})
    status, cell = caps.cell_status(aux)
    if expert_lora:
        assert status != "supported", cell
        with pytest.raises(NotImplementedError, match = "no numeric parity"):
            caps.check(aux)
    else:
        assert status == "supported" and (
            "test_cp_router_aux_gloo.py::test_family_router_aux_loss_under_cp_matches_one_process"
            f"[gpt_oss-{mode}-plain" in cell.parity
        ), cell
        caps.check(aux)


def test_gpt_oss_evidence_ids_are_real_parity_cases():
    import re

    parity = pytest.importorskip("tests.test_ulysses_gpt_oss")
    named = 0
    for cell in caps.CELLS:
        if cell.parity and "test_gpt_oss_cp_matches_fp64_reference[" in cell.parity:
            ids = re.search(r"\[(.*)\]", cell.parity).group(1).split("|")
            assert set(ids) <= set(parity.CASES), (cell.name, ids)
            lora = {parity.CASES[i].get("lora") for i in ids}
            assert len(lora) == 1, (cell.name, ids)
            assert {"lora": "dense", "lora+experts": "experts"}.get(
                cell.name.split(" x ")[1]
            ) in lora
            named += 1
    assert named == 3


def test_gpt_oss_pp_evidence_ids_are_real_parity_cases():
    import re

    parity = pytest.importorskip("tests.test_pp_moe_aux_off_gloo")
    named = 0
    for cell in caps.CELLS:
        if (
            cell.parity
            and "test_pp2_uncarried_moe_with_aux_off_matches_gradient_accumulation[" in cell.parity
        ):
            assert " x aux off x pp" in cell.name and "gpt_oss" in cell.name, cell.name
            ids = re.search(r"\[(.*)\]", cell.parity).group(1).split("|")
            assert set(ids) <= set(parity.CELLS), (cell.name, ids)
            assert all(parity.CELLS[i].get("lora") for i in ids), (cell.name, ids)
            experts = {bool(parity.CELLS[i].get("experts")) for i in ids}
            assert experts == {"lora+experts" in cell.name}, (cell.name, ids)
            named += 1
    assert named == 3  # lora, lora+experts, qlora


def test_unsloth_checkpoint_keeps_an_unverified_moe_row_refused_under_strict(
    clean_env, monkeypatch
):
    zoo = pytest.importorskip("unsloth_zoo.gradient_checkpointing")
    import torch.utils.checkpoint as checkpoint

    monkeypatch.setattr(checkpoint, "checkpoint", zoo.unsloth_checkpoint)
    memory = caps._memory(None, types.SimpleNamespace(gradient_checkpointing = True))
    query = caps.Query(trainer = "sft", family = "qwen3_moe", moe = True, dp = 2, memory = memory)
    assert caps.cell_status(query)[0] == "unverified"
    clean_env.setenv("UNSLOTH_PARALLEL_STRICT", "1")
    with pytest.raises(NotImplementedError, match = "MoE qwen3_moe x lora x aux off x ddp"):
        caps.check(query)


def test_tiling_is_its_own_flag():
    pytest.importorskip("unsloth_zoo.tiling_registry")
    from unsloth.tiling import tile_mlp

    model = _tiny()
    args = types.SimpleNamespace(gradient_checkpointing = True)
    assert not caps.query_from(None, None, model, args).tiled
    tile_mlp(model)
    query = caps.query_from(None, None, model, args)
    assert query.tiled and query.memory != "tiled_mlp"
    assert {"tiled_mlp", "gradient_checkpointing"} <= set(caps.check_features(query))


def test_every_feature_module_path_exists():
    import os
    import re

    root = os.path.dirname(caps.__file__)
    for feature in caps.FEATURES:
        local = feature.module.split("unsloth_zoo")[0]
        for path in re.findall(r"[\w/]+\.py", local):
            assert os.path.exists(os.path.join(root, path)), (feature.name, path)


def _swap(model, variant):
    layers = model.model.layers
    if variant == "count":
        swapper = types.SimpleNamespace(indices = [1])
        layers._unsloth_block_swap = swapper
        model._unsloth_block_swap = swapper
    elif variant == "empty":  # a swapper that swapped nothing (not auto): nothing to refuse
        layers._unsloth_block_swap = types.SimpleNamespace(indices = [])
    elif variant == "auto":
        model._unsloth_offload_layers_auto = "auto"
    elif variant == "auto_ddp":
        model._unsloth_offload_layers_auto_ddp = True
    return model


@pytest.mark.parametrize("variant", ["none", "count", "empty", "auto", "auto_ddp"])
def test_block_swap_flag_agrees_with_the_fsdp2_shard_refusal(variant):
    from unsloth.models import fsdp2_native

    model = _swap(_tiny(), variant)
    try:
        fsdp2_native._refuse_block_swap(model)
        refused = False
    except ValueError:
        refused = True
    assert caps._block_swap(model) == refused == (variant in ("count", "auto", "auto_ddp"))


@pytest.mark.parametrize("variant", ["count", "auto"])
def test_layers_swapped_before_the_layout_are_refused_before_weights_move(variant):
    model = _swap(_tiny(), variant)
    before = {n: (p.data_ptr(), p.detach().clone()) for n, p in model.named_parameters()}
    layout = ParallelLayout(tp = 2, dp = 2, world = 4, fsdp2 = True)
    with pytest.raises(NotImplementedError, match = "offload_layers installed before the layout"):
        caps.check_layout(layout, None, model, None)
    for name, param in model.named_parameters():
        assert param.data_ptr() == before[name][0] and torch.equal(param.detach(), before[name][1])
    assert "block_swap" in caps.markdown_table("features")


def test_block_swap_without_fsdp2_passes_the_rule():
    query = caps.Query(dp = 2, block_swap = True)
    assert "block_swap" in caps.check_features(query)
    caps.check(query)


@pytest.mark.parametrize(
    "layout",
    [
        dict(tp = 2),
        dict(pp = 2),
        dict(dp = 2, ep = 2, moe = True),
        dict(dp = 2, fsdp2 = True),
        dict(family = "llama", cp = 2, tp = 2, cp_backend = "ulysses"),
        dict(family = "qwen3_moe", moe = True, expert_lora = True, pp = 2, pp_schedule = "gpipe"),
        dict(family = "llama", moe = True, cp = 2, pp = 2),
    ],
)
def test_block_swap_has_the_status_of_its_layout(clean_env, layout):
    query = caps.Query(trainer = "sft", torch = (2, 13), **layout)
    swapped = dataclasses.replace(query, block_swap = True)
    assert caps.cell_status(swapped) == caps.cell_status(query)
    clean_env.setattr(caps, "SWAP_AXES", {})
    status, why = caps.cell_status(swapped)
    assert status == "unverified" and "offload_layers = 0" in why


def test_qwen3_moe_qlora_under_pp_is_supported_over_up_to_four_stages():
    kw = dict(
        trainer = "sft",
        family = "qwen3_moe",
        moe = True,
        router_aux_loss = True,
        mode = "qlora",
        pp_schedule = "gpipe",
        torch = (2, 13),
    )
    for stages in (2, 3, 4):
        caps.check(caps.Query(**kw, pp = stages))
    with pytest.raises(NotImplementedError, match = "[(]pp 5[)] does not run on this model yet"):
        caps.check(caps.Query(**kw, pp = 5))


@pytest.mark.parametrize("memory", ["none", "gc", "unsloth_offload"])
@pytest.mark.parametrize("compiled", ["eager", "block"])
@pytest.mark.parametrize("family", ["qwen3_5_moe", "qwen4_exp", "qwen4_moe", "gemma4", "nemochonk"])
def test_moe_families_train_over_two_stages_with_default_settings(family, compiled, memory):
    for kw in ({}, {"expert_lora": True}, {"mode": "qlora"}, {"router_aux_loss": True}):
        query = caps.Query(
            trainer = "sft",
            family = family,
            moe = True,
            **{"mode": "lora", **kw},
            pp = 2,
            pp_schedule = "1f1b",
            memory = memory,
            compile = compiled,
            torch = (2, 14),
        )
        status, cell = caps.cell_status(query)
        if kw.get("router_aux_loss") and not family.startswith("qwen"):
            assert status != "supported", cell
            continue
        assert status == "supported" and not cell.missing(), (family, kw, cell)
        assert f"[{family}-" in cell.parity, cell
        if compiled == "eager" and memory != "none":
            packed = caps.cell_status(dataclasses.replace(query, packing = True))[0]
            assert (packed == "supported") == (family != "nemochonk"), (family, kw)


def test_gemma4_moe_lora_under_pp_follows_its_gloo_evidence():
    kw = dict(trainer = "sft", family = "gemma4", moe = True, mode = "lora", pp = 2, pp_schedule = "1f1b")
    for extra in (
        {},
        {"multimodal": True},
    ):  # the Trainer path trains a multimodal checkpoint on text
        query = caps.Query(**{**kw, **extra})
        status, cell = caps.cell_status(query)
        assert status == "supported" and "gemma4" in cell.parity, (extra, cell)
        caps.check(query)
    query = caps.Query(**kw, router_aux_loss = True)
    assert caps.cell_status(query)[0] != "supported"


@pytest.mark.parametrize("memory", ["none", "gc", "unsloth_offload"])
@pytest.mark.parametrize("expert_lora", [False, True])
def test_deepseek_v41_lora_under_pp_follows_its_gloo_evidence(memory, expert_lora):
    import re

    # Release config keeps a vision_config; attention is windowed and eager.
    kw = dict(
        trainer = "sft",
        family = "deepseek_v41",
        moe = True,
        mode = "lora",
        multimodal = True,
        windowed = True,
        attention = "eager",
        pp = 2,
        pp_schedule = "gpipe",
        memory = memory,
        expert_lora = expert_lora,
    )
    status, cell = caps.cell_status(caps.Query(**kw))
    assert status == "supported", cell
    caps.check(caps.Query(**kw))
    parity = pytest.importorskip("tests.test_parallel_deepseek_v41_gloo")
    ids = re.search(r"\[(.*)\]", cell.parity).group(1).split("|")
    assert set(ids) <= set(parity.CELLS) and any("gc" in i for i in ids), ids
    assert all(parity.CELLS[i]["mode"] == "pp" for i in ids)
    for extra in (
        {"mode": "qlora", "pp": 5},
        {"mode": "full", "pp": 4},
        {"attention": "sdpa"},
        {"memory": "unsloth_gc"},
        {"router_aux_loss": True},
        {"cp": 2},
    ):
        assert caps.cell_status(caps.Query(**{**kw, **extra}))[0] != "supported", extra


_CP2 = dict(cp = 2, cp_backend = "ulysses")
_PP2 = dict(pp = 2, pp_schedule = "1f1b")


@pytest.mark.parametrize(
    "runs, refused",
    [
        (dict(_CP2, family = "qwen3_moe"), dict(family = "glm4_moe")),
        (dict(_PP2, family = "qwen3_moe"), dict(family = "glm4_moe")),
        (dict(_CP2, family = "nemochonk"), dict(mode = "full")),
        (dict(_PP2, family = "nemochonk"), dict(mode = "full")),
        (dict(_CP2, family = "qwen3_moe"), dict(cp = 8)),
        (dict(_PP2, family = "qwen3_moe"), dict(pp = 5)),
        (dict(_PP2, family = "deepseek_v41"), dict(family = "glm4_moe")),
    ],
)
def test_moe_dpo_in_4bit_outside_the_measured_cells_stays_refused(runs, refused):
    query = caps.Query(trainer = "dpo", moe = True, mode = "qlora", torch = (2, 14), **runs)
    caps.check(query)
    with pytest.raises(NotImplementedError, match = "does not run on this model"):
        caps.check(dataclasses.replace(query, **refused))


@pytest.mark.parametrize("mode", ["lora", "qlora"])
def test_deepseek_v41_rl_over_stages_runs_dpo_and_grpo_without_another_layout(mode):
    query = caps.Query(
        **_PP2,
        family = "deepseek_v41",
        moe = True,
        mode = mode,
        attention = "eager",
        torch = (2, 14),
    )
    for trainer in ("dpo", "grpo"):
        asked = dataclasses.replace(query, trainer = trainer)
        caps.check(asked)
        caps.check(dataclasses.replace(asked, pp = 4))
        for layout in (dict(dp = 2), dict(ep = 2), dict(dp = 2, ep = 2), dict(tp = 2), dict(pp = 5)):
            with pytest.raises(NotImplementedError):
                caps.check(dataclasses.replace(asked, **layout))
    for trainer in ("kto", "orpo", "other_rl"):
        with pytest.raises(NotImplementedError):
            caps.check(dataclasses.replace(query, trainer = trainer))


def test_the_table_calls_deepseek_v41_eager_where_its_layers_never_compile():
    from unsloth.models._block_compile import _SKIP

    assert "DeepseekV41DecoderLayer" in _SKIP
    block = [c for c in caps.CELLS if c.match.get("compile") == ("block",)]
    ours = [c for c in block if "deepseek_v41" in c.match.get("family", ())]
    assert ours and all("deepseek_v41 layers run eager" in c.compile for c in ours)
    assert not any("run eager" in (c.compile or "") for c in caps.CELLS if c not in ours)


@pytest.mark.parametrize("trainer", ["sft", "dpo", "grpo"])
@pytest.mark.parametrize("family", ["qwen3_moe", "qwen4_exp", "gemma4", "deepseek_v41"])
@pytest.mark.parametrize(
    "layout",
    [_PP2, dict(_CP2, compile = "eager"), dict(_CP2, compile = "block")],
    ids = ["pp2", "cp2-eager", "cp2-block"],
)
def test_moe_full_finetuning_over_two_cards_follows_its_runs(layout, family, trainer):
    query = caps.Query(
        trainer = trainer, family = family, moe = True, mode = "full", torch = (2, 14), **layout
    )
    assert caps.cell_status(query)[0] == "supported"
    caps.check(query)
    more = dict(pp = 4) if "pp" in layout else dict(cp = 4)
    if trainer != "sft":
        with pytest.raises(NotImplementedError, match = "does not run on this model"):
            caps.check(dataclasses.replace(query, **more))
    with pytest.raises(NotImplementedError, match = "does not run on this model"):
        caps.check(dataclasses.replace(query, family = "nemochonk"))


@pytest.mark.parametrize("layout", [dict(dp = 2), dict(ep = 2), dict(dp = 2, ep = 2)])
@pytest.mark.parametrize("trainer", ["sft", "dpo", "grpo"])
def test_moe_cp_with_replicas_or_expert_parallel_follows_its_runs(trainer, layout):
    query = caps.Query(
        **_CP2, trainer = trainer, family = "nemochonk", moe = True, mode = "qlora", torch = (2, 14)
    )
    asked = dataclasses.replace(query, **layout)
    status, cell = caps.cell_status(asked)
    assert status == "supported", cell
    assert "test_context_parallel_with_replicas_or_expert_parallel" in cell.parity
    caps.check(asked)
    with pytest.raises(NotImplementedError, match = "does not run on this model"):
        caps.check(dataclasses.replace(asked, family = "glm4_moe"))


@pytest.mark.parametrize(
    "layout", [{}, dict(dp = 2), dict(dp = 2, ep = 2)], ids = ["pp2", "dp2_pp2", "ep2_pp2"]
)
@pytest.mark.parametrize("trainer", ["sft", "dpo", "grpo", "kto", "orpo"])
@pytest.mark.parametrize("mode", ["lora", "qlora"])
def test_moe_pp_with_replicas_or_expert_parallel_follows_its_runs(mode, trainer, layout):
    query = caps.Query(
        **_PP2, trainer = trainer, family = "nemochonk", moe = True, mode = mode, torch = (2, 14), **layout
    )
    status, cell = caps.cell_status(query)
    assert status == "supported", cell
    caps.check(query)
    for refused in (dict(family = "glm4_moe"), dict(mode = "full"), dict(trainer = "other_rl")):
        with pytest.raises(NotImplementedError, match = "does not run on this model"):
            caps.check(dataclasses.replace(query, **refused))


@pytest.mark.parametrize("mode", ["lora", "qlora"])
@pytest.mark.parametrize(
    "trainer, layout",
    [("kto", {}), ("orpo", {})]
    + [
        (trainer, layout)
        for trainer in ("dpo", "grpo", "kto", "orpo")
        for layout in (dict(dp = 2), dict(dp = 2, ep = 2))
    ],
)
def test_deepseek_v41_preference_layouts_without_a_run_stay_refused(mode, trainer, layout):
    query = caps.Query(
        **_PP2, trainer = trainer, family = "deepseek_v41", moe = True, mode = mode, torch = (2, 14), **layout
    )
    with pytest.raises(NotImplementedError, match = "does not run on this model"):
        caps.check(query)


def test_kto_and_orpo_have_their_own_name_and_keep_the_cells_of_the_other_trainers():
    kinds = {}
    for name in ("KTOTrainer", "ORPOTrainer", "CPOTrainer", "DPOTrainer"):
        kinds[name] = caps._trainer_kind(type("Unsloth" + name, (type(name, (), {}),), {}))
    assert list(kinds.values()) == ["kto", "orpo", "other_rl", "dpo"]
    for cell in caps.CELLS:
        if "other_rl" in cell.match.get("trainer", ()):
            values = {k: v[0] for k, v in cell.match.items()}
            fits = [
                cell.covers(caps.Query(**{**values, "trainer": t, "torch": (2, 14)}))
                for t in ("kto", "orpo", "other_rl")
            ]
            assert fits == [True] * 3, cell.name


def test_a_refused_orpo_router_loss_names_a_switch_its_config_has():
    from types import SimpleNamespace

    text = dict(num_experts = 4, model_type = "qwen3_moe", router_aux_loss_coef = 0.01)
    on, off = (
        SimpleNamespace(config = SimpleNamespace(**text, output_router_logits = flag))
        for flag in (True, False)
    )
    orpo = type("ORPOTrainer", (), {})
    layout = SimpleNamespace(pp = 2, schedule = "1f1b")
    asked = caps.query_from(layout, orpo, on, SimpleNamespace())
    assert (
        asked.router_aux_loss
        and not caps.query_from(layout, orpo, off, SimpleNamespace()).router_aux_loss
    )
    asked = dataclasses.replace(asked, mode = "qlora", torch = (2, 14))
    with pytest.raises(
        NotImplementedError, match = "ORPO with .*model.config.output_router_logits = False"
    ):
        caps.check(asked)
    caps.check(dataclasses.replace(asked, router_aux_loss = False))


@pytest.mark.parametrize(
    "asked, words",
    [
        (dict(dp = 4), "SFT with context parallel (dp 4 x cp 2) .* runs with the layout dp 2 x cp 2"),
        (dict(cp = 8), "SFT with context parallel (cp 8) .* runs with the layout cp"),
        (dict(dp = 2, fsdp2 = True), "(dp 2 x cp 2, FSDP2) .* runs with the layout dp 2 x cp 2[.]"),
        (dict(dp = 2, trainer = "other_rl"), "this trainer with .* runs with SFTTrainer[.]"),
        (
            dict(cp = 4, mode = "full"),
            "runs with LoRA instead of full finetuning|run it without context parallel",
        ),
    ],
)
def test_a_refused_moe_layout_names_the_layout_that_runs(asked, words):
    kw = dict(_CP2, trainer = "sft", family = "nemochonk", moe = True, mode = "qlora", torch = (2, 14))
    words = words.replace("(", "[(]").replace(")", "[)]")
    with pytest.raises(NotImplementedError, match = words):
        caps.check(caps.Query(**{**kw, **asked}))


def test_native_port_attention_is_not_the_fast_kernels():
    native = type("DeepseekV41Attention", (torch.nn.Module,), {"forward": lambda self, x: x})
    native.forward.__module__ = "unsloth.models.deepseek_v41.modeling"
    fast = type("LlamaAttention", (torch.nn.Module,), {"forward": lambda self, x: x})
    fast.forward.__module__ = "unsloth.models.llama"
    assert not caps._kernels(torch.nn.Sequential(native()))
    assert caps._kernels(torch.nn.Sequential(fast()))


_LEGACY_LAYOUTS = {
    "pp2_x_tp2": (dict(pp = 2, tp = 2, pp_schedule = "1f1b"), "pp x tp"),
    "pp2_x_ddp2": (dict(pp = 2, dp = 2, pp_schedule = "1f1b"), "pp x dp (DDP)"),
    "pp2_x_fsdp2_dp2": (dict(pp = 2, dp = 2, fsdp2 = True, pp_schedule = "1f1b"), "pp x dp (native FSDP2)"),
    "ddp2_x_tp2": (dict(dp = 2, tp = 2), "dp x tp (DDP)"),
    "fsdp2_dp2_x_tp2": (dict(dp = 2, tp = 2, fsdp2 = True), "dp (native FSDP2) x tp"),
}


def _legacy(layout, **kw):
    base = dict(trainer = "trainer", family = "llama", mode = "lora", attention = "eager", torch = (2, 14))
    base.update(_LEGACY_LAYOUTS[layout][0])
    base.update(kw)
    return caps.Query(**base)


def _cited(text):
    import re
    return re.findall(r"(tests/[\w/]+\.py)::(\w+)(?:\[([^\]]*)\])?", text)


@pytest.mark.parametrize("layout", sorted(_LEGACY_LAYOUTS))
def test_legacy_layout_cell_is_supported_under_strict(layout, clean_env):
    status, cell = caps.cell_status(_legacy(layout))
    assert status == "supported", cell
    assert cell.name.startswith(_LEGACY_LAYOUTS[layout][1]) and not cell.missing(), cell.name
    assert cell.compile == "eager: no compiled region"
    assert _cited(cell.parity) and _cited(cell.engagement)
    clean_env.setenv("UNSLOTH_PARALLEL_STRICT", "1")
    caps.check(_legacy(layout))


@pytest.mark.parametrize("layout", sorted(_LEGACY_LAYOUTS))
def test_legacy_layout_cell_cites_real_test_ids(layout):
    import os
    import re

    _, cell = caps.cell_status(_legacy(layout))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cited = _cited(" ".join((cell.parity, cell.engagement, cell.note)))
    assert len(cited) >= 2, cited
    for path, name, params in cited:
        source = open(os.path.join(root, path), encoding = "utf-8").read()
        assert re.search(rf"^def {name}\(", source, re.M), (path, name)
        for param in filter(None, (params or "").split("|")):
            assert f'"{param}"' in source, (path, name, param)


@pytest.mark.parametrize(
    "kw",
    [
        {"moe": True},
        {"packing": True},
        {"compile": "block"},
        {"cp": 4, "cp_backend": "ulysses"},
        {"trainer": "sft"},
        {"family": "qwen3"},
        {"attention": "sdpa"},
        {"memory": "gc"},
        {"mode": "qlora"},
        {"kernels": True},
        {"vllm": True},
    ],
    ids = lambda kw: "-".join(f"{k}={v}" for k, v in kw.items()),
)
@pytest.mark.parametrize("layout", sorted(_LEGACY_LAYOUTS))
def test_legacy_layout_just_outside_its_cell_is_refused_under_strict(layout, kw, clean_env):
    assert caps.cell_status(_legacy(layout, **kw))[0] != "supported"
    clean_env.setenv("UNSLOTH_PARALLEL_STRICT", "1")
    with pytest.raises(NotImplementedError):
        caps.check(_legacy(layout, **kw))


@pytest.mark.parametrize(
    "layout, kw",
    [
        ("pp2_x_tp2", {"tp": 4}),
        ("pp2_x_ddp2", {"pp": 4}),
        ("pp2_x_fsdp2_dp2", {"pp_schedule": "gpipe"}),
        ("ddp2_x_tp2", {"dp": 4}),
        ("fsdp2_dp2_x_tp2", {"pp": 2, "pp_schedule": "1f1b"}),
    ],
)
def test_legacy_layout_sizes_outside_the_measured_ones_are_refused_under_strict(
    layout, kw, clean_env
):
    assert caps.cell_status(_legacy(layout, **kw))[0] != "supported"
    clean_env.setenv("UNSLOTH_PARALLEL_STRICT", "1")
    with pytest.raises(NotImplementedError):
        caps.check(_legacy(layout, **kw))


@pytest.mark.parametrize("layout", sorted(_LEGACY_LAYOUTS))
def test_legacy_layout_through_query_from_reaches_its_cell(layout, clean_env):
    import transformers
    from peft import LoraConfig, get_peft_model

    config = transformers.LlamaConfig(
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        vocab_size = 64,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = get_peft_model(
        transformers.LlamaForCausalLM(config), LoraConfig(r = 4, target_modules = "all-linear")
    )
    kw = _LEGACY_LAYOUTS[layout][0]
    layout_ns = types.SimpleNamespace(
        dp = kw.get("dp", 1),
        tp = kw.get("tp", 1),
        pp = kw.get("pp", 1),
        cp = 1,
        fsdp2 = kw.get("fsdp2", False),
        cp_backend = None,
        schedule = "1f1b",
    )
    args = types.SimpleNamespace(gradient_checkpointing = False, optim = "adamw_torch")
    query = caps.query_from(layout_ns, transformers.Trainer, model, args)
    status, cell = caps.cell_status(query)
    assert status == "supported", (cell, query)
    assert cell.name.startswith(_LEGACY_LAYOUTS[layout][1])
    clean_env.setenv("UNSLOTH_PARALLEL_STRICT", "1")
    caps.check_layout(layout_ns, transformers.Trainer, model, args)


def _qwen4_exp_pp(**kw):
    base = dict(
        trainer = "sft",
        family = "qwen4_exp",
        moe = True,
        hybrid = True,
        multimodal = True,
        mode = "lora",
        expert_lora = True,
        pp = 2,
        pp_schedule = "1f1b",
        compile = "block",
        torch = (2, 13),
    )
    base.update(kw)
    return caps.Query(**base)


@pytest.mark.parametrize("schedule", ["1f1b", "gpipe"])
def test_qwen4_exp_pp_under_block_compile_follows_its_2xt4_evidence(schedule, clean_env):
    query = _qwen4_exp_pp(pp_schedule = schedule)
    status, cell = caps.cell_status(query)
    assert (
        status == "supported" and cell.name.endswith(", block compile") and not cell.missing()
    ), cell
    assert "tests/test_pp_moe_families_gloo.py" in cell.parity
    assert cell.compile.startswith("tests/test_pp_block_compile_qwen4exp_nccl.py::"), cell.compile
    clean_env.setenv("UNSLOTH_PARALLEL_STRICT", "1")
    caps.check(query)
    status, eager = caps.cell_status(_qwen4_exp_pp(pp_schedule = schedule, compile = "eager"))
    assert status == "supported" and eager.compile.startswith("eager:"), eager


@pytest.mark.parametrize(
    "kw",
    [
        {"torch": (2, 12)},
        {"pp": 4},
        {"mode": "full"},
        {"family": "deepseek_v41", "attention": "eager"},
    ],
)
def test_qwen4_exp_pp_under_block_compile_outside_the_measured_cell_stays_refused(kw, clean_env):
    query = _qwen4_exp_pp(**kw)
    assert caps.cell_status(query)[0] != "supported", kw
    with pytest.raises(NotImplementedError):
        caps.check(query)
