# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DPO and GRPO under Ulysses context parallel, alone and composed with tensor / data parallel on one mesh, through
FastLanguageModel and Unsloth's compiled trainers (gloo CPU ranks), vs the same script in one process: losses,
the first step's gradients and the adapter after two optimizer steps (tests/_cp_tp_rl_worker.py)."""

import importlib.metadata
import json
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cp_tp_rl_worker.py")
# Up to three training runs in one test: a busy runner needs more than CI's 330 s.
pytestmark = pytest.mark.timeout(900)
LAYERS = 2
_MOE = ("mm:gemma4_moe", "mm:qwen4_moe", "mm:qwen4_exp", "nemochonk", "deepseek_v41")
# (compiled layers of one process, of every context parallel rank); None: not compared, the attention stays eager.
# Qwen4 has 3 layers here: context parallel leaves the n-gram table layer and the indexer layer out of block compile.
COMPILED = {
    "mm:qwen4_moe": (3, 1),
    "mm:qwen4_exp": (3, 1),
    "nemochonk": (None, 0),
    "deepseek_v41": (None, 0),
}


def _run(tmp, kind, per_device, arch, world, layout, **run):
    from tests._rendezvous_port import free_port

    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        UNSLOTH_IS_PRESENT = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp / f"compiled_{kind}_{world}"),
    )
    if layout:
        env["UNSLOTH_PARALLEL"] = layout
    command = [sys.executable]
    if world > 1:
        command += ["-m", "torch.distributed.run", "--nproc-per-node", str(world)]
        command += ["--master-port", str(free_port())]
    command += [
        WORKER,
        str(tmp),
        ROOT,
        kind,
        str(per_device),
        arch,
        json.dumps(run),
    ]
    proc = subprocess.run(
        command, env = env, cwd = str(tmp), capture_output = True, text = True, timeout = 900
    )
    log = proc.stdout + proc.stderr
    # A rank's own traceback comes first, the launcher's last.
    assert proc.returncode == 0, f"{layout}\n" + log[max(0, log.find("Traceback")) :][:8000]
    return [
        torch.load(tmp / f"{kind}_{world}_{rank}.pt", weights_only = False) for rank in range(world)
    ]


def _more_compiling(used, alone, kept_eager):
    """A break and a recompile each make one more graph, so count them together. The MoE block of a layer that context
    parallel keeps eager compiles on its own, with breaks at its edges: there the graphs and recompiles count."""
    # Packed rows on the CPU: the lengths and their device copy are one tensor from the second batch on, which traces
    # the layer once more. CUDA ranks hold two tensors.
    same = sum("Duplicate tensors" in reason for reason in used["recompile_reasons"])
    breaks = min(same, used["graph_breaks"] - alone["graph_breaks"]) if same else 0
    used = dict(
        used,
        recompiles = used["recompiles"] - same,
        unique_graphs = used["unique_graphs"] - same,
        graph_breaks = used["graph_breaks"] - max(breaks, 0),
    )
    if kept_eager:
        return any(used[k] > alone[k] for k in ("unique_graphs", "recompiles"))
    pieces = [x["graph_breaks"] + x["recompiles"] for x in (used, alone)]
    return pieces[0] > pieces[1] or used["unique_graphs"] > alone["unique_graphs"]


def _close(
    got,
    want,
    what,
    near_zero = False,
):
    # near_zero: rounding that depends on the CPU shows in the smallest gradients, and Adam turns the rounding of a
    # gradient near zero into a whole step of that weight. So whole tensors are compared, and later losses less closely.
    assert got["losses"][0] == pytest.approx(want["losses"][0], rel = 1e-4, abs = 2e-6), what
    later = 2e-3 if near_zero else 1e-4
    assert got["losses"] == pytest.approx(want["losses"], rel = later, abs = 2e-6), what
    for part, atol in (("grads", 1e-6), ("state", 1e-5)):
        assert set(got[part]) == set(want[part]) and got[part], (what, part)
        for key, value in got[part].items():
            if near_zero:
                moved = float(
                    (value - want[part][key]).norm() / want[part][key].norm().clamp_min(1e-9)
                )
                assert moved < (5e-2 if part == "state" else 2e-3), (what, part, key, moved)
                continue
            torch.testing.assert_close(
                value,
                want[part][key],
                rtol = 1e-3,
                atol = atol,
                msg = lambda why, key = key, part = part: f"{what} {part} {key}: {why}",
            )


@pytest.fixture(scope = "module")
def reference(tmp_path_factory):
    """(kind, arch, batch) -> (directory with the shared tiny model, the one-process result)."""
    made = {}

    def get(kind, arch, batch, **run):
        key = (kind, arch, batch, json.dumps(run))
        if key not in made:
            tmp = tmp_path_factory.mktemp(f"{kind}_{arch}_{batch}")
            made[key] = (tmp, _run(tmp, kind, batch, arch, 1, None, **run)[0])
        return made[key]

    return get


def _check(reference, kind, arch, world, layout, cp, tp, dp, **run):
    if kind == "grpo" and tuple(map(int, importlib.metadata.version("trl").split(".")[:2])) < (
        0,
        24,
    ):
        pytest.skip(reason = "GRPO context parallelism needs TRL >= 0.24 and is refused below it")
    # GRPO with one group per cp peer: each peer generates its own share, then all of them score every row.
    batch = 4
    compiled = run.pop("compile", False)
    tmp, one = reference(kind, arch, batch * dp, **run)
    assert max(one["seen"]) > 0 and one["cp_group"] is None and one["exchanges"] == 0
    alone, split = COMPILED.get(arch, (LAYERS, LAYERS))
    if arch in _MOE:
        assert one["ran"]["expert_lora"], one["ran"]
    if compiled and alone is not None:
        _, single = reference(kind, arch, batch * dp, compile = True, **run)
        assert single["blocks_compiled"] == alone and single["compile"]["unique_graphs"] > 0
        _close(single, one, "one process, compiled")
    results = _run(tmp, kind, batch, arch, world, layout, compile = compiled, **run)
    for res in (one, *results):
        asked, ran = res["layer_runs"]["asked"], res["layer_runs"]["ran"]
        assert ran > asked > 0 if run.get("gc") else asked == 0, (res["ran"], asked, ran)
    for rank, res in enumerate(results):
        assert res["is_tp"] == (tp > 1)
        # Mesh order (dp, cp, tp): cp peers are tp ranks apart.
        first = rank - rank % (cp * tp) + rank % tp
        assert res["cp_group"] == [first + tp * i for i in range(cp)], (rank, res["cp_group"])
        assert res["exchanges"] >= LAYERS * 2, (rank, res["exchanges"])
        assert res["total_batch"] == batch * dp
        # The adapter layer and the base layer in it are both a Linear4bit.
        assert res["four_bit"] == one["four_bit"] == (14 * LAYERS if run.get("four") else 0)
        ran = "block" if compiled and arch != "deepseek_v41" else "eager"
        assert res["ran"] == dict(one["ran"], compile = ran)
        if compiled:
            assert res["blocks_compiled"] == split, (rank, res["blocks_compiled"])
            if alone is not None:
                work, bar = res["compile"], single["compile"]
                assert not _more_compiling(work, bar, split < alone), json.dumps(
                    [rank, work, bar], indent = 1
                )
        if kind != "grpo":
            if run.get("args", {}).get("packing"):
                # One process keeps the packed rows apart; context parallel cuts them as one long row.
                assert 0 < max(res["seen"]) < batch * max(one["seen"]) // cp
            elif dp == 1:
                # DeepSeek-V4.1 pools pairs of tokens: a shard holds whole pairs.
                align = 2 if arch == "deepseek_v41" else 1
                shards = {-(-n // (cp * align)) * align for n in one["seen"]}
                assert res["seen"] == sorted(shards), (rank, res["seen"])
        else:
            assert res["seen"] and max(res["seen"]) <= 6, (
                rank,
                res["seen"],
            )  # half of 3 + 8 tokens
            assert res["generated"] == [batch // cp] * 2, (rank, res["generated"])
            assert res["rewarded"] == [batch] * 2, (rank, res["rewarded"])
        _close(res, one, (layout, rank), near_zero = arch == "deepseek_v41")
    if kind == "grpo":
        assert results[0]["metrics"] == pytest.approx(one["metrics"], rel = 1e-5)


@pytest.mark.parametrize("kind", ["dpo", "grpo"])
@pytest.mark.parametrize(
    "world, layout, cp, tp, dp",
    [
        (2, "cp=2", 2, 1, 1),
        (4, "dp=2,cp=2", 2, 1, 2),
        (4, "tp=2,cp=2", 2, 2, 1),
        (8, "dp=2,tp=2,cp=2", 2, 2, 2),
    ],
    ids = ["cp2", "dp2_cp2", "cp2_tp2", "dp2_cp2_tp2"],
)
def test_rl_layouts_match_one_process(reference, kind, world, layout, cp, tp, dp):
    _check(reference, kind, "Qwen3", world, layout, cp, tp, dp)


@pytest.mark.parametrize("kind", ["dpo", "grpo"])
@pytest.mark.parametrize("arch", ["Llama", "Mistral", "Gemma2", "Qwen3Moe"])
def test_rl_context_parallel_on_other_hf_attention_matches_one_process(reference, kind, arch):
    if arch.endswith("Moe") and int(importlib.metadata.version("transformers").split(".")[0]) < 5:
        pytest.skip(reason = "Ulysses cp refuses per-expert MoE modules (transformers 4.x)")
    _check(reference, kind, arch, 2, "cp=2", 2, 1, 1)


_DEFAULTS = {
    "eager": {},
    "eager-router_loss": dict(args = dict(router_aux_loss_coef = 0.5)),
    "block-unsloth_gc": dict(compile = True, gc = "unsloth"),
    "block-router_loss": dict(compile = True, gc = "unsloth", args = dict(router_aux_loss_coef = 0.5)),
    "eager-packed": dict(gc = "unsloth", args = dict(packing = True)),
    "block-packed": dict(compile = True, args = dict(packing = True)),
    "block-packed-router_loss": dict(
        compile = True, gc = "unsloth", args = dict(packing = True, router_aux_loss_coef = 0.5)
    ),
}


@pytest.mark.parametrize("run", list(_DEFAULTS))
@pytest.mark.parametrize("kind", ["sft", "dpo", "grpo"])
@pytest.mark.parametrize(
    "arch",
    [
        "mm:gemma3",
        "mm:gemma4_unified",
        "mm:gemma4_moe",
        "mm:muse_glimmer",
        "mm:qwen3_5",
        "mm:qwen4_moe",
        "mm:qwen4_exp",
        "Qwen3Moe",
        "nemochonk",
        "deepseek_v41",
    ],
)
def test_context_parallel_on_vision_language_and_moe_models_matches_one_process(
    reference, arch, kind, run
):
    transformers = pytest.importorskip("transformers")
    needs = {
        "mm:gemma4_unified": "Gemma4UnifiedConfig",
        "mm:gemma4_moe": "Gemma4Config",
        "mm:muse_glimmer": "MuseGlimmerConfig",
        "mm:qwen3_5": "Qwen3_5Config",
        "mm:qwen4_moe": "Qwen4MoeConfig",
        "mm:qwen4_exp": "Qwen4ExpConfig",
        "Qwen3Moe": "Gemma4Config",  # stacked experts: transformers 5.x
    }.get(arch)
    if needs and not hasattr(transformers, needs):
        pytest.skip(reason = f"{arch} needs a newer transformers")
    if arch == "mm:gemma3" and kind != "grpo" and not hasattr(transformers, "Gemma4Config"):
        # 4.x: SFT is refused (its forward takes no num_items_in_batch), and that TRL's DPO wants images in every row.
        pytest.skip(reason = "Gemma 3 text rows through the vision model need transformers 5")
    if "packed" in run and (
        kind != "sft" or arch in ("mm:qwen4_moe", "mm:qwen4_exp", "nemochonk", "deepseek_v41")
    ):
        pytest.skip(
            reason = "TRL packs rows in SFTTrainer only; these models' rows stay unpacked under cp"
        )
    if run.startswith("eager") and kind != "dpo":
        pytest.skip(reason = "without block compile: DPO only, to save CI time")
    if run.endswith("router_loss") and (
        kind == "grpo" or arch not in ("mm:qwen4_moe", "mm:qwen4_exp", "Qwen3Moe")
    ):
        pytest.skip(reason = "SFT and DPO of the families with a router loss")
    _check(reference, kind, arch, 2, "cp=2", 2, 1, 1, **_DEFAULTS[run])


_RUNS = {
    "lora-block": dict(compile = True),
    "qlora-block-unsloth_gc": dict(four = True, compile = True, gc = "unsloth"),
    "qlora-eager": dict(four = True),
    "qlora-eager-packed": dict(four = True, args = dict(packing = True)),
    "qlora-block-packed": dict(four = True, compile = True, args = dict(packing = True)),
    "full-block": dict(full = True, compile = True),
    "full-eager-unsloth_gc": dict(full = True, gc = "unsloth"),
}


@pytest.mark.parametrize("run", list(_RUNS))
@pytest.mark.parametrize("kind", ["sft", "dpo", "grpo"])
def test_cp_x_tp_training_modes_match_one_process(reference, kind, run):
    if run.endswith("packed") and kind != "sft":
        pytest.skip(reason = "TRL packs rows in SFTTrainer only")
    run = _RUNS[run]
    if run.get("four"):
        pytest.importorskip("bitsandbytes")
    _check(reference, kind, "Qwen3", 4, "tp=2,cp=2", 2, 2, 1, **run)
