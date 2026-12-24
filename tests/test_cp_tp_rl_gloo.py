# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DPO and GRPO under Ulysses context parallel, alone and with data parallel, through
FastLanguageModel and Unsloth's compiled trainers (gloo CPU ranks), vs the same script in one process: losses,
the first step's gradients and the adapter after two optimizer steps (tests/_cp_tp_rl_worker.py)."""

import importlib.metadata
import json
import os
import subprocess
import sys

import pytest
import torch

from unsloth.utils.compile_counters import not_above

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cp_tp_rl_worker.py")
LAYERS = 2
_MOE = ("mm:gemma4_moe",)  # LoRA on the experts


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


def _more_compiling(used, alone):
    """A break and a recompile each make one more graph: count what is compiled in all."""
    if not not_above(used, alone):
        return False
    pieces = [x["graph_breaks"] + x["recompiles"] for x in (used, alone)]
    return pieces[0] > pieces[1] or used["unique_graphs"] > alone["unique_graphs"]


def _close(got, want, what):
    assert got["losses"] == pytest.approx(want["losses"], rel = 1e-4, abs = 2e-6), what
    for part, atol in (("grads", 1e-6), ("state", 1e-5)):
        assert set(got[part]) == set(want[part]) and got[part], (what, part)
        for key, value in got[part].items():
            torch.testing.assert_close(
                value, want[part][key], rtol = 1e-3, atol = atol, msg = f"{what} {part} {key}"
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
    # GRPO with one group per cp peer: each peer generates its own share, then all of them score every row.
    batch = 4
    compiled = run.pop("compile", False)
    tmp, one = reference(kind, arch, batch * dp, **run)
    assert max(one["seen"]) > 0 and one["cp_group"] is None and one["exchanges"] == 0
    if arch in _MOE:
        assert one["ran"]["expert_lora"], one["ran"]
    if compiled:
        _, single = reference(kind, arch, batch * dp, compile = True, **run)
        assert single["blocks_compiled"] == LAYERS and single["compile"]["unique_graphs"] > 0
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
        assert res["ran"] == dict(one["ran"], compile = "block" if compiled else "eager")
        if compiled:
            assert res["blocks_compiled"] == LAYERS, (rank, res["blocks_compiled"])
            work, bar = res["compile"], single["compile"]
            assert not _more_compiling(work, bar), json.dumps([rank, work, bar], indent = 1)
        if kind != "grpo":
            if run.get("args", {}).get("packing"):
                # One process keeps the packed rows apart; context parallel cuts them as one long row.
                assert 0 < max(res["seen"]) < batch * max(one["seen"]) // cp
            elif dp == 1:
                assert res["seen"] == sorted({-(-n // cp) for n in one["seen"]}), (
                    rank,
                    res["seen"],
                )
        else:
            assert res["seen"] and max(res["seen"]) <= 6, (
                rank,
                res["seen"],
            )  # half of 3 + 8 tokens
            assert res["generated"] == [batch // cp] * 2, (rank, res["generated"])
            assert res["rewarded"] == [batch] * 2, (rank, res["rewarded"])
        _close(res, one, (layout, rank))
    if kind == "grpo":
        assert results[0]["metrics"] == pytest.approx(one["metrics"], rel = 1e-5)


@pytest.mark.parametrize("kind", ["dpo", "grpo"])
@pytest.mark.parametrize(
    "world, layout, cp, tp, dp",
    [
        (2, "cp=2", 2, 1, 1),
        (4, "dp=2,cp=2", 2, 1, 2),
    ],
    ids = ["cp2", "dp2_cp2"],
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
    "block-unsloth_gc": dict(compile = True, gc = "unsloth"),
    "eager-packed": dict(gc = "unsloth", args = dict(packing = True)),
    "block-packed": dict(compile = True, args = dict(packing = True)),
}


@pytest.mark.parametrize("run", list(_DEFAULTS))
@pytest.mark.parametrize("kind", ["sft", "dpo", "grpo"])
@pytest.mark.parametrize(
    "arch", ["mm:gemma3", "mm:gemma4_unified", "mm:gemma4_moe", "mm:muse_glimmer", "Qwen3Moe"]
)
def test_context_parallel_on_vision_language_and_moe_models_matches_one_process(
    reference, arch, kind, run
):
    transformers = pytest.importorskip("transformers")
    needs = {
        "mm:gemma4_unified": "Gemma4UnifiedConfig",
        "mm:gemma4_moe": "Gemma4Config",
        "mm:muse_glimmer": "MuseGlimmerConfig",
        "Qwen3Moe": "Gemma4Config",  # stacked experts: transformers 5.x
    }.get(arch)
    if needs and not hasattr(transformers, needs):
        pytest.skip(reason = f"{arch} needs a newer transformers")
    if arch == "mm:gemma3" and kind != "grpo" and not hasattr(transformers, "Gemma4Config"):
        # 4.x: SFT is refused (its forward takes no num_items_in_batch), and that TRL's DPO wants images in every row.
        pytest.skip(reason = "Gemma 3 text rows through the vision model need transformers 5")
    if run.endswith("packed") and kind != "sft":
        pytest.skip(reason = "TRL packs rows in SFTTrainer only")
    _check(reference, kind, arch, 2, "cp=2", 2, 1, 1, **_DEFAULTS[run])
