# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.metadata
import json
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cp_tp_rl_worker.py")
# Up to 3 training runs per test may top CI's 330 s.
pytestmark = pytest.mark.timeout(900)
LAYERS = 2
_MOE = (
    "mm:gemma4_moe",
    "mm:qwen3_5_moe",
    "mm:qwen4_moe",
    "mm:qwen4_exp",
    "Qwen3Moe",
    "nemochonk",
    "deepseek_v41",
)
# (one process, each cp rank) compiled layers; None: uncompared.
COMPILED = {
    "mm:qwen4_moe": (3, 1),
    "mm:qwen4_exp": (3, 1),
    "nemochonk": (None, 0),
    "deepseek_v41": (None, 0),
}


def _run(
    tmp,
    kind,
    per_device,
    arch,
    world,
    layout,
    launch = None,
    **run,
):
    """`launch` runs the ranks in place of torchrun: (args, env, cwd, world, port) to (exit code, log)."""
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
    if run.get("four"):
        env["UNSLOTH_CPU_BF16"] = (
            "0"  # else 4-bit experts compute in bf16: rounding past the limits
        )
        env["UNSLOTH_NF4_HYBRID_EXPERTS_ONLY"] = "1"
    if layout:
        env["UNSLOTH_PARALLEL"] = layout
    args = [
        str(tmp),
        ROOT,
        kind,
        str(per_device),
        arch,
        json.dumps(run),
    ]
    port = free_port() if world > 1 else None
    if launch is not None:
        code, log = launch(args, env, tmp, world, port)
    else:
        command = [sys.executable]
        if world > 1:
            command += ["-m", "torch.distributed.run", "--nproc-per-node", str(world)]
            command += ["--master-port", str(port)]
        proc = subprocess.run(
            [*command, WORKER, *args],
            env = env,
            cwd = str(tmp),
            capture_output = True,
            text = True,
            timeout = 900,
        )
        code, log = proc.returncode, proc.stdout + proc.stderr
    start = max(0, log.find("Timeout (") if "Timeout (" in log else log.find("Traceback"))
    assert code == 0, f"{layout}\n" + log[start:][:8000]
    return [
        torch.load(tmp / f"{kind}_{world}_{rank}.pt", weights_only = False) for rank in range(world)
    ]


def _more_compiling(used, alone, kept_eager):
    """Eager MoE blocks compile alone: count graphs and recompiles together."""
    # CPU packed rows retrace once; CUDA doesn't.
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
    # Adam amplifies CPU rounding on near-zero gradients.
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
    made = {}

    def get(kind, arch, batch, **run):
        key = (kind, arch, batch, json.dumps(run))
        if key not in made:
            tmp = tmp_path_factory.mktemp(f"{kind}_{arch}_{batch}")
            made[key] = (tmp, _run(tmp, kind, batch, arch, 1, None, **run)[0])
        return made[key]

    return get


def _skip_grpo_below_trl_0_24():
    if tuple(map(int, importlib.metadata.version("trl").split(".")[:2])) < (0, 24):
        pytest.skip(reason = "GRPO context parallelism needs TRL >= 0.24 and is refused below it")


def _check(reference, kind, arch, world, layout, cp, tp, dp, **run):
    if kind == "grpo":
        _skip_grpo_below_trl_0_24()
    batch = run.pop("batch", 4)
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
        if arch in _MOE and run.get("four"):
            kept = [(r["four_bit"], r["four_bit_experts"]) for r in (one, res)]
            assert kept[0] == kept[1] and any(kept[0]), kept
        else:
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
                # cp cuts packed rows as one long row.
                assert 0 < max(res["seen"]) < batch * max(one["seen"]) // cp
            elif dp == 1:
                # DeepSeek-V4.1 shards hold whole token pairs.
                align = 2 if arch == "deepseek_v41" else 1
                shards = {-(-n // (cp * align)) * align for n in one["seen"]}
                assert res["seen"] == sorted(shards), (rank, res["seen"])
        else:
            # Half of 3 + 8 tokens.
            assert res["seen"] and max(res["seen"]) <= 6, (rank, res["seen"])
            assert res["generated"] == [batch // cp] * 2, (rank, res["generated"])
            assert res["rewarded"] == [batch] * 2, (rank, res["rewarded"])
        _close(res, one, (layout, rank), near_zero = arch == "deepseek_v41")
    # One-process TRL counts packed rows' padding.
    if not run.get("args", {}).get("packing"):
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
    "eager-qlora": dict(four = True, gc = "unsloth"),
    "eager-qlora-router_loss": dict(four = True, gc = "unsloth", args = dict(router_aux_loss_coef = 0.5)),
    "eager-packed-qlora": dict(four = True, args = dict(packing = True)),
    "eager-packed-qlora-router_loss": dict(
        four = True, args = dict(packing = True, router_aux_loss_coef = 0.5)
    ),
    "block-qlora": dict(four = True, compile = True, gc = "unsloth"),
    "block-qlora-router_loss": dict(
        four = True, compile = True, gc = "unsloth", args = dict(router_aux_loss_coef = 0.5)
    ),
    "block-packed-qlora": dict(four = True, compile = True, args = dict(packing = True)),
    "block-packed-qlora-router_loss": dict(
        four = True, compile = True, args = dict(packing = True, router_aux_loss_coef = 0.5)
    ),
}
_ROUTER_LOSS = ("mm:qwen3_5_moe", "mm:qwen4_moe", "mm:qwen4_exp", "Qwen3Moe")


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
        "mm:qwen3_5_moe",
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
        "mm:qwen3_5_moe": "Qwen3_5MoeConfig",
        "mm:qwen4_moe": "Qwen4MoeConfig",
        "mm:qwen4_exp": "Qwen4ExpConfig",
        "Qwen3Moe": "Gemma4Config",
    }.get(arch)
    if needs and not hasattr(transformers, needs):
        pytest.skip(reason = f"{arch} needs a newer transformers")
    if arch == "mm:gemma3" and kind != "grpo" and not hasattr(transformers, "Gemma4Config"):
        pytest.skip(reason = "Gemma 3 text rows through the vision model need transformers 5")
    if "packed" in run and (
        kind != "sft" or arch in _MOE and arch not in ("mm:gemma4_moe", "Qwen3Moe")
    ):
        pytest.skip(
            reason = "TRL packs rows in SFTTrainer only; these models' rows stay unpacked under cp"
        )
    if "qlora" in run:
        pytest.importorskip("bitsandbytes")
        if arch not in _MOE:
            pytest.skip(reason = "4-bit under cp: the mixture-of-experts models; Qwen3 is below")
        if kind == "dpo" and arch.startswith("mm:qwen4") and run.startswith("block"):
            pytest.skip(
                reason = "refused: test_moe_dpo_in_4bit_outside_the_measured_cells_stays_refused"
            )
    if run.startswith("eager") and kind != "dpo" and "packed" not in run and arch != "Qwen3Moe":
        pytest.skip(
            reason = "without block compile: DPO, and SFT / GRPO of Qwen3Moe, to save CI time"
        )
    if run.endswith("router_loss") and (kind == "grpo" or arch not in _ROUTER_LOSS):
        pytest.skip(reason = "SFT and DPO of the families with a router loss")
    _check(reference, kind, arch, 2, "cp=2", 2, 1, 1, **_DEFAULTS[run])


@pytest.mark.parametrize("layout, tp", [("cp=2", 1), ("tp=2,cp=2", 2)], ids = ["cp2", "cp2_tp2"])
def test_dpo_counts_every_token_of_a_last_batch_of_one_row(reference, layout, tp):
    # 16 rows by 5: accelerate keeps one entry of the last batch.
    run = dict(batch = 5, args = dict(max_steps = 4))
    _check(reference, "dpo", "Qwen3", 2 * tp, layout, 2, tp, 1, **run)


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


def test_grpo_context_parallel_with_a_vllm_server_matches_one_process(reference):
    _skip_grpo_below_trl_0_24()
    tmp, one = reference("server", "Qwen3", 8)
    assert one["served"][0] == [8, 8] and one["served"][1] > 0
    results = _run(tmp, "server", 4, "Qwen3", 4, "dp=2,cp=2")
    assert results[0]["served"] == one["served"]
    for rank, res in enumerate(results):
        assert res["exchanges"] >= LAYERS * 2 and res["rewarded"] == [4] * 2
        assert rank == 0 or res["served"] == ([], 0)
        _close(res, one, rank)
