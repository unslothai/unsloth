# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""What the test_cp_tp_rl_*_gloo.py files share: each trains a part of the runs, so that none takes over 15 minutes."""

import collections
import contextlib
import importlib.metadata
import inspect
import json
import os
import re
import shutil
import subprocess
import sys

import pytest
import torch

from tests.pp_gloo_train import moe_layer_modes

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


def run_worker(
    tmp,
    kind,
    per_device,
    arch,
    world,
    layout,
    launch = None,
    **run,
):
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
        if run.get("compile") and "pp=" in layout and "cp=" not in layout:
            env["UNSLOTH_BLOCK_COMPILE"] = "1"  # too few steps to compile by default
    args = [
        str(tmp),
        ROOT,
        kind,
        str(per_device),
        arch,
        json.dumps(run),
    ]
    port = free_port() if world > 1 else None
    # An earlier run of this folder must not stand in for one that saved nothing.
    shutil.rmtree(tmp / f"adapter_{world}", ignore_errors = True)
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


@contextlib.contextmanager
def warm_ranks(folder, most = None):
    """A `launch` for run_worker whose ranks fork from a process that already imported unsloth."""
    from tests._shared.warm_script import WarmScripts

    # On a CPU the import does not depend on the rank: one warm process for all ranks saves gigabytes.
    warm = WarmScripts(folder, ("unsloth", "datasets"), most = most, per_run = ("RANK", "LOCAL_RANK"))

    def launch(args, env, cwd, world, port):
        # The warm server imports unsloth with this env. The import binds the MoE code of that folder:
        # with a folder per run, a later run would choose its backend while compiling, and compile again.
        env = dict(env, UNSLOTH_FORCE_CPU = "1", UNSLOTH_COMPILE_LOCATION = str(folder / "compiled"))
        if world > 1:
            env.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), TORCHELASTIC_RUN_ID = "none")
        ranks = []
        code = 0
        try:
            for rank in range(world):
                if world > 1:
                    env.update(RANK = str(rank), LOCAL_RANK = str(rank))
                    env.update(WORLD_SIZE = str(world), LOCAL_WORLD_SIZE = str(world))
                ranks.append(warm.start(WORKER, args, env, cwd, cwd / f"{world}.{rank}.log"))
            for rank in ranks:
                try:
                    code = rank.wait(60 if code else 900) or code
                except subprocess.TimeoutExpired:
                    code = code or 124
                    break
        finally:
            for rank in ranks:
                rank.kill()
        logs = []
        for rank in ranks:
            if os.path.exists(rank.log):
                with open(rank.log, encoding = "utf-8", errors = "replace") as handle:
                    logs.append(handle.read())
        return code, "\n".join(logs)

    try:
        yield launch
    finally:
        warm.close()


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


def close(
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


def same_adapter(tmp, world, near_zero):
    from safetensors.torch import load_file

    want, got = (
        {
            k: v
            for f in (tmp / f"adapter_{n}").glob("*.safetensors")
            for k, v in load_file(f).items()
        }
        for n in (1, world)
    )
    assert want and set(got) == set(want), set(got) ^ set(want)
    for key, value in got.items():
        assert value.shape == want[key].shape and value.any() == want[key].any(), key
        if near_zero:
            assert float((value - want[key]).norm() / want[key].norm()) < 5e-2, key
        else:
            torch.testing.assert_close(value, want[key], rtol = 1e-3, atol = 1e-5)


def _references(tmp_path_factory, launch = None):
    made = {}

    def get(kind, arch, batch, **run):
        key = (kind, arch, batch, json.dumps(run, sort_keys = True))
        if key not in made:
            tmp = tmp_path_factory.mktemp(f"{kind}_{arch}_{batch}")
            made[key] = (tmp, run_worker(tmp, kind, batch, arch, 1, None, launch, **run)[0])
        return made[key]

    get.launch = launch
    return get


@pytest.fixture(scope = "module")
def reference(tmp_path_factory):
    return _references(tmp_path_factory)


@pytest.fixture(scope = "module")
def warm_reference(tmp_path_factory):
    """One process stays warm for the runs of one process, one for the ranks of the last layout."""
    with warm_ranks(tmp_path_factory.mktemp("warm"), most = 2) as launch:
        yield _references(tmp_path_factory, launch)


def skip_grpo_below_trl_0_24():
    if tuple(map(int, importlib.metadata.version("trl").split(".")[:2])) < (0, 24):
        pytest.skip(reason = "GRPO context parallelism needs TRL >= 0.24 and is refused below it")


def _trl_below_1():
    return int(importlib.metadata.version("trl").split(".")[0]) < 1


def _without_checkpointing(run):
    """TRL < 1 has no switch for the router loss, and its reentrant checkpointing is refused with it."""
    return "router_aux_loss_coef" in run.get("args", {}) and _trl_below_1()


def check(reference, kind, arch, world, layout, cp, tp, dp, **run):
    if kind == "grpo":
        skip_grpo_below_trl_0_24()
    batch = run.pop("batch", 4)
    compiled = run.pop("compile", False)
    rows, alone_run = batch * dp, run
    if (
        dp > 1 and kind != "grpo"
    ):  # the router loss is a mean per replica: its rows are a micro-batch
        rows = batch
        alone_run = dict(run, args = dict(run.get("args", {}), gradient_accumulation_steps = dp))
    tmp, one = reference(kind, arch, rows, **alone_run)
    assert max(one["seen"]) > 0 and one["cp_group"] is None and one["exchanges"] == 0
    layers = run.get("layers") or LAYERS
    alone, split = COMPILED.get(arch, (layers, layers))
    if layers > LAYERS and arch.startswith("mm:qwen4"):
        alone, split = layers, layers - 2
    if arch in _MOE:
        lora_on_experts = not run.get("attention_only") and not run.get("full")
        assert one["ran"]["expert_lora"] == lora_on_experts, one["ran"]
    if compiled and alone is not None:
        _, single = reference(kind, arch, rows, compile = True, **alone_run)
        assert single["blocks_compiled"] == alone and single["compile"]["unique_graphs"] > 0
        close(single, one, "one process, compiled")
    results = run_worker(
        tmp, kind, batch, arch, world, layout, reference.launch, compile = compiled, **run
    )
    checkpoints = run.get("gc") and not _without_checkpointing(run)
    for res in (one, *results):
        asked, ran = res["layer_runs"]["asked"], res["layer_runs"]["ran"]
        assert ran > asked > 0 if checkpoints else asked == 0, (res["ran"], asked, ran)
    for rank, res in enumerate(results):
        assert res["is_tp"] == (tp > 1) and res["is_ep"] == ("ep=" in layout)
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
                whole = batch * max(one["seen"]) // cp
                assert 0 < max(res["seen"]) < whole + bool(run.get("repeat"))  # repeated: full rows
            else:
                # DeepSeek-V4.1 shards hold whole token pairs.
                align = 2 if arch == "deepseek_v41" else 1
                shards = {-(-n // (cp * align)) * align for n in one["seen"]}
                seen = set().union(*(r["seen"] for r in results))
                assert seen == shards and set(res["seen"]) <= shards, (rank, res["seen"])
        else:
            # Half of 3 + 8 tokens.
            assert res["seen"] and max(res["seen"]) <= 6, (rank, res["seen"])
            # Every rank generates all rows when the prompts (two answers each) cannot be shared out evenly.
            share = batch if batch // 2 % cp else batch // cp
            assert res["generated"] == [share] * 2, (rank, res["generated"])
            assert res["rewarded"] == [batch] * 2, (rank, res["rewarded"])
        assert res["norms"][0] == pytest.approx(one["norms"][0], rel = 1e-3), (layout, rank)
        close(res, one, (layout, rank), near_zero = arch == "deepseek_v41")
    if run.get("save"):
        same_adapter(tmp, world, near_zero = arch == "deepseek_v41")
    # One-process TRL counts packed rows' padding.
    if not run.get("args", {}).get("packing"):
        assert results[0]["metrics"] == pytest.approx(one["metrics"], rel = 1e-5)


ARCHS = (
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
)
KINDS = ("sft", "dpo", "grpo")
DEFAULTS = {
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


def family_runs(
    *archs,
    kinds = KINDS,
    four = (False, True),
    compiled = (False, True),
):
    """The runs of these models one file trains; test_every_family_run_is_in_one_file adds the files up."""
    runs = [
        run for run in DEFAULTS if ("qlora" in run) in four and run.startswith("block") in compiled
    ]

    def mark(test):
        test.family_runs = [(arch, kind, run) for arch in archs for kind in kinds for run in runs]
        for name, values in (("arch", archs), ("kind", kinds), ("run", runs)):
            test = pytest.mark.parametrize(name, list(values))(test)
        return test

    return mark


def needs_transformers(arch):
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
    return transformers, needs


def check_family_run(reference, arch, kind, run):
    transformers, needs = needs_transformers(arch)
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
            pytest.skip(
                reason = "4-bit under cp: the mixture-of-experts models; Qwen3 is in test_cp_tp_rl_modes_4bit_gloo.py"
            )
    if run.startswith("eager") and kind != "dpo" and "packed" not in run and arch != "Qwen3Moe":
        pytest.skip(
            reason = "without block compile: DPO, and SFT / GRPO of Qwen3Moe, to save CI time"
        )
    if run.endswith("router_loss") and (kind == "grpo" or arch not in _ROUTER_LOSS):
        pytest.skip(reason = "SFT and DPO of the families with a router loss")
    check_unless_refused(reference, kind, arch, 2, "cp=2", 1, needs, **DEFAULTS[run])


def check_unless_refused(reference, kind, arch, world, layout, dp, needs, **run):
    if kind == "sft" and arch.startswith("mm:"):
        transformers = pytest.importorskip("transformers")
        name = (needs or "Gemma3Config").removesuffix("Config") + "ForConditionalGeneration"
        qwen_moe = arch.startswith("mm:qwen") and arch in _MOE and _trl_below_1()
        if qwen_moe and "router_aux_loss_coef" in run.get("args", {}):
            pytest.skip(reason = "TRL < 1 fails on these models' router loss in one process too")
        # Refused under cp: Qwen's mixtures of experts with TRL < 1, and Gemma 3 and 4 with
        # Transformers 5.5, which means their loss over one shard's tokens.
        if qwen_moe or "CrossEntropyLoss" in inspect.getsource(getattr(transformers, name).forward):
            with pytest.raises(AssertionError, match = "whose forward accepts loss kwargs"):
                check(reference, kind, arch, world, layout, world // dp, 1, dp, **run)
            return
    check(reference, kind, arch, world, layout, world // dp, 1, dp, **run)


def check_pp_run(reference, arch, kind, axes, world, replicas, **run):
    run = dict(run, gc = "unsloth", save = True)
    # The router loss is a mean per replica: one process takes each replica's rows as a micro-batch.
    alone, rows = run, 4
    if replicas > 1 and kind == "grpo":
        rows = 4 * replicas
    elif replicas > 1:
        alone = dict(run, args = dict(run["args"], gradient_accumulation_steps = replicas))
    tmp, one = reference(kind, arch, rows, **alone)
    full = bool(run.get("full"))
    stages = world // replicas
    for compiled in (False,) if full or stages > 2 else moe_layer_modes(arch):
        ranks = run_worker(
            tmp, kind, 4, arch, world, axes, reference.launch, compile = compiled, **run
        )
        _check_pp_ranks(ranks, one, (axes, arch, kind), compiled, full, stages)
        same_adapter(tmp, world, near_zero = arch == "deepseek_v41")


def _check_pp_ranks(
    ranks,
    one,
    what,
    compiled,
    full = False,
    stages = 2,
):
    axes, arch, _ = what
    whole, owned = dict(ranks[-1], grads = {}, state = {}), collections.defaultdict(set)
    for res in ranks:
        stage = int(re.search(r"stage (\d+)", res["stage"]).group(1))
        assert res["is_ep"] == ("ep=" in axes), res["stage"]
        assert (res["blocks_compiled"] > 0) == compiled, res["blocks_compiled"]
        ran = dict(one["ran"], compile = "block" if compiled else "eager")
        # NemoChonk's first layers hold no experts, so one of several stages may have none.
        experts = {} if stages == 2 else dict(expert_lora = one["ran"]["expert_lora"])
        assert dict(res["ran"], **experts) == ran, (res["ran"], one["ran"])
        owned[stage] |= set(res["grads"])
        for name, grad in res["grads"].items():
            if name in whole["grads"]:
                torch.testing.assert_close(grad, whole["grads"][name], rtol = 1e-4, atol = 1e-7)
            whole["grads"][name], whole["state"][name] = grad, res["state"][name]
        assert res["losses"] == pytest.approx(whole["losses"], rel = 1e-6, abs = 1e-7)
        assert res["norms"][0] == pytest.approx(one["norms"][0], rel = 1e-3), res["stage"]
    trains_experts = [res["ran"]["expert_lora"] for res in ranks]
    assert any(trains_experts) != full, trains_experts
    assert sorted(owned) == list(range(stages)) and all(owned.values()), sorted(owned)
    assert sum(map(len, owned.values())) == len(whole["grads"]), "each stage trains its own layers"
    if full:
        one = dict(one, state = {name: one["state"][name] for name in one["grads"]})
    close(whole, one, what, near_zero = arch == "deepseek_v41")


PP_LAYOUTS = {
    "pp2": ("pp=2", 2, 1),
    "dp2_pp2": ("dp=2,pp=2", 4, 2),
    "ep2_pp2": ("ep=2,pp=2", 4, 2),
}
PP_RUNS = tuple((layout, mode) for layout in PP_LAYOUTS for mode in ("lora", "qlora"))
PP_WITH_ROUTER_LOSS = (("pp2", "qlora"), ("dp2_pp2", "qlora"), ("ep2_pp2", "lora"))


def pp_layout_runs(arch, *kinds):
    """SFT, DPO and GRPO with two stages alone are in test_moe_pp_trainers_gloo.py."""
    runs = [
        (arch, kind, layout, mode)
        for kind in kinds
        for layout, mode in PP_RUNS
        if (layout != "pp2" or kind in ("kto", "orpo"))
        and (arch != "deepseek_v41" or mode == "qlora")
    ]
    return pytest.mark.parametrize("arch, kind, layout, mode", runs, ids = map("-".join, runs))


def check_pp_layout_run(reference, arch, kind, layout, mode):
    needs_transformers(arch)
    trl = pytest.importorskip("trl")
    if mode == "qlora":
        pytest.importorskip("bitsandbytes")
    if kind == "grpo" and not hasattr(trl.GRPOTrainer, "_generate_single_turn"):
        pytest.skip(reason = "the worker records the rollouts of a newer TRL")
    config = getattr(trl, f"{kind.upper()}Config", None)
    takes_it = "router_aux_loss_coef" in getattr(config, "__dataclass_fields__", ())
    if kind == "dpo" or kind == "sft" and not _trl_below_1():
        takes_it = True
    router_loss = takes_it and kind != "grpo" and arch in _ROUTER_LOSS
    args = {}
    if router_loss and (layout, mode) in PP_WITH_ROUTER_LOSS:
        args["router_aux_loss_coef"] = 0.5
    axes, world, replicas = PP_LAYOUTS[layout]
    check_pp_run(reference, arch, kind, axes, world, replicas, four = mode == "qlora", args = args)


# Grouped by layout so warm_reference(most=2) never evicts one layout for the other.
FULL_RUNS = (
    ("sft", "pp2"),
    ("dpo", "pp2-router_loss"),
    ("grpo", "pp2"),
    ("sft", "cp2-block-router_loss"),
    ("dpo", "cp2-eager-router_loss"),
    ("dpo", "cp2-block"),
    ("grpo", "cp2-block"),
)


def full_finetuning_runs(arch):
    runs = [
        (arch, kind, run if arch in _ROUTER_LOSS else run.removesuffix("-router_loss"))
        for kind, run in FULL_RUNS
    ]
    grid = pytest.mark.parametrize("arch, kind, run", runs, ids = map("-".join, runs))
    # One worker per model: its tests share the warm processes and the runs of one process.
    group = pytest.mark.xdist_group(f"moe_full_finetuning_{arch}")
    return lambda test: group(grid(test))


def check_full_finetuning(reference, arch, kind, run):
    from unsloth.parallel_capabilities import BLOCK_COMPILE_TORCH

    transformers, needs = needs_transformers(arch)
    trl = pytest.importorskip("trl")
    if kind == "grpo" and not hasattr(trl.GRPOTrainer, "_generate_single_turn"):
        pytest.skip(reason = "the worker records the rollouts of a newer TRL")
    compiled, router_loss = "block" in run, run.endswith("router_loss")
    if arch == "mm:qwen3_5_moe" and transformers.__version__.startswith(("5.5.", "5.6.")):
        compiled = False
    if tuple(map(int, torch.__version__.split(".")[:2])) < BLOCK_COMPILE_TORCH:
        compiled = False
    args = {}
    if router_loss and not (kind == "sft" and _trl_below_1()):
        args["router_aux_loss_coef"] = 0.5
    if run.startswith("pp2"):
        from unsloth.models.pp_native import _check_torch_pipelining

        try:
            _check_torch_pipelining()
        except RuntimeError as too_old:
            pytest.skip(reason = str(too_old))
        if kind == "dpo" and "precompute_ref_log_probs" in trl.DPOConfig.__dataclass_fields__:
            args["precompute_ref_log_probs"] = True
        check_pp_run(reference, arch, kind, "pp=2", 2, 1, full = True, args = args)
        return
    full = dict(full = True, compile = compiled, gc = "unsloth", save = True, args = args)
    check_unless_refused(reference, kind, arch, 2, "cp=2", 1, needs, **full)


# Together they meet both precisions on every layout; the full grid would take hours.
FOUR_CARD_RUNS = (
    ("sft", "pp4-lora"),
    ("sft", "pp3-qlora-router_loss"),
    ("dpo", "pp4-qlora-router_loss"),
    ("dpo", "pp3-lora"),
    ("grpo", "pp4-qlora"),
    ("grpo", "pp3-lora"),
    ("sft", "cp4-qlora-block-router_loss"),
    ("dpo", "cp4-lora-eager-router_loss"),
    ("dpo", "cp4-qlora-block"),
    ("grpo", "cp4-lora-block"),
)


# A run takes one to three minutes of four processes: CI does these three, -m "slow or not slow" does all.
FOUR_CARD_RUNS_IN_CI = (
    ("Qwen3Moe", "sft", "pp3-qlora-router_loss"),
    ("mm:qwen4_moe", "dpo", "cp4-qlora-block"),
    ("deepseek_v41", "grpo", "pp4-qlora"),
)


def four_card_runs(arch):
    runs = [
        (arch, kind, run if arch in _ROUTER_LOSS else run.removesuffix("-router_loss"))
        for kind, run in FOUR_CARD_RUNS
    ]
    marked = [
        pytest.param(
            *run,
            id = "-".join(run),
            marks = () if run in FOUR_CARD_RUNS_IN_CI else (pytest.mark.slow, pytest.mark.on_request),
        )
        for run in runs
    ]
    return pytest.mark.parametrize("arch, kind, run", marked)


def check_four_card_run(reference, arch, kind, run):
    _, needs = needs_transformers(arch)
    trl = pytest.importorskip("trl")
    if kind == "grpo" and not hasattr(trl.GRPOTrainer, "_generate_single_turn"):
        pytest.skip(reason = "the worker records the rollouts of a newer TRL")
    four = "qlora" in run
    if four:
        pytest.importorskip("bitsandbytes")
    args = {}
    if run.endswith("router_loss") and not (kind == "sft" and _trl_below_1()):
        args["router_aux_loss_coef"] = 0.5
    axis, cards = run[:2], int(run[2])
    shared = dict(four = four, args = args, layers = 4)
    if axis == "pp":
        pytest.importorskip("torch.distributed.pipelining")
        check_pp_run(reference, arch, kind, f"pp={cards}", cards, 1, **shared)
        return
    shared.update(compile = "block" in run, gc = "unsloth", save = True)
    check_unless_refused(reference, kind, arch, cards, f"cp={cards}", 1, needs, **shared)


LAYOUTS = {
    "dp2_cp2": ("dp=2,cp=2", 4, 2),
    "dp2_ep2_cp2": ("ep=2,cp=2", 4, 2),
    "ep2_cp2": ("ep=2,cp=2", 2, 1),
}
# The layouts together meet both precisions and both compile modes; the full grid would take over two hours.
LAYOUT_RUNS = (
    ("dp2_cp2", "lora-eager"),
    ("dp2_cp2", "qlora-block"),
    ("dp2_ep2_cp2", "lora-block"),
    ("dp2_ep2_cp2", "qlora-eager"),
    ("ep2_cp2", "qlora-block"),
)
FROZEN_EXPERTS_RUN = ("ep2_cp2", "lora-eager-attention_only")
PACKED_LAYOUT_RUNS = (("dp2_cp2", "qlora-block-packed"), ("dp2_ep2_cp2", "lora-eager-packed"))
WITHOUT_ROUTER_LOSS = (
    LAYOUT_RUNS[0],
    LAYOUT_RUNS[-1],
    PACKED_LAYOUT_RUNS[-1],
    FROZEN_EXPERTS_RUN,
)


def layout_runs(arch, *kinds):
    runs = [
        (arch, kind, layout, run)
        for kind in kinds
        for layout, run in LAYOUT_RUNS
        + ((FROZEN_EXPERTS_RUN,) if kind == "sft" else ())
        + (PACKED_LAYOUT_RUNS if kind == "sft" and arch in ("mm:gemma4_moe", "Qwen3Moe") else ())
    ]
    return pytest.mark.parametrize("arch, kind, layout, run", runs, ids = map("-".join, runs))


def check_layout_run(reference, arch, kind, layout, run):
    from unsloth.parallel_capabilities import BLOCK_COMPILE_TORCH

    transformers, needs = needs_transformers(arch)
    four, compiled = run.startswith("qlora"), "block" in run
    if arch.startswith("mm:qwen") and kind == "sft" and _trl_below_1():
        pytest.skip(reason = "refused under cp: these models take no loss kwargs from TRL < 1")
    if arch == "mm:qwen3_5_moe" and transformers.__version__.startswith(("5.5.", "5.6.")):
        compiled = (
            False  # aot_eager stops at a view of this graph in one process too; inductor runs it
        )
    if four:
        pytest.importorskip("bitsandbytes")
    if arch == "deepseek_v41":
        compiled = False  # its attention stays eager under cp
    if tuple(map(int, torch.__version__.split(".")[:2])) < BLOCK_COMPILE_TORCH:
        compiled = False
    args = dict(packing = True) if "packed" in run else {}
    # The reference accumulates the replicas' rows, where TRL < 1 adds SFT's router loss once per micro-batch.
    router_loss = kind == "dpo" or kind == "sft" and not _trl_below_1()
    if router_loss and arch in _ROUTER_LOSS and (layout, run) not in WITHOUT_ROUTER_LOSS:
        args["router_aux_loss_coef"] = 0.5
    axes, world, dp = LAYOUTS[layout]
    label, run = run, dict(four = four, compile = compiled, gc = "unsloth", save = True, args = args)
    if "attention_only" in label:
        run["attention_only"] = True
    if "packing" in args:
        # Enough packed rows for two steps of two replicas; 4 rows' shard would be as long as the model is wide.
        run.update(repeat = 6, batch = 3)
    check_unless_refused(reference, kind, arch, world, axes, dp, needs, **run)
