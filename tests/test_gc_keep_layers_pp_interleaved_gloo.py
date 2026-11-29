# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Kept decoder layers on pipeline ranks holding several stages (interleaved 1F1B, pp = 2 x 2 stages per rank) on a
gloo CPU world, inside the HF Trainer with non-reentrant gradient checkpointing.

The planner's per-stage path (PipelineParallel.in_flight_profile -> _stage_counts -> _mark_stage_layers) runs inside
a training forward, while the rank's other local stage has its layers swapped for pass-throughs: it still marks the
real layers of both local stages, a kept layer runs no recompute, and the run trains as the fully checkpointed 1F1B
run does (losses, grad norms and the adapter after the optimizer steps)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import (  # noqa: E402
    _Rows,
    _free_port,
    _import_checkout_unsloth,
    _save_checkpoint,
    _trainer_args,
)

N_LAYERS = 8  # pp 2 x 2 stages per rank (cost-balanced cut: about 2 layers per stage)
_ENV_KEYS = (
    "UNSLOTH_TP_SIZE",
    "UNSLOTH_PP_SIZE",
    "UNSLOTH_PP_MICROBATCHES",
    "UNSLOTH_PP_SCHEDULE",
    "UNSLOTH_PP_FOLD_GA",
    "UNSLOTH_PP_KEEP_REPLICA",
    "UNSLOTH_FSDP2",
    "UNSLOTH_FSDP2_BACKEND",
    "ACCELERATE_USE_FSDP",
    "UNSLOTH_GC_KEEP_LAYERS",
    "UNSLOTH_GC_KEEP_LAYERS_PP_MULTI",
)


def _case(
    rank,
    world,
    tmp,
    ckpt,
    counts = None,
    steps = 3,
    ga = 1,
    bs = 4,
    planned_rows = None,
):
    """counts: per local stage, how many layers the planner path marks at the first forward of step 2 (None: all
    layers stay checkpointed). planned_rows: the micro-batch rows the plan was sized for (default: the running
    ones); the per-step hook (_pp_step_pre_hook) then keeps fewer layers on a step holding more rows."""
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from unsloth.models import pp_native, tp_env
    from unsloth.models._utils import _AutoCheckpointSkip, patch_gradient_accumulation_fix

    patch_gradient_accumulation_fix(transformers.Trainer)

    class SequentialTrainer(transformers.Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    def load(
        model_name,
        load_in_4bit = True,
        **kwargs,
    ):
        return AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype = torch.float32, attn_implementation = "eager"
        )

    def peft(model):
        torch.manual_seed(1)
        config = LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False)
        return get_peft_model(model, config)

    load = tp_env.tensor_parallel_env_load(load)
    peft = tp_env.tensor_parallel_env_peft(peft)
    model = peft(load(ckpt, load_in_4bit = False))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 1000, (steps * ga * bs, 9), generator = g)
    args = _trainer_args(
        os.path.join(tmp, f"out{rank}"),
        bs,
        max_steps = steps,
        adam_epsilon = 1e-4,
        gradient_accumulation_steps = ga,
    )
    trainer = SequentialTrainer(model = model, args = args, train_dataset = _Rows(list(ids)))
    split = pp_native.pipeline_stage_of(trainer.model)
    from unsloth_zoo.block_swap import find_decoder_layers

    layers = find_decoder_layers(model)
    own = (
        sorted(split.owned_layers)
        if split.owned_layers
        else [
            i
            for i, layer in enumerate(layers)
            if not getattr(layer, "_unsloth_pipeline_stand_in", False)
        ]
    )
    real = dict(split.owned_layers or {i: layers[i] for i in own})
    planner = _AutoCheckpointSkip(model, layers, None)
    state = {
        "profile": None,
        "marked": None,
        "stand_ins_at_mark": None,
        "optimizer_steps": 0,
        "step_hook": 0,
    }

    def mark_once(module, args):
        # Inside a stage forward of the second training step: the other local stage's layers are pass-throughs.
        if counts is None or state["marked"] is not None or state["optimizer_steps"] < 1:
            return
        if not module.training or not torch.is_grad_enabled():
            return
        multi = planner._pp_multi_stage()
        assert multi, multi
        state["profile"] = multi
        state["stand_ins_at_mark"] = [
            i for i in own if getattr(layers[i], "_unsloth_pipeline_stand_in", False)
        ]
        planned = [min(c, len(e)) for c, e in zip(counts, planner._stage_eligible(multi))]
        state["marked"] = planner._mark_stage_layers(multi, planned)
        # What plan() leaves for the per-step hook: the profile, the per-stage counts and the rows they were sized for.
        planner.kept = list(state["marked"])
        planner.planned = planner.applied = len(planner.kept)
        planner.pp_multi = (multi, planned)
        planner.pp_rows = planned_rows or bs // 4

    def step_hook(module, args):
        if getattr(planner, "pp_rows", None):
            state["step_hook"] += 1
            planner._pp_step_pre_hook(module, args)
            state["kept_now"] = sorted(planner.kept)

    model.register_forward_pre_hook(mark_once)
    model.register_forward_pre_hook(step_hook)

    class StepCount(transformers.TrainerCallback):
        def on_step_end(self, args, st, control, **kwargs):
            state["optimizer_steps"] += 1

    trainer.add_callback(StepCount())
    recompute = {"fwd": 0, "recompute": 0}
    per_layer = {i: [0, 0] for i in own}

    def count(index):
        def hook(module, args, kwargs):
            if not torch.is_grad_enabled() or not module.training:
                return
            inside = torch._C._current_graph_task_id() != -1
            recompute["recompute" if inside else "fwd"] += 1
            if state["marked"] is not None:
                per_layer[index][1 if inside else 0] += 1

        return hook

    for i in own:
        attention = getattr(real[i], "self_attn", None)
        if attention is not None:
            attention.register_forward_pre_hook(count(i), with_kwargs = True)
    trainer.train()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    adapter = {
        n: getattr(p.detach(), "_local_tensor", p.detach()).clone()
        for n, p in trainer.model.named_parameters()
        if "lora_" in n
    }
    return {
        "losses": [h["loss"] for h in logs],
        "grad_norms": [h.get("grad_norm") for h in logs],
        "adapter": adapter,
        "counts": dict(recompute),
        "per_layer": per_layer,
        "own": own,
        "kept_own": [i for i in own if real[i].__dict__.get("_unsloth_skip_checkpoint", False)],
        "state": state,
        "stage": split.stage_index,
        "local_stages": tuple(split.local_stages),
        "stages_per_rank": split.stages_per_rank,
        "schedule": split.schedule,
    }


def _worker(rank, world, port, tmp, env, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    for key in _ENV_KEYS:
        os.environ.pop(key, None)
    os.environ.update(env)
    torch.set_num_threads(2)
    import faulthandler

    faulthandler.dump_traceback_later(570, exit = True)
    import torch.distributed as dist

    try:
        res = _case(rank, world, tmp, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn(env, **kwargs):
    world = 2
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        kwargs["ckpt"] = _save_checkpoint(
            "llama", os.path.join(tmp, "ckpt"), {"num_hidden_layers": N_LAYERS}
        )
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, env, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        for p in procs:
            if p.is_alive():
                p.kill()
        assert codes == [0] * world, f"rank exit codes {codes}"
        results = [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]
    if "skip" in results[0]:
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    return results


def _needs_pipelining():
    try:
        import inspect

        from torch.distributed.pipelining import ScheduleGPipe, ScheduleInterleaved1F1B  # noqa: F401
    except ImportError:
        return False
    return "return_outputs" in inspect.signature(ScheduleGPipe.step).parameters


ONE_F_ONE_B = {
    "UNSLOTH_PP_SIZE": "2",
    "UNSLOTH_PP_MICROBATCHES": "4",
    "UNSLOTH_PP_KEEP_REPLICA": "0",
}
INTERLEAVED = {**ONE_F_ONE_B, "UNSLOTH_PP_SCHEDULE": "interleaved1f1b"}


@pytest.mark.parametrize("ga", [1, 2])
def test_interleaved_ranks_keep_layers_of_every_local_stage_and_train_like_1f1b(ga):
    if not _needs_pipelining():
        pytest.skip("torch.distributed.pipelining without ScheduleGPipe.step(return_outputs)")
    base = _spawn(ONE_F_ONE_B, ga = ga)
    # Rank 0 holds stages 0 and 2, rank 1 stages 1 and 3: keep the last layer of its first stage and every layer
    # of its second (a count above a stage's layers is capped).
    kept = _spawn(INTERLEAVED, ga = ga, counts = [1, 99])
    full = _spawn(INTERLEAVED, ga = ga)
    for rank in (0, 1):
        b, k, f = base[rank], kept[rank], full[rank]
        assert b["stages_per_rank"] == 1 and k["stages_per_rank"] == 2, (b, k["stages_per_rank"])
        assert k["local_stages"] == (rank, rank + 2), k["local_stages"]
        st = k["state"]
        assert st["marked"] is not None, st
        (_, first), (_, second) = st["profile"]["stages"]
        assert first and second and sorted(first + second) == k["own"], (first, second, k["own"])
        # The planner path ran inside a stage forward while the other local stage's layers were pass-throughs,
        # and still marked real layers of both local stages (the last of the first, all of the second).
        assert st["stand_ins_at_mark"] in (first, second), (st["stand_ins_at_mark"], first, second)
        assert sorted(st["marked"]) == [first[-1], *second], (st["marked"], k["own"])
        assert k["kept_own"] == sorted(st["marked"]), (k["kept_own"], st["marked"])
        # The per-step hook ran on every training forward after the plan and left the marks alone (same rows).
        assert st["step_hook"] > 0 and st["kept_now"] == sorted(st["marked"]), st
        # Engagement: after marking, a kept layer is never recomputed, a checkpointed one once per forward.
        for i, (fwd, rec) in k["per_layer"].items():
            assert fwd > 0, (i, fwd, rec)
            assert rec == (0 if i in st["marked"] else fwd), (rank, i, fwd, rec)
        assert f["counts"]["recompute"] == f["counts"]["fwd"] > 0, f["counts"]
        # Profile from torch's own interleaved action order: in-flight micro-batches per local stage.
        prof = st["profile"]
        assert [k_ for k_, _ in prof["stages"]] == [rank, rank + 2]
        peaks = tuple(max(p[j] for p in prof["profile"]) for j in range(2))
        assert peaks == ((4, 2) if rank == 0 else (3, 1)), (rank, peaks, prof["microbatches"])
        # Same training as fully checkpointed 1F1B: losses, grad norms, and the adapter after the optimizer steps.
        for other in (f, k):
            assert other["losses"] == pytest.approx(b["losses"], rel = 1e-5, abs = 1e-6), (
                rank,
                other["losses"],
                b["losses"],
            )
            assert other["grad_norms"] == pytest.approx(b["grad_norms"], rel = 1e-4), (
                rank,
                other["grad_norms"],
                b["grad_norms"],
            )
    assert {b["stage"] for b in base} == {0, 1}

    # The adapter after the optimizer steps, over both ranks (the schedules place layers on different ranks).
    def merged(results):
        out = {}
        for res in results:
            for key, value in res["adapter"].items():
                # A layer's adapter lives on the rank that trains it; other ranks hold an untrained copy.
                if key not in out or any(f".layers.{i}." in key for i in res["own"]):
                    out[key] = value
        return out

    reference = merged(base)
    assert reference
    for other in (merged(kept), merged(full)):
        assert set(other) == set(reference)
        for key, value in reference.items():
            torch.testing.assert_close(other[key], value, rtol = 1e-4, atol = 1e-5, msg = key)


def test_step_with_more_rows_keeps_fewer_layers_of_every_local_stage():
    """The plan sized for 1-row micro-batches, the steps run 2-row ones: the per-step hook halves each local stage's
    count and marks the real layers of both stages from inside a stage forward; the run still trains as 1F1B."""
    if not _needs_pipelining():
        pytest.skip("torch.distributed.pipelining without ScheduleGPipe.step(return_outputs)")
    base = _spawn(ONE_F_ONE_B, bs = 8, steps = 2)
    kept = _spawn(INTERLEAVED, bs = 8, steps = 2, counts = [99, 99], planned_rows = 1)
    for rank in (0, 1):
        b, k = base[rank], kept[rank]
        st = k["state"]
        stages = [indices for _, indices in st["profile"]["stages"]]
        want = []
        for eligible in stages:
            count = len(eligible) // 2
            want += (
                [eligible[(j + 1) * len(eligible) // count - 1] for j in range(count)]
                if count
                else []
            )
        assert sorted(st["marked"]) == k["own"], (
            st["marked"],
            k["own"],
        )  # the plan: every own layer
        assert st["kept_now"] == sorted(want) == k["kept_own"], (
            st["kept_now"],
            want,
            k["kept_own"],
        )
        assert want and len(want) < len(k["own"]), (want, k["own"])
        for i, (fwd, rec) in k["per_layer"].items():
            assert fwd > 0 and rec == (0 if i in want else fwd), (rank, i, fwd, rec)
        assert k["losses"] == pytest.approx(b["losses"], rel = 1e-5, abs = 1e-6), (
            k["losses"],
            b["losses"],
        )
        assert k["grad_norms"] == pytest.approx(b["grad_norms"], rel = 1e-4), (
            k["grad_norms"],
            b["grad_norms"],
        )


def test_stage_counts_fit_the_joint_peak():
    """_stage_counts: the kept layers of all local stages fit at every forward of the profile, the stage holding
    fewer micro-batches gets layers first, and no stage takes more than it has."""
    error = _import_checkout_unsloth()
    if error is not None:
        pytest.skip(f"import unsloth failed on this host: {error}")
    from unsloth.models._utils import _AutoCheckpointSkip

    counts = _AutoCheckpointSkip._stage_counts
    profile = [(1, 0), (2, 0), (2, 1), (2, 2), (3, 2), (4, 2), (4, 1), (3, 2), (3, 1)]
    # Peak of c0 x held0 + c1 x held1 is max(4 c0 + 2 c1, ...).
    assert counts([9, 9], profile, 10, 1) == [0, 5]
    assert counts([9, 2], profile, 10, 1) == [
        1,
        2,
    ]  # 4 x 1 + 2 x 2 = 8; one more first-stage layer is 12
    assert counts([9, 9], profile, 0, 1) == [0, 0]
    assert counts([3, 3], profile, 10**9, 1) == [3, 3]
    assert counts([3, 3], [], 10**9, 1) == [0, 0]
    for limits, budget in (([9, 9], 37), ([4, 7], 23), ([2, 2], 9)):
        c = counts(limits, profile, budget, 1)
        assert all(0 <= x <= lim for x, lim in zip(c, limits))
        assert max(sum(x * h for x, h in zip(c, held)) for held in profile) <= budget
