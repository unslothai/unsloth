# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Kept decoder layers (checkpoint_skip_layers / UNSLOTH_GC_KEEP_LAYERS) under tensor parallel, pipeline parallel and
FSDP2 on a gloo CPU world, inside the HF Trainer with non-reentrant gradient checkpointing.

A kept layer runs no recompute in backward, and the run trains exactly as the fully checkpointed one: same losses,
grad norms and adapter weights. Pipeline stages mark only their own layers (another stage's pass-throughs never
take a kept slot)."""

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

N_LAYERS = 4
_ENV_KEYS = (
    "UNSLOTH_TP_SIZE",
    "UNSLOTH_PP_SIZE",
    "UNSLOTH_PP_MICROBATCHES",
    "UNSLOTH_PP_SCHEDULE",
    "UNSLOTH_PP_FOLD_GA",
    "UNSLOTH_FSDP2",
    "UNSLOTH_FSDP2_BACKEND",
    "ACCELERATE_USE_FSDP",
    "UNSLOTH_GC_KEEP_LAYERS",
)


def _case_keep(
    rank,
    world,
    tmp,
    ckpt,
    layout,
    keep,
    after_split = False,
    steps = 3,
    ga = 2,
    bs = 2,
):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from unsloth.models import pp_native, tp_env
    from unsloth.models._utils import _mark_checkpoint_skips, patch_gradient_accumulation_fix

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

    if layout == "fsdp2" and world > 1:
        if not dist.is_initialized():
            dist.init_process_group("gloo")
    load = tp_env.tensor_parallel_env_load(load)
    peft = tp_env.tensor_parallel_env_peft(peft)
    model = peft(load(ckpt, load_in_4bit = False))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    if layout == "fsdp2" and world > 1:
        from torch.distributed.device_mesh import init_device_mesh
        from unsloth.models import fsdp2_native

        mesh = init_device_mesh("cpu", (world,))
        fsdp2_native.shard_model(
            model, fsdp2_native.FSDP2Config(param_dtype = torch.float32, mesh = mesh)
        )
    marked_before = [] if after_split or not keep else _mark_checkpoint_skips(model, keep)
    dp = world if layout == "fsdp2" else 1
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 1000, (steps * ga * bs * dp, 9), generator = g)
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

    layers = list(find_decoder_layers(model))
    own = [
        i
        for i, layer in enumerate(layers)
        if not getattr(layer, "_unsloth_pipeline_stand_in", False)
    ]
    marked_after = _mark_checkpoint_skips(model, keep) if after_split and keep else []
    counts = {"fwd": 0, "recompute": 0}

    def count(module, args, kwargs):
        if not torch.is_grad_enabled() or not module.training:
            return
        counts["recompute" if torch._C._current_graph_task_id() != -1 else "fwd"] += 1

    for i in own:
        attention = getattr(layers[i], "self_attn", None)
        if attention is not None:
            attention.register_forward_pre_hook(count, with_kwargs = True)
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
        "counts": dict(counts),
        "own": own,
        "kept_own": [i for i in own if layers[i].__dict__.get("_unsloth_skip_checkpoint", False)],
        "marked_before": marked_before,
        "marked_after": marked_after,
        "stage": None if split is None else split.stage_index,
    }


CASES = {"keep": _case_keep}


def _worker(rank, world, port, case, tmp, env, kwargs):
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
        res = CASES[case](rank, world, tmp, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn(world, env, **kwargs):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        kwargs["ckpt"] = _save_checkpoint(
            "llama", os.path.join(tmp, "ckpt"), {"num_hidden_layers": N_LAYERS}
        )
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, "keep", tmp, env, kwargs))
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

        from torch.distributed.pipelining import ScheduleGPipe
    except ImportError:
        return False
    return "return_outputs" in inspect.signature(ScheduleGPipe.step).parameters


LAYOUTS = {
    "tp2": {"UNSLOTH_TP_SIZE": "2"},
    "pp2": {"UNSLOTH_PP_SIZE": "2", "UNSLOTH_PP_MICROBATCHES": "2"},
    "fsdp2": {},
}


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_kept_layers_skip_the_recompute_and_train_like_full_checkpointing(layout):
    if layout == "pp2" and not _needs_pipelining():
        pytest.skip("torch.distributed.pipelining without ScheduleGPipe.step(return_outputs)")
    env = LAYOUTS[layout]
    name = "fsdp2" if layout == "fsdp2" else layout[:2]
    full = _spawn(2, env, layout = name, keep = 0)
    kept = _spawn(2, env, layout = name, keep = "max")
    for rank in (0, 1):
        f, k = full[rank], kept[rank]
        assert f["counts"]["recompute"] > 0, f["counts"]  # checkpointing ran
        assert k["counts"]["recompute"] == 0, k[
            "counts"
        ]  # every own layer kept: no recompute at all
        assert k["counts"]["fwd"] == f["counts"]["fwd"], (k["counts"], f["counts"])
        assert k["kept_own"] == k["own"] and f["kept_own"] == [], (k["kept_own"], f["kept_own"])
        assert k["losses"] == pytest.approx(f["losses"], rel = 1e-6, abs = 1e-7), (
            rank,
            k["losses"],
            f["losses"],
        )
        assert k["grad_norms"] == pytest.approx(f["grad_norms"], rel = 1e-5), (
            rank,
            k["grad_norms"],
            f["grad_norms"],
        )
        assert set(k["adapter"]) == set(f["adapter"]) and k["adapter"]
        for key, value in f["adapter"].items():
            torch.testing.assert_close(k["adapter"][key], value, rtol = 1e-5, atol = 1e-6, msg = key)
    if layout == "pp2":
        assert {full[0]["stage"], full[1]["stage"]} == {0, 1}


def test_pipeline_stage_keeps_its_own_layers_not_pass_throughs():
    """K = 1 after the split: each stage marks the last of its own layers. Counted over all four decoder slots
    (pass-throughs included), stage 0's single pick would land on the last stage's layer 3 and keep nothing."""
    if not _needs_pipelining():
        pytest.skip("torch.distributed.pipelining without ScheduleGPipe.step(return_outputs)")
    results = _spawn(2, LAYOUTS["pp2"], layout = "pp", keep = 1, after_split = True)
    assert sorted(res["stage"] for res in results) == [0, 1]
    for res in results:
        own = res["own"]
        assert 1 <= len(own) < N_LAYERS, own
        assert res["marked_after"] == [own[-1]], (res["stage"], res["marked_after"], own)
        assert res["kept_own"] == [own[-1]], (res["stage"], res["kept_own"])
        # One own layer kept, the others recomputed once per training forward.
        fwd, recompute = res["counts"]["fwd"], res["counts"]["recompute"]
        assert recompute * len(own) == fwd * (len(own) - 1), (res["stage"], res["counts"], own)
