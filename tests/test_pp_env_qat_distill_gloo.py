# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_PP_SIZE=2 with QAT distillation on (qat_distill coef > 0), on a gloo CPU world: Trainer.compute_loss
mixes the KD term in, the pipeline schedule never calls it, so the Trainer must refuse instead of training plain
NLL. One process (no pipeline) is the reference that the KD path engages; qat_distill = 0 still trains under PP."""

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
from test_pp_env_gloo import _ENV_KEYS, _checkpoint, needs_pipelining  # noqa: E402
from test_tp_native_gloo import (  # noqa: E402
    _Rows,
    _free_port,
    _import_checkout_unsloth,
    _trainer_args,
)


def _case(rank, world, tmp, ckpt, coef):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from unsloth.models import pp_native, tp_env
    from unsloth.models._qat_distill import qat_distill_stats, set_qat_distill
    from unsloth.models._utils import patch_gradient_accumulation_fix

    patch_gradient_accumulation_fix(transformers.Trainer)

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

    model = tp_env.tensor_parallel_env_peft(peft)(
        tp_env.tensor_parallel_env_load(load)(ckpt, load_in_4bit = False)
    )
    # What get_peft_model(qat_scheme = ..., qat_distill = coef) stores on the model.
    set_qat_distill(model, coef)
    g = torch.Generator().manual_seed(1)
    data = _Rows(list(torch.randint(0, 1000, (2 * 2 * 2, 9), generator = g)))
    args = _trainer_args(os.path.join(tmp, "out"), 2, max_steps = 2)
    try:
        trainer = transformers.Trainer(model = model, args = args, train_dataset = data)
    except NotImplementedError as error:
        return {"refused": str(error)}
    trainer.train()
    return {
        "losses": [h["loss"] for h in trainer.state.log_history if "loss" in h],
        "qad_steps": qat_distill_stats()["steps"],
        "is_pp": pp_native.is_pipeline_parallel(trainer.model),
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
    for key in _ENV_KEYS + ("UNSLOTH_QAT_DISTILL",):
        os.environ.pop(key, None)
    os.environ.update(env)
    torch.set_num_threads(2)
    import torch.distributed as dist

    try:
        torch.save(_case(rank, world, tmp, **kwargs), os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn(world, env, coef):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        kwargs = {"ckpt": _checkpoint(tmp), "coef": coef}
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, env, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(int(os.environ.get("PP_TEST_TIMEOUT", 600)))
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
        pytest.skip(reason = f"import unsloth failed on this host: {results[0]['skip']}")
    return results


@needs_pipelining
def test_pp_refuses_active_qat_distill_gloo():
    (ref,) = _spawn(1, {}, 1.0)
    # One process: Trainer.compute_loss runs the distillation (the path PP would skip).
    assert ref["qad_steps"] > 0 and not ref["is_pp"], ref
    results = _spawn(2, {"UNSLOTH_PP_SIZE": "2"}, 1.0)
    for rank, res in enumerate(results):
        print(f"rank {rank}: {res}")
        assert "refused" in res, f"rank {rank} trained under PP with qat_distill on: {res}"
        assert "qat_distill (coef = 1)" in res["refused"], res["refused"]


@needs_pipelining
def test_pp_trains_qat_without_distillation_gloo():
    for rank, res in enumerate(_spawn(2, {"UNSLOTH_PP_SIZE": "2"}, 0.0)):
        assert "losses" in res and res["is_pp"] and res["qad_steps"] == 0, (rank, res)
