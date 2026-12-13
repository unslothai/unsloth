# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2: `trainer.evaluate()` / `trainer.predict()` before `trainer.train()`.

An evaluation forward runs no backward, so the root and the last block (reshard_after_forward False)
stay gathered. Trainer.create_optimizer then read `model.parameters()` and bound AdamW to those
temporary unsharded copies instead of the DTensor shards backward writes into: the last block's
weights silently never moved. A PEFT adapter switch during the evaluation (GRPO / DPO reference
scoring through `disable_adapter`) could also leave the shards with requires_grad False, which
dropped them from the optimizer.

On a gloo CPU world of 2, a tiny Llama (full finetuning and LoRA) evaluated before training must
train exactly like the same run without the evaluation, with every trainable shard updated."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402
from test_fsdp2_native_trainer_ckpt_gloo import _free_port, _stub_unsloth_save  # noqa: E402
from test_fsdp2_native_trainer_args_gloo import _install_wrapped_trainer_init  # noqa: E402

STEPS = 2


def _model(peft):
    import transformers

    config = transformers.LlamaConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).float()
    if peft:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(
            model,
            LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], lora_dropout = 0.0),
        )
        # LoRA B starts at zero: make the adapters active so a frozen one is visible in the weights.
        for name, param in model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(param, std = 0.02)
    return model


def _rows():
    g = torch.Generator().manual_seed(0)
    rows = []
    for _ in range(8):
        ids = torch.randint(3, 128, (16,), generator = g)
        rows.append(
            {
                "input_ids": ids,
                "labels": ids.clone(),
                "attention_mask": torch.ones(16, dtype = torch.long),
            }
        )
    return rows


def _run(native, peft, mode, tmp):
    from transformers import Trainer, TrainingArguments
    from torch.distributed.tensor import DTensor

    class EvalTrainer(Trainer):
        def prediction_step(
            self,
            model,
            inputs,
            prediction_loss_only,
            ignore_keys = None,
        ):
            if peft:
                # Reference scoring as the preference / GRPO trainers do it.
                with torch.no_grad(), model.disable_adapter():
                    model(**inputs)
            return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)

    rows = _rows()
    model = _model(peft)
    args = TrainingArguments(
        output_dir = os.path.join(tmp, f"out_{mode}_{peft}"),
        report_to = [],
        use_cpu = True,
        per_device_train_batch_size = 2,
        per_device_eval_batch_size = 2,
        max_steps = STEPS,
        learning_rate = 1e-2,
        lr_scheduler_type = "constant",
        optim = "adamw_torch",
        weight_decay = 0.0,
        max_grad_norm = 1.0,
        save_strategy = "no",
        eval_strategy = "no",
        logging_steps = 1,
        disable_tqdm = True,
        remove_unused_columns = False,
        dataloader_drop_last = True,
        seed = 0,
    )
    trainer = EvalTrainer(model = model, args = args, train_dataset = rows, eval_dataset = rows[:4])
    assert native.is_native_fsdp2(trainer.model)
    start = {
        n: p.to_local().detach().clone()
        for n, p in trainer.model.named_parameters()
        if isinstance(p, DTensor) and p.requires_grad
    }
    shards = {n: p for n, p in trainer.model.named_parameters() if isinstance(p, DTensor)}
    if mode == "evaluate":
        trainer.evaluate()
    elif mode == "predict":
        trainer.predict(rows[:4])
    trainer.train()
    bound = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    final = {
        n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
        for n, p in trainer.model.named_parameters()
    }
    return {
        "trainable": len(start),
        "bound": sum(id(shards[n]) in bound for n in start),
        "changed": sum(not torch.equal(start[n], shards[n].to_local().detach()) for n in start),
        "final": final,
    }


def _worker(rank, world, port, out, tmp):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
        UNSLOTH_FSDP2 = "1",
    )
    import datetime

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        assert not torch.cuda.is_available()
        native = _load_native()
        _stub_unsloth_save()
        _install_wrapped_trainer_init()
        res = {}
        for peft in (False, True):
            control = _run(native, peft, "none", tmp)
            for mode in ("evaluate", "predict"):
                got = _run(native, peft, mode, tmp)
                res[(peft, mode)] = {
                    "trainable": got["trainable"],
                    "bound": got["bound"],
                    "changed": got["changed"],
                    "control_changed": control["changed"],
                    "max_diff": max(
                        (got["final"][n] - control["final"][n]).abs().max().item()
                        for n in control["final"]
                    ),
                }
        out.put((rank, res))
    except Exception as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        dist.destroy_process_group()


def test_evaluate_before_train_updates_every_shard(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    mp.start_processes(
        _worker,
        args = (2, _free_port(), out, str(tmp_path)),
        nprocs = 2,
        join = True,
        start_method = "spawn",
    )
    results = {}
    while not out.empty():
        rank, r = out.get(timeout = 5)
        results[rank] = r
    assert sorted(results) == [0, 1], results
    for rank, r in results.items():
        print("EVAL_BEFORE_TRAIN", rank, r)
        assert "crash" not in r, r["crash"]
        for key, cell in r.items():
            assert cell["control_changed"] == cell["trainable"], (key, cell)
            assert cell["bound"] == cell["trainable"], (key, cell)
            assert cell["changed"] == cell["trainable"], (key, cell)
            assert cell["max_diff"] == 0.0, (key, cell)
