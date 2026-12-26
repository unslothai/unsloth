# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""One rank of test_int8_lora_ddp_gloo.py: Unsloth's Trainer patches, accelerate's DDP and the int8 kernels' CPU path."""

from __future__ import annotations

import os
import traceback

HIDDEN = 128
FLOOR = 40


def _model(torch):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 256,
        hidden_size = HIDDEN,
        intermediate_size = 256,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        max_position_embeddings = 64,
    )
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    lora = LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj", "down_proj"])
    model = get_peft_model(model, lora)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def _rows(
    torch,
    lengths,
    count = 32,
):
    g = torch.Generator().manual_seed(1)
    rows = []
    for i in range(count):
        ids = torch.randint(3, 256, (lengths[i % len(lengths)],), generator = g).tolist()
        rows.append({"input_ids": ids, "labels": ids})
    return rows


def _collate(rows):
    import torch

    width = max(len(r["input_ids"]) for r in rows)
    pad = lambda r, key, value: r[key] + [value] * (width - len(r[key]))
    return {
        "input_ids": torch.tensor([pad(r, "input_ids", 0) for r in rows]),
        "labels": torch.tensor([pad(r, "labels", -100) for r in rows]),
        "attention_mask": torch.tensor(
            [[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"])) for r in rows]
        ),
    }


def _train(case, rank, world, out_dir):
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments

    from unsloth.models import _block_compile, int8_lora_ddp
    from unsloth.models import float8_training as f8t

    model = _model(torch)
    seen = {"grads": None, "enabled": 0}
    mine = case.get("rank", {}).get(rank, {})
    if case.get("pending", True) and mine.get("pending", True):
        model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
        model._unsloth_int8_lora_auto = True
        if world > 1:
            model._unsloth_int8_lora_ddp = int8_lora_ddp.INT8_LORA_DDP_PENDING
    real = _train.enable

    def enable(target, recipe = None):
        seen["enabled"] += 1
        converted = real(target, recipe, allow_cpu = True)
        # What compiling the blocks again does on a GPU.
        _block_compile._CUDAGRAPH_STATE["auto"] = _block_compile._new_auto_state()
        if mine.get("fail"):
            raise RuntimeError("the kernel did not compile")
        return converted

    f8t.enable_fp8_lora = enable
    f8t._int8_lora_auto_no_room = lambda *a, **k: mine.get("no_room")
    if mine.get("exact"):  # what the probe of the first token finds on this card
        found = {id(m): n for n, m in model.named_modules() if n.endswith(mine["exact"])}
        f8t._fp8_lora_owner(model).__dict__[f8t._INT8_EXACT] = found
    if world == 1 and case.get("pending", True):
        enable(model, f8t.INT8_LORA_RECIPE)

    class InOrder(Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    class Watch(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            if seen["grads"] is None:
                seen["grads"] = {
                    n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
                }

    args = TrainingArguments(
        output_dir = out_dir,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1 if world > 1 else 2,
        max_steps = case.get("steps", 2),
        learning_rate = 1e-3,
        logging_steps = 1,
        report_to = "none",
        save_strategy = "steps" if case.get("save") else "no",
        save_steps = 2,
        save_only_model = True,  # transformers 4.57 cannot load an optimizer to the CPU under DDP
        optim = "adamw_torch",
        lr_scheduler_type = "constant",
        use_cpu = True,
        bf16 = False,
        ddp_backend = "gloo" if world > 1 else None,
    )
    trainer = InOrder(
        model = model,
        args = args,
        train_dataset = _rows(torch, case["lengths"]),
        data_collator = _collate,
        callbacks = [Watch()],
    )
    resume = case.get("resume")
    trainer.train(resume_from_checkpoint = os.path.join(out_dir, resume) if resume else None)
    if case.get("again"):
        trainer.train()
    attached = sum("_unsloth_fp8_lora" in m.__dict__ for m in model.modules())
    f8t.enable_fp8_lora = real
    session = _block_compile._CUDAGRAPH_STATE["auto"]["ddp"]
    return {
        "graph_votes": bool(session) and session["owner"]() is trainer.model_wrapped,
        "wrapper": type(trainer.model_wrapped).__name__,
        "mode": int8_lora_ddp.mode(model),
        "int8_layers": attached,
        "enabled": seen["enabled"],
        "record": trainer.state.stateful_callbacks.get(int8_lora_ddp.RECORD_KEY),
        "losses": [h["loss"] for h in trainer.state.log_history if "loss" in h],
        "grads": {k: v.tolist() for k, v in seen["grads"].items()},
        "weights": {n: p.detach().tolist() for n, p in model.named_parameters() if p.requires_grad},
    }


def _cpu_kernels(torch, int8_lora):
    """The int8 GEMMs need a GPU: on the CPU the same int8 weight codes, multiplied in float32."""

    def fwd(
        x,
        wq,
        ws,
        delta = None,
    ):
        y = (x.float() @ int8_lora.dequantize_weight(wq, ws, torch.float32, torch_only = True).T).to(
            x.dtype
        )
        return y if delta is None else y + delta

    def dgrad(dy, wq, ws, wqt, delta):
        g = (dy.float() @ int8_lora.dequantize_weight(wq, ws, torch.float32, torch_only = True)).to(
            dy.dtype
        )
        return g if delta is None else g + delta

    int8_lora.int8_lora_fwd, int8_lora.int8_lora_dgrad = fwd, dgrad


def pend(
    model,
    rank,
    world,
    no_room_on = None,
):
    """For test_parallel_cp_compose_gloo.py's runner: the int8 base waits for the first step, or in one process is on
    from the start. Returns what to report after training."""
    import torch

    from unsloth.kernels import fp8_lora, int8_lora
    from unsloth.models import float8_training as f8t
    from unsloth.models import int8_lora_ddp

    fp8_lora._OFFLOAD_CPU_WEIGHTS = True
    _cpu_kernels(torch, int8_lora)
    calls, fwd, enable = [], int8_lora.int8_lora_fwd, f8t.enable_fp8_lora
    int8_lora.int8_lora_fwd = lambda *a, **k: (calls.append(1), fwd(*a, **k))[1]
    f8t.enable_fp8_lora = lambda m, recipe = None: enable(m, recipe, allow_cpu = True)
    f8t._int8_lora_auto_no_room = lambda *a, **k: (
        "1 MiB free GPU memory" if rank == no_room_on else None
    )
    model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
    model._unsloth_int8_lora_auto = True
    if world > 1:
        model._unsloth_int8_lora_ddp = int8_lora_ddp.INT8_LORA_DDP_PENDING
    else:
        f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE)
    return lambda trainer: {
        "layers": sum("_unsloth_fp8_lora" in m.__dict__ for m in model.modules()),
        "forwards": len(calls),
        "record": trainer.state.stateful_callbacks.get(int8_lora_ddp.RECORD_KEY),
    }


def run_rank(rank, world, port, queue, cases, out_dir):
    os.environ.update(
        CUDA_VISIBLE_DEVICES = "",
        ACCELERATE_USE_CPU = "true",
        UNSLOTH_IS_PRESENT = "1",
        UNSLOTH_DISABLE_CPU_FALLBACK = "0",
        UNSLOTH_INT8_LORA_MIN_HIDDEN = "0",
        UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS = str(FLOOR),
        UNSLOTH_BLOCK_COMPILE = "0",
    )
    if world > 1:
        os.environ.update(
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = str(port),
            RANK = str(rank),
            LOCAL_RANK = str(rank),
            WORLD_SIZE = str(world),
            LOCAL_WORLD_SIZE = str(world),
        )
    out = {}
    try:
        import unsloth  # noqa: F401
        import torch

        from transformers import Trainer

        from unsloth.kernels import fp8_lora, int8_lora
        from unsloth.models import float8_training as f8t
        from unsloth.models._utils import patch_gradient_accumulation_fix

        torch.set_num_threads(1)
        fp8_lora._OFFLOAD_CPU_WEIGHTS = (
            True  # the CPU stands in for the GPU: masters leave it, int8 always runs
        )
        _cpu_kernels(torch, int8_lora)
        patch_gradient_accumulation_fix(Trainer)
        _train.enable = f8t.enable_fp8_lora
        for name, case in cases:
            out[name] = _train(case, rank, world, os.path.join(out_dir, case.get("dir", name)))
        queue.put((rank, out))
    except BaseException:
        queue.put((rank, {"error": traceback.format_exc()}))
