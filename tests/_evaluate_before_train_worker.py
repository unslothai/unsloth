# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""One rank of test_evaluate_before_train_gloo.py."""

import json
import os
import sys
from pathlib import Path

import torch

real_compile = torch.compile
out, name = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
import test_trl_fake_train_cpu as cpu  # noqa: E402
import pytest  # noqa: E402

patch = pytest.MonkeyPatch()
cpu._fake_cpu_gpu(patch)
import unsloth  # noqa: E402, F401
import datasets  # noqa: E402
import peft  # noqa: E402
import trl  # noqa: E402

patch.setattr(torch, "compile", cpu._eager_compile)
torch._dynamo.config.disable = True
rank = int(os.environ["RANK"])
torch.distributed.init_process_group("gloo")
WORDS = ("sun", "tree", "road", "fish", "lamp", "moon", "bird", "sand")


def lora():
    torch.manual_seed(3407)
    model, tok = cpu._load_plain()
    model.enable_input_require_grads()  # Transformers 4 with gradient checkpointing
    if name == "GRPO":
        cpu._guard_finite_logits(model)
    return peft.get_peft_model(
        model, peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"])
    ), tok


def build(case, model, tok, **more):
    more.setdefault("bf16", False)
    common = dict(
        output_dir = str(out / f"o_{case}"),
        per_device_train_batch_size = 2,
        per_device_eval_batch_size = 2,
        max_steps = 2,
        learning_rate = 1e-2,
        warmup_steps = 0,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        fp16 = False,
        optim = "sgd",
        max_grad_norm = 0.0,
        seed = 3407,
        **more,
    )
    if name == "SFT":
        rows = datasets.Dataset.from_list(
            [{"text": f"{w} " * (3 + i)} for i, w in enumerate(WORDS)]
        )
        args = trl.SFTConfig(dataset_text_field = "text", max_length = 32, **common)
        return trl.SFTTrainer(
            model = model, processing_class = tok, args = args, train_dataset = rows, eval_dataset = rows
        )
    rows = datasets.Dataset.from_list([{"prompt": f"Say {w}"} for w in WORDS])
    args = trl.GRPOConfig(
        num_generations = 2, max_completion_length = 6, beta = 0.0, use_vllm = False, **common
    )
    return trl.GRPOTrainer(
        model = model,
        processing_class = tok,
        reward_funcs = [lambda completions, **k: [float(sum(map(ord, c)) % 7) for c in completions]],
        args = args,
        train_dataset = rows,
        eval_dataset = rows.select(range(4)),
    )


def run(
    case,
    *order,
    own_forward = False,
    **more,
):
    model, tok = lora()
    if own_forward:
        bound = model.forward
        model.forward = lambda *args, **kwargs: bound(*args, **kwargs)
    trainer = build(case, model, tok, **more)
    wrapped, depths = [], []
    step, raw = trainer.training_step, model

    def training_step(model, *args, **kwargs):
        # Here, as Unsloth takes autocast off again when train() returns.
        forward, depth = raw.forward, 0
        while forward is not None:
            forward = getattr(forward, "__func__", forward)
            depth += "convert_outputs_to_fp32" in forward.__qualname__
            forward = getattr(forward, "__wrapped__", None)
            forward = getattr(forward, "model_forward", forward)
        depths.append(depth)
        wrapped.append(
            any(isinstance(m, torch.nn.parallel.DistributedDataParallel) for m in model.modules())
        )
        return step(model, *args, **kwargs)

    trainer.training_step = training_step
    for call in order:
        torch.manual_seed(100 + rank)
        if call == "other":  # another trainer of the same model evaluates
            build(case + "_other", model, tok, **more).evaluate()
        elif call == "predict":
            trainer.predict(trainer.eval_dataset)
        else:
            getattr(trainer, call)()
    weights = torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad])
    prepared = sum(m is model for m in trainer.accelerator._models)
    compiled = hasattr(trainer.model_wrapped, "_orig_mod")
    return dict(
        weights = weights.tolist(),
        ddp = wrapped,
        depth = max(depths),
        prepared = prepared,
        compiled = compiled,
    )


results = {
    "train": run("train", "train"),
    "evaluate_train": run("evaluate_train", "evaluate", "train"),
    "eval_on_start": run("eval_on_start", "train", eval_on_start = True),
    "train_train": run("train_train", "train", "train"),
    "train_evaluate_train": run("train_evaluate_train", "train", "evaluate", "train"),
    "evaluate_train_train": run("evaluate_train_train", "evaluate", "train", "train"),
    "other_trainer": run("other_trainer", "other", "train"),
    "bf16": run("bf16", "train", bf16 = True),
    "bf16_evaluate_train": run("bf16_evaluate_train", "evaluate", "train", bf16 = True),
    "bf16_own_forward": run("bf16_own_forward", "evaluate", "train", own_forward = True, bf16 = True),
}
if name == "SFT":
    results["predict_train"] = run("predict_train", "predict", "train")
    torch._dynamo.config.disable = False
    torch.compile = real_compile  # accelerate swaps `model_wrapped` for the compiled model
    options = dict(torch_compile = True, torch_compile_backend = "eager")
    results["compile_train"] = run("compile_train", "train", **options)
    results["compile_evaluate_train"] = run(
        "compile_evaluate_train", "evaluate", "train", **options
    )
    assert results["compile_evaluate_train"]["compiled"]
(out / f"rank{rank}.json").write_text(json.dumps(results), encoding = "utf-8")
torch.distributed.destroy_process_group()
