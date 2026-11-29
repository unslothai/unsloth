# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""One gloo rank for test_layer_major_fsdp2_gloo.py: transformers.Trainer with a sharded native FSDP2 LoRA model (tiny
Qwen3, fp32, GA 4, padded variable-length rows, num_items_in_batch normalisation across ranks, gradient clipping)
and Trainer.training_step patched for layer-major windows. Prints one TRAINER_REPORT line per rank:

- UNSLOTH_FSDP2_LAYER_MAJOR=0: no window (the kill switch);
- =1: a window from the first step, =auto: from the third (two measured standard steps); both bitwise equal to the
  kill-switch run in logged losses, the gradients the optimizer saw at every step and the final weights;
- resume: a windowed run saved at step 2, resumed into a fresh sharded model, ends bitwise equal to the
  uninterrupted run."""

import datetime
import importlib.util
import json
import os
import sys

import torch
import torch.distributed as dist
import transformers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _layer_major_fsdp2_worker as W  # noqa: E402

STEPS, GA, PER_RANK = 4, 4, 2


def load_ga():
    spec = importlib.util.spec_from_file_location(
        "unsloth.models._layer_major_ga",
        os.path.join(W.ROOT, "unsloth", "models", "_layer_major_ga.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.patch_layer_major_gradient_accumulation(transformers.Trainer)
    return mod


def rows(n = 64):
    g = torch.Generator().manual_seed(7)
    return [
        {
            "input_ids": torch.randint(
                3, 256, (6 + int(torch.randint(0, 10, (1,), generator = g)),), generator = g
            )
        }
        for _ in range(n)
    ]


def collate(batch):
    n = max(len(r["input_ids"]) for r in batch)
    ids = torch.zeros(len(batch), n, dtype = torch.long)
    mask = torch.zeros(len(batch), n, dtype = torch.long)
    for k, r in enumerate(batch):
        ids[k, : len(r["input_ids"])] = r["input_ids"]
        mask[k, : len(r["input_ids"])] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": ids.masked_fill(mask == 0, -100)}


class Grads(transformers.TrainerCallback):
    def __init__(self, model):
        self.model = model
        self.steps = []

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.steps.append(W.full_grads(self.model))


def args_for(
    out,
    max_steps = STEPS,
    save = False,
):
    return transformers.TrainingArguments(
        output_dir = out,
        per_device_train_batch_size = PER_RANK,
        gradient_accumulation_steps = GA,
        max_steps = max_steps,
        learning_rate = 1e-2,
        lr_scheduler_type = "constant",
        optim = "adamw_torch",
        max_grad_norm = 1.0,
        logging_steps = 1,
        average_tokens_across_devices = True,
        report_to = [],
        save_strategy = "steps" if save else "no",
        save_steps = 2,
        use_cpu = True,
        seed = 0,
        data_seed = 0,
        dataloader_num_workers = 0,
        disable_tqdm = True,
        remove_unused_columns = False,
    )


def train(
    engine,
    native,
    lmf,
    ga_mod,
    out,
    mode,
    max_steps = STEPS,
    save = False,
    resume = None,
    kind = "lora",
):
    os.environ["UNSLOTH_FSDP2_LAYER_MAJOR"] = mode
    model = W.build(native, kind)
    trainer = transformers.Trainer(
        model = model,
        args = args_for(out, max_steps, save),
        train_dataset = rows(),
        data_collator = collate,
    )
    grads = Grads(model)
    trainer.add_callback(grads)
    engine.layer_major_stats(reset = True)
    for k in lmf.FSDP2_STATS:
        lmf.FSDP2_STATS[k] = 0
    counter = W.Counter()
    import contextlib
    import io

    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            trainer.train(resume_from_checkpoint = resume)
    finally:
        counter.close()
    stats = engine.layer_major_stats()
    logs = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    return {
        "grads": grads.steps,
        "weights": W.full_weights(model),
        "logs": logs,
        "windows": stats["windows"],
        "aborts": stats["aborts"],
        "last_abort": stats["last_abort"],
        "fsdp2": dict(lmf.FSDP2_STATS),
        "gathers": counter.gathers,
        "printed": printed.getvalue()[-2000:],
    }


def main(tmp, zoo_dir):
    torch.set_num_threads(1)
    os.environ["UNSLOTH_FSDP2"] = "1"
    dist.init_process_group("gloo", timeout = datetime.timedelta(seconds = 300))
    sys.path.insert(0, zoo_dir)
    engine, native, lmf = W.load(zoo_dir)
    from test_fsdp2_native_trainer_ckpt_gloo import _stub_unsloth_save

    _stub_unsloth_save()  # unsloth/save.py needs the whole package (GPU); checkpoints need only its PEFT selector
    ga_mod = load_ga()
    rank = dist.get_rank()
    report = {}
    off = train(engine, native, lmf, ga_mod, os.path.join(tmp, "off"), "0")
    for mode in ("1", "auto"):
        on = train(engine, native, lmf, ga_mod, os.path.join(tmp, f"on_{mode}"), mode)
        report[mode] = {
            "windows": on["windows"],
            "aborts": on["aborts"],
            "last_abort": on["last_abort"],
            "fsdp2": on["fsdp2"],
            "gathers": on["gathers"],
            "logs_equal": on["logs"] == off["logs"] and len(off["logs"]) == STEPS,
            "grads_bitwise": W.bitwise(on["grads"], off["grads"]) and len(off["grads"]) == STEPS,
            "weights_bitwise": W.bitwise([on["weights"]], [off["weights"]]),
            "max_grad_diff": W.max_diff(on["grads"], off["grads"]),
            "printed_on": "layer by layer" in on["printed"],
        }
    report["off"] = {"windows": off["windows"], "gathers": off["gathers"], "fsdp2": off["fsdp2"]}
    # Full fine-tuning with a tied input embedding / output head: refused before any window (no drain gathers).
    tied = train(engine, native, lmf, ga_mod, os.path.join(tmp, "tied"), "1", kind = "full_tied")
    report["tied"] = {
        "windows": tied["windows"],
        "aborts": tied["aborts"],
        "fsdp2": tied["fsdp2"],
        "printed": "share a trainable weight" in tied["printed"],
    }
    # Resume: a windowed run that checkpoints at step 2; a fresh model resumes from it, windows on.
    full = train(engine, native, lmf, ga_mod, os.path.join(tmp, "resume_full"), "1", save = True)
    dist.barrier()
    resumed = train(
        engine,
        native,
        lmf,
        ga_mod,
        os.path.join(tmp, "resume_full"),
        "1",
        resume = os.path.join(tmp, "resume_full", "checkpoint-2"),
    )
    report["resume"] = {
        "windows_full": full["windows"],
        "windows_resumed": resumed["windows"],
        "weights_bitwise_vs_uninterrupted": W.bitwise([resumed["weights"]], [full["weights"]]),
        "weights_bitwise_vs_off": W.bitwise([resumed["weights"]], [off["weights"]]),
        "resumed_grads_bitwise": W.bitwise(resumed["grads"], full["grads"][2:])
        and len(resumed["grads"]) == 2,
    }
    with open(os.path.join(tmp, f"TRAINER_REPORT_{rank}.json"), "w") as f:
        json.dump(report, f)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
