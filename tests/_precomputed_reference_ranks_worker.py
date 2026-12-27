# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""One rank of test_precomputed_reference_ranks_gloo.py."""

import json
import os
import sys
from pathlib import Path

out, name = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
import test_trl_fake_train_cpu as cpu  # noqa: E402
import pytest  # noqa: E402

patch = pytest.MonkeyPatch()
cpu._fake_cpu_gpu(patch)
import unsloth  # noqa: E402, F401
import datasets  # noqa: E402
import peft  # noqa: E402
import torch  # noqa: E402
import trl  # noqa: E402

patch.setattr(torch, "compile", cpu._eager_compile)
torch._dynamo.config.disable = True
rank = int(os.environ["RANK"])
torch.distributed.init_process_group("gloo")


def rows(count):
    words = ("sun", "tree", "road", "fish", "lamp")
    pairs = [
        dict(prompt = f"Hi {words[i % 5]}", chosen = f" hello {i}", rejected = " go" * (1 + i % 3))
        for i in range(count)
    ]
    if name == "DPO":
        return pairs
    return [
        dict(prompt = p["prompt"], completion = p[side], label = side == "chosen")
        for p in pairs
        for side in ("chosen", "rejected")
    ]


def split(kind, count, label):
    if kind == "memory":
        return datasets.Dataset.from_list(rows(count))
    folder = out / f"{label}_{count}"
    if rank == 0 and not folder.exists():
        datasets.Dataset.from_list(rows(count)).save_to_disk(str(folder))
    torch.distributed.barrier()
    return datasets.load_from_disk(str(folder))


def run(
    case,
    train,
    evaluation,
    caching = True,
):
    (datasets.enable_caching if caching else datasets.disable_caching)()
    torch.manual_seed(3407)
    model, tok = cpu._load_plain()
    model = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    args = getattr(trl, name + "Config")(
        output_dir = str(out / f"o_{case}"),
        per_device_train_batch_size = 2,
        per_device_eval_batch_size = 2,
        max_steps = 1,
        precompute_ref_log_probs = True,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        bf16 = False,
        fp16 = False,
        optim = "adamw_torch",
        seed = 3407,
    )
    trainer = getattr(trl, name + "Trainer")(
        model = model,
        processing_class = tok,
        args = args,
        train_dataset = split(train, 5, case),
        eval_dataset = split(evaluation, 3, case),
    )
    trainer.train()
    loss = trainer.evaluate()["eval_loss"]
    scores = [
        [d[c] for c in sorted(d.column_names) if c.startswith("ref_") or c == "reference_logps"]
        for d in (trainer.train_dataset, trainer.eval_dataset)
    ]
    return dict(eval_loss = loss, scores = [[list(c) for c in s] for s in scores])


# An error on one rank ends the process: the launcher then stops the other, which waits for it.
results = {
    "memory": run("memory", "memory", "memory"),
    "disk": run("disk", "disk", "disk"),
    "disk_train_memory_eval": run("mixed", "disk", "memory"),
    "disk_without_caching": run("nocache", "disk", "disk", caching = False),
}
(out / f"rank{rank}.json").write_text(json.dumps(results), encoding = "utf-8")
torch.distributed.destroy_process_group()
