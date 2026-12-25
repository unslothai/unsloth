# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The two changes of layout an Adafactor run may make at a resume: one process or DDP to native FSDP2, and FSDP2 on
another number of processes. The resumed run continues like the run that never stopped. Every arm trains on the same
four rows per step."""

import json
import os
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PROBE = r"""
import json, os, sys
import unsloth
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[3]))
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
from unsloth.models.fsdp2_native import is_native_fsdp2

folder, resume, world = sys.argv[1], sys.argv[2] or None, int(os.environ.get("WORLD_SIZE", "1"))
generator = torch.Generator().manual_seed(1)
rows = [{"input_ids": x, "labels": x} for x in torch.randint(3, 128, (32, 12), generator = generator)]
torch.manual_seed(0)
model = LlamaForCausalLM(LlamaConfig(
    vocab_size = 128, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
    num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
))
model = get_peft_model(model, LoraConfig(r = 6, target_modules = ["q_proj", "v_proj", "up_proj"]))
args = TrainingArguments(
    output_dir = folder, per_device_train_batch_size = 1, gradient_accumulation_steps = 4 // world,
    max_steps = 4, learning_rate = 5e-2, save_strategy = "steps", save_steps = 2, logging_steps = 1,
    report_to = "none", use_cpu = True, disable_tqdm = True, optim = "adafactor",
)
trainer = Trainer(model = model, args = args, train_dataset = rows)
trainer.train(resume_from_checkpoint = resume)
if trainer.is_world_process_zero():
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    print("PROBE " + json.dumps([is_native_fsdp2(trainer.model), losses]), flush = True)
"""


def _launch(
    folder,
    layout,
    resume = "",
):
    from spawned_exit import rank_command
    from tests._rendezvous_port import free_port

    sizes = dict(item.split("=") for item in layout.split(",")) if layout else {}
    world = int(sizes.get("dp", 1))
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_EP_", "UNSLOTH_CP_"))
        and k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "UNSLOTH_PARALLEL", "UNSLOTH_FSDP2")
        and k != "UNSLOTH_DISABLE_CPU_FALLBACK"
    }
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    if world > 1:
        env.update(
            UNSLOTH_PARALLEL = layout,
            WORLD_SIZE = str(world),
            LOCAL_WORLD_SIZE = str(world),
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = str(free_port()),
        )
    processes = []
    for rank in range(world):
        place = {"RANK": str(rank), "LOCAL_RANK": str(rank)} if world > 1 else {}
        log = open(f"{folder}.{rank}.log", "w+")
        command = rank_command("-c", _PROBE, str(folder), str(resume), str(_ROOT))
        process = subprocess.Popen(
            command, env = {**env, **place}, stdout = log, stderr = subprocess.STDOUT, cwd = folder.parent
        )
        processes.append((process, log))
    text = ""
    try:
        codes = [process.wait(timeout = 600) for process, _ in processes]
    finally:
        for process, log in processes:
            process.kill()
            log.seek(0)
            text += log.read()
            log.close()
    if "No module named 'unsloth_zoo" in text:
        pytest.skip("unsloth_zoo has no CPU backend")
    assert codes == [0] * world, text[-4000:]
    sharded, losses = json.loads(
        next(line[6:] for line in text.splitlines() if line.startswith("PROBE "))
    )
    assert sharded == ("fsdp" in sizes), layout
    return losses


def _adapter(folder):
    from safetensors.torch import load_file
    return load_file(folder / "checkpoint-4" / "adapter_model.safetensors")


@pytest.mark.parametrize(
    "saved, resumed",
    [("", "dp=2,fsdp=1"), ("dp=2", "dp=2,fsdp=1"), ("dp=2,fsdp=1", "dp=4,fsdp=1")],
    ids = ["one_process_to_fsdp2", "ddp_to_fsdp2", "fsdp2_from_2_to_4"],
)
def test_adafactor_resumes_onto_fsdp2(tmp_path, saved, resumed):
    whole, again = tmp_path / "whole", tmp_path / "again"
    losses = _launch(whole, saved)
    resumed_losses = _launch(again, resumed, whole / "checkpoint-2")
    print("ADAFACTOR_RESUME", saved or "one process", "->", resumed, losses, resumed_losses)
    assert len(losses) == 4 and losses[3] != losses[2]
    assert resumed_losses == pytest.approx(losses, abs = 2e-5)
    want, got = _adapter(whole), _adapter(again)
    start = _start(whole)
    assert set(want) == set(got)
    moved = max((want[k] - start[k]).abs().max().item() for k in want)
    off = max((want[k] - got[k]).abs().max().item() for k in want)
    print("ADAFACTOR_RESUME moved", moved, "off", off)
    assert moved > 1e-2 and off < 1e-4 * moved


def _start(folder):
    """The adapter at the resume point."""
    from safetensors.torch import load_file
    return load_file(folder / "checkpoint-2" / "adapter_model.safetensors")
