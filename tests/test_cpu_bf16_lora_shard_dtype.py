# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU lora_dtype = bfloat16 under native TP / FSDP2 with an optimizer that cannot round stochastically
(AdamW4bit, SGD): the adapters fall back to float32. Casting them after sharding left float32 DTensors over
bfloat16 local shards, so the TP adapter save and the FSDP2 optimizer checkpoint failed."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
import unsloth
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
from datasets import Dataset
from transformers import LlamaConfig, LlamaForCausalLM, TrainerCallback
from trl import SFTConfig, SFTTrainer

out, optim = sys.argv[1], sys.argv[3]
rank = int(os.environ["RANK"])
torch.set_num_threads(1)
base = os.path.join(out, "base")
if rank == 0:
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
    )).save_pretrained(base)
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    words = Tokenizer(models.WordLevel({f"w{i}": i for i in range(128)}, unk_token = "w0"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object = words, unk_token = "w0", pad_token = "w1", eos_token = "w2").save_pretrained(base)
else:
    import time
    while not os.path.exists(os.path.join(base, "tokenizer_config.json")):
        time.sleep(0.2)
    time.sleep(1)
rows = Dataset.from_list([{"input_ids": list(range(3, 19))} for _ in range(16)])
seen = []


class Begin(TrainerCallback):
    def on_train_begin(self, args, state, control, model = None, **kwargs):
        ps = [p for p in model.parameters() if p.requires_grad]
        local = lambda p: p.to_local() if hasattr(p, "to_local") else p
        seen.append({
            "dtensors": sum(hasattr(p, "to_local") for p in ps),
            "n": len(ps),
            "mismatch": sum(p.dtype != local(p).dtype for p in ps),
            "dtypes": sorted({str(local(p).dtype) for p in ps}),
        })


def run(output_dir, resume = None):
    model, tokenizer = FastLanguageModel.from_pretrained(base, dtype = torch.bfloat16, load_in_4bit = False,
                                                 max_seq_length = 32)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = ["q_proj", "v_proj"],
                                             lora_dtype = torch.bfloat16, random_state = 3407)
    if not all(p.dtype == torch.bfloat16 for p in model.parameters() if p.requires_grad):
        return None
    args = SFTConfig(
        output_dir = output_dir, per_device_train_batch_size = 2, max_steps = 2, learning_rate = 2e-4,
        save_strategy = "no" if resume else "steps", save_steps = 1, report_to = "none", use_cpu = True,
        disable_tqdm = True, lr_scheduler_type = "constant", dataloader_num_workers = 0, seed = 3407, optim = optim,
        max_length = 32, packing = False, dataset_num_proc = 1, bf16 = False, fp16 = False,
    )
    trainer = SFTTrainer(model = model, args = args, processing_class = tokenizer, train_dataset = rows,
                         callbacks = [Begin()])
    return trainer.train(resume_from_checkpoint = resume).training_loss


first = run(os.path.join(out, "full"))
if first is not None:
    run(os.path.join(out, "resume"), os.path.join(out, "full", "checkpoint-1"))
if rank == 0:
    print("RESULT " + json.dumps({"bf16": first is not None, "seen": seen}), flush = True)
"""


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize(
    "layout, optim",
    [("tp", "sgd"), ("tp", "adamw_4bit_unsloth"), ("fsdp2", "adamw_4bit_unsloth")],
)
def test_cpu_bf16_lora_float32_fallback_before_sharding(tmp_path, layout, optim):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_EP_", "UNSLOTH_CP_", "UNSLOTH_FSDP2")
        )
        and k
        not in (
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "UNSLOTH_DISABLE_CPU_FALLBACK",
            "UNSLOTH_PARALLEL",
        )
    }
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        WANDB_DISABLED = "true",
        OMP_NUM_THREADS = "1",
        MKL_NUM_THREADS = "1",
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    env["UNSLOTH_TP_SIZE" if layout == "tp" else "UNSLOTH_FSDP2"] = "2" if layout == "tp" else "1"
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=2",
            f"--master_port={_port()}",
            str(probe),
            str(tmp_path),
            str(_ROOT),
            optim,
        ],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads(lines[-1][7:])
    print(result)
    if not result["bf16"]:
        pytest.skip(f"CPU without bfloat16 support refuses lora_dtype = torch.bfloat16: {result}")
    assert len(result["seen"]) == 2, result  # the fresh run and the resume both trained
    for seen in result["seen"]:
        assert seen["n"] == seen["dtensors"] == 4, result
        assert seen["mismatch"] == 0, result
        assert seen["dtypes"] == ["torch.float32"], result
