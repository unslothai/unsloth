# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU pipeline parallel resume of a lora_dtype = bfloat16 run whose optimizer trains the adapters in float32
(AdamW4bit, SGD): the checkpointed float32 LoRA weights must come back bit exact, not rounded through bfloat16."""

from __future__ import annotations

import json
import os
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
from datasets import Dataset
from transformers import Qwen3Config, Qwen3ForCausalLM, TrainerCallback
from trl import SFTConfig, SFTTrainer
from unsloth.models import pp_native

assert not torch.cuda.is_available()
out, optim = sys.argv[1], sys.argv[3]
rank = int(os.environ["RANK"])
torch.set_num_threads(1)
base = os.path.join(out, "base")
if rank == 0:
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(
        vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, head_dim = 32,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 64, tie_word_embeddings = False,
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
rows = Dataset.from_list([{"input_ids": [(3 + 7 * i + j) % 120 + 3 for j in range(24)]} for i in range(16)])


def lora(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad and "lora_" in n}


class Snap(TrainerCallback):
    def __init__(self, model, log):
        self.model, self.log = model, log

    def on_train_begin(self, args, state, control, **kwargs):
        self.log[("begin", state.global_step)] = lora(self.model)

    def on_step_end(self, args, state, control, **kwargs):
        self.log[("end", state.global_step)] = lora(self.model)


def run(output_dir, resume = None):
    model, tokenizer = FastLanguageModel.from_pretrained(base, dtype = torch.bfloat16, load_in_4bit = False,
                                                         max_seq_length = 64)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = ["q_proj", "v_proj"],
                                             lora_dtype = torch.bfloat16, random_state = 3407)
    if not all(p.dtype == torch.bfloat16 for p in model.parameters() if p.requires_grad):
        return None
    args = SFTConfig(
        output_dir = output_dir, per_device_train_batch_size = 2, max_steps = 3, learning_rate = 2e-5,
        save_strategy = "no" if resume else "steps", save_steps = 2, report_to = "none", use_cpu = True,
        disable_tqdm = True, lr_scheduler_type = "constant", dataloader_num_workers = 0, seed = 3407, optim = optim,
        max_length = 64, packing = False, dataset_num_proc = 1, bf16 = False, fp16 = False, weight_decay = 0.0,
    )
    log = {}
    trainer = SFTTrainer(model = model, args = args, processing_class = tokenizer, train_dataset = rows,
                         callbacks = [Snap(model, log)])
    assert pp_native.is_pipeline_parallel(trainer.model)
    trainer.train(resume_from_checkpoint = resume)
    return log


first = run(os.path.join(out, "full"))
result = {"bf16": first is not None}
if first is not None:
    second = run(os.path.join(out, "resume"), os.path.join(out, "full", "checkpoint-2"))
    initial, saved, loaded = first[("begin", 0)], first[("end", 2)], second[("begin", 2)]
    assert saved.keys() == loaded.keys() and saved
    result.update(
        n = len(saved),
        dtypes = sorted({str(t.dtype) for t in loaded.values()}),
        moved = sum((saved[k] != initial[k]).sum().item() for k in saved),
        reset = sum(((saved[k] != initial[k]) & (loaded[k] == initial[k])).sum().item() for k in saved),
        differ = sum(not torch.equal(saved[k], loaded[k]) for k in saved),
        final_differ = sum(not torch.equal(first[("end", 3)][k], second[("end", 3)][k]) for k in saved),
    )
    import hashlib
    digest = hashlib.sha256()
    for step in (1, 2, 3):
        for k, t in sorted(first[("end", step)].items()):
            digest.update(k.encode() + str(t.dtype).encode() + t.float().numpy().tobytes())
    result["fresh"] = digest.hexdigest()[:16]
with open(os.path.join(out, f"result{rank}.json"), "w") as f:
    json.dump(result, f)
"""


def _port():
    from tests._rendezvous_port import free_port
    return free_port()


@pytest.mark.parametrize("optim", ["adamw_4bit_unsloth", "sgd", "adamw_torch"])
def test_pp_resume_keeps_float32_lora_of_bf16_request(tmp_path, optim):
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
    env.pop("UNSLOTH_BF16_STOCHASTIC_ROUNDING", None)
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_PP_SIZE = "2",
        WANDB_DISABLED = "true",
        OMP_NUM_THREADS = "1",
        MKL_NUM_THREADS = "1",
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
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
    files = [tmp_path / f"result{rank}.json" for rank in (0, 1)]
    assert proc.returncode == 0 and all(f.is_file() for f in files), (
        proc.stdout[-3000:] + proc.stderr[-3000:]
    )
    results = {rank: json.loads(f.read_text()) for rank, f in enumerate(files)}
    print(optim, results)
    if not all(r["bf16"] for r in results.values()):
        pytest.skip(
            reason = f"CPU without bfloat16 support refuses lora_dtype = torch.bfloat16: {results}"
        )
    want = "torch.bfloat16" if optim == "adamw_torch" else "torch.float32"
    for rank, r in results.items():
        assert r["n"] > 0 and r["moved"] > 0, results
        assert r["dtypes"] == [want], results
        # Each stage resumes the exact weights it saved and then follows the uninterrupted run.
        assert r["reset"] == 0 and r["differ"] == 0 and r["final_differ"] == 0, results
