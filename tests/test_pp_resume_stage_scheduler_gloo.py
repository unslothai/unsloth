# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Pipeline-parallel (gloo, 2 CPU stages) resume of AdamW4bit with embedding_bits=32 and one trainable table. Only
the stage that owns the table gets the extra 32-bit group, so the stages have different group counts while the
shared scheduler.pt held rank 0's base_lrs only: the other stage raised in LambdaLR.load_state_dict. Each stage now
restores its own scheduler, and the resumed run matches the uninterrupted one bit for bit."""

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
out, table = sys.argv[1], sys.argv[3]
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


def trained(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def run(output_dir, resume = None):
    torch.manual_seed(0)
    model, tokenizer = FastLanguageModel.from_pretrained(base, dtype = torch.float32, load_in_4bit = False,
                                                         max_seq_length = 64, use_gradient_checkpointing = False)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = ["q_proj", "v_proj"],
                                             modules_to_save = [table], random_state = 3407,
                                             use_gradient_checkpointing = False)
    args = SFTConfig(
        output_dir = output_dir, per_device_train_batch_size = 2, max_steps = 4, learning_rate = 5e-4,
        save_strategy = "no" if resume else "steps", save_steps = 2, report_to = "none", use_cpu = True,
        disable_tqdm = True, lr_scheduler_type = "linear", warmup_steps = 0, dataloader_num_workers = 0,
        seed = 3407, optim = "adamw_4bit_unsloth", optim_args = "embedding_bits=32", max_length = 64,
        packing = False, dataset_num_proc = 1, bf16 = False, fp16 = False, weight_decay = 0.01,
    )
    log = {"lr": {}, "weights": {}}

    class Snap(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer = None, **kwargs):
            log["groups"] = [len(g["params"]) for g in optimizer.param_groups]

        def on_step_end(self, args, state, control, optimizer = None, **kwargs):
            log["lr"][state.global_step] = [float(g["lr"]) for g in optimizer.param_groups]
            log["weights"][state.global_step] = trained(model)

    trainer = SFTTrainer(model = model, args = args, processing_class = tokenizer, train_dataset = rows,
                         callbacks = [Snap()])
    assert pp_native.is_pipeline_parallel(trainer.model)
    try:
        trainer.train(resume_from_checkpoint = resume)
    except Exception as exc:
        log["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return log


first = run(os.path.join(out, "full"))
result = {"error": first.get("error"), "groups": first.get("groups")}
if "error" not in first:
    second = run(os.path.join(out, "resume"), os.path.join(out, "full", "checkpoint-2"))
    result["resume_error"] = second.get("error")
    result["steps"] = sorted(second["lr"])
    result["lr_differ"] = [s for s in second["lr"] if second["lr"][s] != first["lr"][s]]
    result["weights_differ"] = {
        s: sorted(n for n, t in second["weights"][s].items() if not torch.equal(t, first["weights"][s][n]))
        for s in second["weights"]
    }
with open(os.path.join(out, f"result{rank}.json"), "w") as f:
    json.dump(result, f)
"""


def _port():
    from tests._rendezvous_port import free_port
    return free_port()


@pytest.mark.parametrize("table", ["lm_head", "embed_tokens"])
def test_pp_resume_restores_each_stage_scheduler(tmp_path, table):
    # Same probe as pp_native._check_torch_pipelining, without importing unsloth here.
    import inspect

    try:
        from torch.distributed.pipelining import ScheduleGPipe
    except ImportError:
        pytest.skip(reason = "pipeline parallelism needs torch >= 2.10")
    if "return_outputs" not in inspect.signature(ScheduleGPipe.step).parameters:
        pytest.skip(reason = "pipeline parallelism needs torch >= 2.10")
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
        and k != "UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS"
    }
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
            table,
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
    print(table, results)
    # the table's stage has one more group than the other stage
    assert sorted(len(r["groups"]) for r in results.values()) == [1, 2], results
    for rank, r in results.items():
        assert r["error"] is None and r["resume_error"] is None, results
        assert r["steps"] == [3, 4] and r["lr_differ"] == [], results
        assert all(not names for names in r["weights_differ"].values()), results
