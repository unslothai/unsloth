# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Native FSDP2 (gloo, 2 CPU ranks) LoRA with PEFT trainable_token_indices on both untied tables, under
AdamW4bit and Muon. Optimizer construction read the token wrapper's merged .weight, which PEFT builds with
index_copy on the sharded table outside forward and aborted before step 1 with "got mixed torch.Tensor and
DTensor". Now training starts, the token rows are stepped, and a resume from the step-2 checkpoint
reproduces the uninterrupted run bit for bit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys, warnings
from pathlib import Path

out, root, optim, fmt = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
import unsloth
from unsloth import FastLanguageModel
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import torch
import torch.distributed as dist
import tokenizers
import transformers
import trl
from datasets import Dataset
from torch.distributed.tensor import DTensor
from transformers import PreTrainedTokenizerFast, TrainerCallback

assert not torch.cuda.is_available()
from unsloth.models import fsdp2_native

warnings.simplefilter("ignore")
dist.init_process_group("gloo")
rank = dist.get_rank()
fixture = out / "fixture"
if rank == 0:
    torch.manual_seed(190)
    transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
        vocab_size = 512, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 256,
        tie_word_embeddings = False, bos_token_id = 3, eos_token_id = 2, pad_token_id = None,
    )).save_pretrained(fixture)
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(512)}, unk_token = "t0"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tk, unk_token = "t0", pad_token = "t1", eos_token = "t2",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(fixture)
dist.barrier()
ROWS = [4, 6, 7]


def local(x):
    x = x.to_local() if isinstance(x, DTensor) else x
    return x.detach().clone()


def run(tag, resume = None):
    torch.manual_seed(601)
    model, tok = FastLanguageModel.from_pretrained(
        str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
        use_gradient_checkpointing = False, local_files_only = True, attn_implementation = "sdpa",
    )
    model = FastLanguageModel.get_peft_model(
        model, r = 8, lora_alpha = 16, lora_dropout = 0, target_modules = ["q_proj", "v_proj"],
        trainable_token_indices = {"embed_tokens": ROWS, "lm_head": ROWS},
        use_gradient_checkpointing = False, random_state = 3407,
    )
    rows = [dict(input_ids = [3, 4, i + 8, 6, 33, i + 321, 7, 407, 2]) for i in range(16)]
    args = trl.SFTConfig(
        output_dir = str(out / tag), use_cpu = True, bf16 = False, fp16 = False, optim = optim,
        max_steps = 4, per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_length = 64,
        dataset_num_proc = 1, lr_scheduler_type = "linear", warmup_steps = 0, learning_rate = 1e-3,
        weight_decay = 0.01, report_to = "none", logging_steps = 1, save_strategy = "steps", save_steps = 2,
        disable_tqdm = True, gradient_checkpointing = False, seed = 425,
    )
    res = {"weights": {}}

    class Record(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            res["weights"][state.global_step] = {
                n: local(p) for n, p in model.named_parameters() if p.requires_grad
            }

    trainer = trl.SFTTrainer(
        model = model, processing_class = tok, args = args,
        train_dataset = Dataset.from_list(rows), callbacks = [Record()],
    )
    assert fsdp2_native.is_native_fsdp2(model)
    start = {n: local(p) for n, p in model.named_parameters() if "trainable_tokens_delta" in n}
    assert len(start) == 2, list(start)
    try:
        trainer.train(resume_from_checkpoint = resume)
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    dist.barrier()
    return res, start


results = {}
full, start = run("full")
results["error"] = full.get("error")
if "error" not in full:
    ckpt = out / "full" / "checkpoint-2"
    assert (ckpt / ("optimizer_dcp" if fmt == "dcp" else "optimizer.pt")).exists(), sorted(os.listdir(ckpt))
    resumed, _ = run("resume", str(ckpt))
    results["resume_error"] = resumed.get("error")
    results["moved"] = sorted(n for n, w in start.items() if not torch.equal(w, full["weights"][2][n]))
    results["steps"] = sorted(resumed["weights"])
    results["differ"] = {
        step: sorted(n for n, w in resumed["weights"][step].items() if not torch.equal(w, full["weights"][step][n]))
        for step in resumed["weights"]
    }
(out / f"result{rank}.json").write_text(json.dumps(results))
dist.destroy_process_group()
"""


@pytest.mark.skipif(
    tuple(int(x) for x in __import__("torch").__version__.split("+")[0].split(".")[:2]) < (2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails ('Stream' object has no attribute 'record_event')",
)
@pytest.mark.parametrize(
    "optim, fmt",
    [("adamw_4bit_unsloth", "full"), ("adamw_4bit_unsloth", "dcp"), ("muon", "full")],
)
def test_native_fsdp2_trainable_token_rows_train_and_resume(tmp_path, optim, fmt):
    pytest.importorskip("trl")
    pytest.importorskip("peft")
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_EP_", "UNSLOTH_CP_"))
        and k != "UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS"
    }
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_NO_LOCAL_GPU = "1",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_CPU_COMPILE = "0",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_CPU_ADAMW4BIT_NATIVE = "0",
        UNSLOTH_CPU_SR_NATIVE = "0",
        OMP_NUM_THREADS = "1",
        MKL_NUM_THREADS = "1",
        WANDB_DISABLED = "true",
        HF_HUB_OFFLINE = "1",
        ACCELERATE_USE_CPU = "true",
        GLOO_SOCKET_IFNAME = "lo",
        TORCHINDUCTOR_CACHE_DIR = str(tmp_path / "inductor"),
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
        UNSLOTH_FSDP2 = "1",
        UNSLOTH_FSDP2_DCP_OPTIM = "1" if fmt == "dcp" else "0",
    )
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(probe), str(tmp_path), str(_ROOT), optim, fmt]
    proc = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 1500, cwd = tmp_path)
    files = [tmp_path / f"result{rank}.json" for rank in (0, 1)]
    assert proc.returncode == 0 and all(f.is_file() for f in files), (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    for rank, f in enumerate(files):
        res = json.loads(f.read_text())
        print(rank, json.dumps(res))
        assert res["error"] is None and res["resume_error"] is None, (rank, res)
        # both token-row deltas (embed_tokens and lm_head) were stepped
        assert len(res["moved"]) == 2, (rank, res)
        assert res["steps"] == [3, 4], (rank, res)
        assert all(not names for names in res["differ"].values()), (rank, res)
