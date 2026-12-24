# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Native FSDP2 (gloo, 2 CPU ranks) with UNSLOTH_FSDP2_DCP_OPTIM=1: an AdamW4bit run saves its packed
4-bit moments into optimizer_dcp/. Resuming that checkpoint with optim = "adamw_torch" used to keep the
packed codes as torch AdamW state, so the first optimizer step raised KeyError 'exp_avg' on every rank.
Now each rank decodes its own rows with the saved epsilon: the restored moments equal AdamW4bit's own
decode of the saved state bit for bit, step and lr follow the checkpoint, and training continues. An
AdamW4bit -> AdamW4bit resume keeps reading the packed state as before."""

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

out, root = Path(sys.argv[1]), sys.argv[2]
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
from unsloth.optimizers import adamw_4bit as aw

warnings.simplefilter("ignore")
dist.init_process_group("gloo")
rank = dist.get_rank()
fixture = out / "fixture"
if rank == 0:
    torch.manual_seed(190)
    transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size = 512, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 2, head_dim = 32,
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


def local(x):
    x = x.to_local() if isinstance(x, DTensor) else x
    return x.detach().clone() if torch.is_tensor(x) else x


def decoded(st, p, eps):
    # AdamW4bit's own float32 moments of one parameter's live state, shaped like this rank's shard.
    shape = local(p).shape
    if "m_codes" in st:
        m, v = aw._dequantize_4bit({k: local(t) for k, t in st.items()}, shape.numel(), aw._table(), eps)
    elif "state1" in st:
        m, v = (aw._dequantize_8bit(local(st["state" + k]), local(st["absmax" + k]), local(st["qmap" + k]).float())
                for k in "12")
    else:
        m, v = local(st["exp_avg"]).float(), local(st["exp_avg_sq"]).float()
    return m.reshape(shape), v.reshape(shape)


def trial(tag, optim, source = None):
    torch.manual_seed(601)
    model, tok = FastLanguageModel.from_pretrained(
        str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
        full_finetuning = True, use_gradient_checkpointing = False, local_files_only = True,
    )
    rows = [dict(input_ids = [3, i + 8, 321, 33, i + 321, 44, 407, 2]) for i in range(20)]
    args = trl.SFTConfig(
        output_dir = str(out / tag), use_cpu = True, bf16 = False, fp16 = False,
        optim = optim, optim_args = "embedding_bits=4" if optim == "adamw_4bit_unsloth" else None,
        max_steps = 4, per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_length = 64,
        dataset_num_proc = 1, lr_scheduler_type = "linear", warmup_steps = 0, learning_rate = 2e-4,
        weight_decay = 0.01, adam_epsilon = 1e-5 if source is None else 1e-8, max_grad_norm = 1.0,
        report_to = "none", logging_steps = 1, save_strategy = "steps" if source is None else "no",
        save_steps = 2, disable_tqdm = True, gradient_checkpointing = False, seed = 425,
    )
    res = {"steps": [], "bad": [], "codes": 0, "n": 0}

    def trained():
        return [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    class Check(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer = None, lr_scheduler = None, **kw):
            if source is None:
                return
            inner = getattr(optimizer, "optimizer", optimizer)
            res["optimizer"] = type(inner).__name__
            want_lr = 2e-4 * (4 - state.global_step) / 4
            for g in inner.param_groups:
                if abs(float(g["lr"]) - want_lr) > 1e-12 or float(g["eps"]) != 1e-5:
                    res["bad"].append(["group", float(g["lr"]), float(g["eps"])])
            saved = torch.load(out / f"{source}_state{rank}.pt", weights_only = True)
            for n, p in trained():
                st = inner.state[p]
                res["n"] += 1
                if int(st["step"]) != 2:
                    res["bad"].append(["step", n, int(st["step"])])
                if "m_codes" in st:
                    res["codes"] += 1
                m, v = saved[n]
                if isinstance(inner, torch.optim.AdamW):
                    got = (local(st.get("exp_avg")), local(st.get("exp_avg_sq")))
                    if any(g is None or g.dtype != torch.float32 or not torch.equal(g, w) for g, w in zip(got, (m, v))):
                        res["bad"].append(["moment", n])
                else:  # AdamW4bit resuming its own packed state: same decode as before the save
                    got = decoded(st, p, 1e-5)
                    if not all(torch.equal(g, w) for g, w in zip(got, (m, v))):
                        res["bad"].append(["moment", n])

        def on_step_end(self, args, state, control, optimizer = None, **kw):
            res["steps"].append(state.global_step)
            if source is None and state.global_step == 2:
                inner = getattr(optimizer, "optimizer", optimizer)
                torch.save(
                    {n: decoded(inner.state[p], p, 1e-5) for n, p in trained()},
                    out / f"{tag}_state{rank}.pt",
                )

    trainer = trl.SFTTrainer(
        model = model, processing_class = tok, args = args,
        train_dataset = Dataset.from_list(rows), callbacks = [Check()],
    )
    assert fsdp2_native.is_native_fsdp2(model)
    ckpt = out / source / "checkpoint-2" if source is not None else None
    if ckpt is not None:
        assert (ckpt / "optimizer_dcp").is_dir() and not (ckpt / "optimizer.pt").exists(), sorted(os.listdir(ckpt))
    try:
        trainer.train(resume_from_checkpoint = str(ckpt) if ckpt else None)
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    dist.barrier()
    return tag, res


results = dict([trial("q4", "adamw_4bit_unsloth")])
for tag, optim in (("to_torch", "adamw_torch"), ("to_q4", "adamw_4bit_unsloth")):
    results[tag] = trial(tag, optim, "q4")[1]
(out / f"result{rank}.json").write_text(json.dumps(results))
dist.destroy_process_group()
"""


@pytest.mark.skipif(
    tuple(int(x) for x in __import__("torch").__version__.split("+")[0].split(".")[:2]) < (2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails ('Stream' object has no attribute 'record_event')",
)
def test_native_fsdp2_dcp_adamw4bit_resumes_into_torch_adamw(tmp_path):
    pytest.importorskip("trl")
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    env = dict(os.environ)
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
        UNSLOTH_FSDP2_DCP_OPTIM = "1",
    )
    env.pop("UNSLOTH_ADAMW_4BIT_DCP_PACKED", None)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(probe), str(tmp_path), str(_ROOT)]
    proc = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 1500, cwd = tmp_path)
    files = [tmp_path / f"result{rank}.json" for rank in (0, 1)]
    assert proc.returncode == 0 and all(f.is_file() for f in files), (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    for rank, f in enumerate(files):
        res = json.loads(f.read_text())
        print(rank, json.dumps(res))
        for tag, r in res.items():
            assert "error" not in r and not r["bad"], (rank, tag, r)
            assert r["steps"] == ([3, 4] if "to" in tag else [1, 2, 3, 4]), (rank, tag, r)
        assert res["to_torch"]["optimizer"] == "AdamW" and res["to_torch"]["codes"] == 0, res
        assert res["to_torch"]["n"] == res["to_q4"]["n"] > 0, res
        # The packed export was exercised: AdamW4bit restored 4-bit codes for some parameters.
        assert res["to_q4"]["codes"] > 0, res
