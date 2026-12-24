# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Native FSDP2 (gloo, 2 CPU ranks, full optimizer.pt or sharded optimizer_dcp/) resume of an AdamW4bit
run after changing embedding_bits between 32 and 8 / 4. The 32-bit choice puts the embedding and lm_head in their own group, so
the saved groups no longer line up with the live ones: 32 -> 8 raised KeyError 'param_groups.0.optim_bits'
and 8 -> 32 silently left a group on the initial learning rate. Now every group follows the saved
schedule, moments in an unchanged format are restored bit for bit, and the embedding / lm_head moments
equal the receiver's own conversion of the saved ones."""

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

out, root, mode, fmt = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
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
from torch.distributed.checkpoint import CheckpointException
from transformers import PreTrainedTokenizerFast, TrainerCallback

assert not torch.cuda.is_available()
from unsloth.models import fsdp2_native, tp_native
from unsloth.optimizers import adamw_4bit as aw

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


def local(x):
    x = x.to_local() if isinstance(x, DTensor) else x
    return x.detach().clone() if torch.is_tensor(x) else x


def dense(st):
    # float32 moments of one parameter state (None for 4-bit: compared as codes)
    bits = aw._saved_bits(st) or 32
    if bits == 32:
        return local(st["exp_avg"]).float(), local(st["exp_avg_sq"]).float()
    if bits == 8:
        return tuple(
            aw._dequantize_8bit(local(st["state" + k]), local(st["absmax" + k]), local(st["qmap" + k]).float())
            for k in "12"
        )
    return None


def q4(st, p):
    from unsloth.optimizers.cpu_offload_step import float_moments

    out = float_moments(raw(st), tuple(local(p).shape))
    return out["exp_avg"].float(), out["exp_avg_sq"].float()


def raw(st):
    return {k: local(v) for k, v in st.items() if torch.is_tensor(v) and k != "step"}


def trial(bits, source = None, only = ""):
    # only = "emb": train just the embedding and lm_head, so the Trainer's no-decay group is empty;
    # only = "q": one frozen-embedding weight, so 32-bit only drops that empty group (no embedding split)
    tag = f"{only}bits{bits}" if source is None else f"{only}{source}to{bits}"
    torch.manual_seed(601)
    model, tok = FastLanguageModel.from_pretrained(
        str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
        full_finetuning = True, use_gradient_checkpointing = False, local_files_only = True,
    )
    if only:
        names = {"emb": ("model.embed_tokens.weight", "lm_head.weight"), "q": ("model.layers.0.self_attn.q_proj.weight",)}
        for n, p in model.named_parameters():
            p.requires_grad_(n in names[only])
    rows = [dict(input_ids = [3, i + 8, 321, 33, i + 321, 44, 407, 2]) for i in range(20)]
    args = trl.SFTConfig(
        output_dir = str(out / tag), use_cpu = True, bf16 = False, fp16 = False,
        optim = "adamw_4bit_unsloth", optim_args = f"embedding_bits={bits}", max_steps = 4,
        per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_length = 64,
        dataset_num_proc = 1, lr_scheduler_type = "linear", warmup_steps = 0, learning_rate = 1e-3,
        weight_decay = 0.01, max_grad_norm = 1.0, report_to = "none", logging_steps = 1,
        save_strategy = "steps" if source is None else "no", save_steps = 2, disable_tqdm = True,
        gradient_checkpointing = False, seed = 425,
    )
    res = {"steps": [], "bad": []}

    def trained():
        return [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    def check(state, optimizer, lr_scheduler):
        inner = getattr(optimizer, "optimizer", optimizer)
        assert isinstance(inner, aw.AdamW4bitFromTrainer), type(inner)
        lrs = [float(g["lr"]) for g in inner.param_groups]
        want = 1e-3 * (4 - state.global_step) / 4
        if lrs != [float(x) for x in lr_scheduler.get_last_lr()] or any(abs(x - want) > 1e-12 for x in lrs):
            res["bad"].append(["lr", state.global_step, lrs])
        for n, p in trained():
            st = inner.state[p]
            if int(st["step"]) != state.global_step:
                res["bad"].append(["step", n, int(st["step"])])
            b = aw._saved_bits(st) or 32
            if n in ("model.embed_tokens.weight", "lm_head.weight") and b != bits:
                res["bad"].append(["bits", n, b])
        res["steps"].append(state.global_step)

    class Check(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer = None, lr_scheduler = None, **kw):
            if source is None:
                return
            check(state, optimizer, lr_scheduler)
            inner = getattr(optimizer, "optimizer", optimizer)
            saved = torch.load(out / f"{only}bits{source}_state{rank}.pt", weights_only = True)
            group_of = {id(p): g for g in inner.param_groups for p in g["params"]}
            exact = converted = 0
            for n, p in trained():
                st, old = inner.state[p], saved[n]
                if (aw._saved_bits(st) or 32) == (aw._saved_bits(old) or 32) == 4:
                    # 4-bit state is requantized on every load (v rounds stochastically), on main too:
                    # the decoded moments of the same parameter stay within the 4-bit error.
                    a, b = q4(st, p), q4(old, p)
                    ok = all(
                        x.shape == y.shape and ((x - y).norm() <= 0.05 * y.norm() + 1e-12)
                        for x, y in zip(a, b)
                    )
                    exact += ok
                elif (aw._saved_bits(st) or 32) == (aw._saved_bits(old) or 32) == 8 and mode == "fsdp2":
                    # Both checkpoint formats decode to float32. Restoring a negative peak
                    # through the signed map must not shrink its block a second time.
                    a, b = dense(st), dense(old)
                    ok = all(torch.equal(x, y) for x, y in zip(a, b))
                    exact += ok
                elif (aw._saved_bits(st) or 32) == (aw._saved_bits(old) or 32):
                    now = raw(st)
                    ok = now.keys() == old.keys() and all(torch.equal(now[k], old[k]) for k in now)
                    exact += ok
                else:
                    m, v = dense(old) if (aw._saved_bits(old) or 32) != 4 else q4(old, p)
                    if (aw._saved_bits(st) or 32) == 32:
                        got = dense(st)
                        ok = torch.equal(got[0], m.view_as(got[0])) and torch.equal(got[1], v.view_as(got[1]))
                    else:  # the receiver's own requantization of the saved moments (4-bit: same rounding seed)
                        slots = inner._slots()
                        count = max(len(inner.__dict__.get("_param_order", {})), len(slots))
                        slot = aw._seed_index([id(q) for q, _ in slots].index(id(p)), count, p)
                        want = inner._load_dense(p, group_of[id(p)], slot, m, v)
                        now = raw(st)
                        ok = all(torch.equal(now[k], local(want[k])) for k in want if torch.is_tensor(want[k]))
                    converted += ok
                if not ok:
                    res["bad"].append(["moment", n])
            res.update(exact = exact, converted = converted, n = len(saved))

        def on_step_end(self, args, state, control, optimizer = None, lr_scheduler = None, **kw):
            check(state, optimizer, lr_scheduler)
            if source is None and state.global_step == 2:
                inner = getattr(optimizer, "optimizer", optimizer)
                torch.save(
                    {n: raw(inner.state[p]) for n, p in trained()},
                    out / f"{only}bits{bits}_state{rank}.pt",
                )

    trainer = trl.SFTTrainer(
        model = model, processing_class = tok, args = args,
        train_dataset = Dataset.from_list(rows), callbacks = [Check()],
    )
    if mode == "fsdp2":
        assert fsdp2_native.is_native_fsdp2(model)
    else:
        assert tp_native.is_tensor_parallel(trainer.model)
    ckpt = out / f"{only}bits{source}" / "checkpoint-2" if source is not None else None
    if ckpt is not None:
        if fmt == "dcp":
            assert (ckpt / "optimizer_dcp" / ".metadata").is_file(), sorted(os.listdir(ckpt))
            assert not (ckpt / "optimizer.pt").exists(), sorted(os.listdir(ckpt))
        else:
            assert (ckpt / "optimizer.pt").is_file(), sorted(os.listdir(ckpt))
    try:
        trainer.train(resume_from_checkpoint = str(ckpt) if ckpt else None)
    except (Exception, CheckpointException) as exc:  # CheckpointException is a BaseException
        res["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    dist.barrier()
    return tag, res


results = dict(trial(b) for b in (32, 8, 4))
for src, dst in ((32, 8), (8, 32), (32, 32), (8, 8), (32, 4), (4, 32)):
    tag, r = trial(dst, src)
    results[tag] = r
results.update(trial(b, only = "emb") for b in (32, 8))
for src, dst in ((32, 8), (8, 32)):
    tag, r = trial(dst, src, only = "emb")
    results[tag] = r
results.update(trial(b, only = "q") for b in (32, 8))
for src, dst in ((32, 8), (8, 32), (32, 32)):
    tag, r = trial(dst, src, only = "q")
    results[tag] = r
(out / f"result{rank}.json").write_text(json.dumps(results))
dist.destroy_process_group()
"""


@pytest.mark.skipif(
    tuple(int(x) for x in __import__("torch").__version__.split("+")[0].split(".")[:2]) < (2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails ('Stream' object has no attribute 'record_event')",
)
@pytest.mark.parametrize("fmt", ["full", "dcp"])
def test_native_fsdp2_adamw4bit_resume_across_embedding_bits(tmp_path, fmt):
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
        # full: one optimizer.pt; dcp: sharded optimizer_dcp/ (each rank reads its own slices)
        UNSLOTH_FSDP2_DCP_OPTIM = "1" if fmt == "dcp" else "0",
    )
    mode = "fsdp2"
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(probe), str(tmp_path), str(_ROOT), mode, fmt]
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
            assert r["steps"] == ([2, 3, 4] if "to" in tag else [1, 2, 3, 4]), (rank, tag, r)
            if "to" in tag:
                src_bits, dst_bits = tag.removeprefix("emb").removeprefix("q").split("to")
                assert r["exact"] + r["converted"] == r["n"], (rank, tag, r)
                # frozen embeddings: no state changes precision
                converted = src_bits != dst_bits and not tag.startswith("q")
                assert (r["converted"] > 0) == converted, (rank, tag, r)
