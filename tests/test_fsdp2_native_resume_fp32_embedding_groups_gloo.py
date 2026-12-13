# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Native FSDP2 (gloo, 2 CPU ranks, full optimizer.pt) resume when the checkpoint and this run disagree on
whether AdamW4bit's embedding_bits = 32 group exists. The 32-bit choice moves the embedding and lm_head
into their own trailing group, so the saved groups no longer line up with the live ones:

* FSDP2 AdamW4bit (embedding_bits = 32) -> torch AdamW raised KeyError 'param_groups.0.optim_bits'
* FSDP2 torch AdamW -> AdamW4bit (32 / 8 / 4) raised KeyError 'param_groups.0.amsgrad'
* one-GPU / DDP AdamW4bit (embedding_bits = 32) -> FSDP2 AdamW4bit 8 / 4 or torch AdamW refused the group
  sizes [7, 6, 2]

Now every group follows the saved schedule and keeps its saved eps / weight decay, float32 moments are
restored bit for bit, and quantized ones stay within the codec's error of the saved float32 moments."""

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

out, root, layout, plan = Path(sys.argv[1]), sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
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
distributed = layout != "one"
MIXED = os.environ.get("RESUME_TEST_MIXED") == "1"
if distributed:
    dist.init_process_group("gloo")
rank = dist.get_rank() if distributed else 0


def barrier():
    if distributed:
        dist.barrier()


fixture = out / "fixture"
if rank == 0 and not fixture.exists():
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
barrier()
TABLES = ("model.embed_tokens.weight", "lm_head.weight")


def local(x):
    x = x.to_local() if isinstance(x, DTensor) else x
    return x.detach().clone() if torch.is_tensor(x) else x


def moments(model, inner):
    # float32 moments of every trainable weight, decoded with each group's eps
    eps = {id(p): g["eps"] for g in inner.param_groups for p in g["params"]}
    result = {}
    for n, p in model.named_parameters():
        st, shape = inner.state[p], local(p).shape
        if "m_codes" in st:
            a, b = aw._dequantize_4bit(st, local(p).numel(), inner._table, eps[id(p)])
        elif "state1" in st:
            a, b = [aw._dequantize_8bit(st["state" + k], st["absmax" + k], st["qmap" + k].float()) for k in "12"]
        else:
            a, b = st["exp_avg"], st["exp_avg_sq"]
        result[n] = (local(a).reshape(shape).float(), local(b).reshape(shape).float())
    return result


def reference(src_layout, ckpt, model):
    if layout == "one":
        # the name-keyed optimizer.pt TP / FSDP2 write beside their own files
        from safetensors.torch import load_file

        saved = torch.load(ckpt / "optimizer.pt", map_location = "cpu", weights_only = True)
        assert all(isinstance(k, str) for k in saved["state"])
        return load_file(str(ckpt / "model.safetensors")), {
            k: (s["exp_avg"], s["exp_avg_sq"]) for k, s in saved["state"].items()
        }
    ref = torch.load(ckpt.parent / f"rank{rank}.pt", weights_only = True)
    w, m = ref["weights"], ref["moments"]
    if src_layout != layout:
        # one GPU (DDP) file read under FSDP2: compare this rank's slice
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        params = dict(model.named_parameters())

        def shard(v, p):
            if not isinstance(p, DTensor):
                return v  # replicated
            size, offset = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)
            return v[tuple(slice(a, a + b) for a, b in zip(offset, size))]

        w = {k: shard(v, params[k]) for k, v in w.items()}
        m = {k: tuple(shard(x, params[k]) for x in v) for k, v in m.items()}
    return w, m


def trial(bits, src = None):
    # src = (directory, layout, bits) of a checkpoint-2 written by another trial
    tag = f"{layout}_bits{bits}" if src is None else f"{layout}_{src[1]}{src[2]}to{bits}"
    torch.manual_seed(601)
    model, tok = FastLanguageModel.from_pretrained(
        str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
        full_finetuning = True, use_gradient_checkpointing = False, local_files_only = True,
    )
    if MIXED:
        # Minority-dtype norms stay replicated (plain tensors) and split each mixed group by kind.
        for n, p in model.named_parameters():
            if "norm" in n:
                p.data = p.data.to(torch.bfloat16)
    rows = [dict(input_ids = [3, i + 8, 321, 33, i + 321, 44, 407, 2]) for i in range(20)]
    args = trl.SFTConfig(
        output_dir = str(out / tag), use_cpu = True, bf16 = False, fp16 = False,
        optim = "adamw_4bit_unsloth" if bits else "adamw_torch",
        optim_args = f"embedding_bits={bits}" + (",min_4bit_numel=128" if MIXED else "") if bits else None,
        adam_epsilon = 1e-5 if src is None else 1e-8, max_steps = 4,
        per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_length = 64,
        dataset_num_proc = 1, lr_scheduler_type = "linear", warmup_steps = 0, learning_rate = 1e-3,
        weight_decay = 0.01, max_grad_norm = 1.0, report_to = "none", logging_steps = 1,
        save_strategy = "steps" if src is None else "no", save_steps = 2, disable_tqdm = True,
        gradient_checkpointing = False, seed = 425,
    )
    res = {"steps": [], "bad": []}
    trainer = None

    def check(state, optimizer, lr_scheduler):
        inner = fsdp2_native._inner_optimizer(optimizer)
        if (type(inner) is torch.optim.AdamW) != (not bits):
            res["bad"].append(["class", type(inner).__name__])
        groups = inner.param_groups
        want = 1e-3 * (4 - state.global_step) / 4
        lrs = [float(g["lr"]) for g in groups]
        if len(groups) != len(lr_scheduler.base_lrs) or lrs != [float(x) for x in lr_scheduler.get_last_lr()]:
            res["bad"].append(["scheduler", state.global_step, lrs, lr_scheduler.get_last_lr()])
        if any(abs(x - want) > 1e-12 for x in lrs) or any(g.get("initial_lr", 1e-3) != 1e-3 for g in groups):
            res["bad"].append(["lr", state.global_step, lrs])
        if any(g["eps"] != 1e-5 for g in groups):  # the saved eps, not this run's 1e-8
            res["bad"].append(["eps", [g["eps"] for g in groups]])
        decay = set(trainer.get_decay_parameter_names(model))
        wd = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
        for n, p in model.named_parameters():
            st = inner.state[p]
            if wd[id(p)] != (0.01 if n in decay else 0.0):
                res["bad"].append(["weight_decay", n, wd[id(p)]])
            if int(st["step"]) != state.global_step:
                res["bad"].append(["step", n, int(st["step"])])
            b = aw._saved_bits(st) or 32
            if n in TABLES and b != (bits or 32):
                res["bad"].append(["bits", n, b])
            if not torch.isfinite(local(p)).all():
                res["bad"].append(["finite", n])
        res["steps"].append(state.global_step)
        res["groups"] = len(groups)
        return inner

    class Check(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer = None, lr_scheduler = None, **kw):
            if src is None:
                return
            inner = check(state, optimizer, lr_scheduler)
            self.before = {n: local(p) for n, p in model.named_parameters()}
            w, m = reference(src[1], out / src[0] / "checkpoint-2", model)
            if any(not torch.equal(v, w[n]) for n, v in self.before.items()):
                res["bad"].append(["weights"])
            now = moments(model, inner)
            exact, err = 0, {}
            for n, p in model.named_parameters():
                bits_now = aw._saved_bits(inner.state[p])
                for x, y in zip(now[n], m[n]):
                    y = y.float()
                    if bits_now is None:
                        # float32 here: the saved moments bit for bit
                        exact += torch.equal(x, y)
                        if not torch.equal(x, y):
                            res["bad"].append(["moment", n])
                    else:
                        key = ("table" if n in TABLES else "other") + str(bits_now)
                        err[key] = max(err.get(key, 0.0), float((x - y).norm() / y.norm().clamp_min(1e-30)))
            res.update(exact = exact, dense = 2 * sum(aw._saved_bits(inner.state[p]) is None for p in model.parameters()), rel_l2 = err)

        def on_step_end(self, args, state, control, optimizer = None, lr_scheduler = None, **kw):
            inner = check(state, optimizer, lr_scheduler)
            if src is None and state.global_step == 2:
                torch.save(
                    {"weights": {n: local(p) for n, p in model.named_parameters()}, "moments": moments(model, inner)},
                    Path(args.output_dir) / f"rank{rank}.pt",
                )

    cb = Check()
    trainer = trl.SFTTrainer(
        model = model, processing_class = tok, args = args,
        train_dataset = Dataset.from_list(rows), callbacks = [cb],
    )
    if layout == "fsdp2":
        assert fsdp2_native.is_native_fsdp2(model)
    try:
        trainer.train(resume_from_checkpoint = str(out / src[0] / "checkpoint-2") if src else None)
        if src is not None:
            moved = [n for n, p in model.named_parameters() if not torch.equal(cb.before[n], local(p))]
            if not set(TABLES) <= set(moved):
                res["bad"].append(["not trained", moved])
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    barrier()
    return tag, res


results = {}
for item in plan:
    tag, r = trial(item[0], tuple(item[1]) if len(item) > 1 else None)
    results[tag] = r
(out / f"result_{layout}{rank}.json").write_text(json.dumps(results))
if distributed:
    dist.destroy_process_group()
"""


def _run(tmp_path, layout, plan, extra_env):
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    env = dict(os.environ)
    for key in ("UNSLOTH_FSDP2", "UNSLOTH_FSDP2_DCP_OPTIM", "UNSLOTH_TP_SIZE"):
        env.pop(key, None)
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
        **extra_env,
    )
    cmd = [sys.executable]
    if layout != "one":
        cmd += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(probe), str(tmp_path), str(_ROOT), layout, json.dumps(plan)]
    proc = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 1500, cwd = tmp_path)
    files = [
        tmp_path / f"result_{layout}{rank}.json" for rank in ((0,) if layout == "one" else (0, 1))
    ]
    assert proc.returncode == 0 and all(f.is_file() for f in files), (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    return [json.loads(f.read_text()) for f in files]


# 8-bit embedding state from float32 moments: blockwise error ~1%; 4-bit tables / weights: the codec's own error
_BOUND = {"table8": 0.03, "table4": 0.25, "other4": 0.25}


def _check(results, expect):
    for rank, res in enumerate(results):
        print(rank, json.dumps(res))
        assert set(expect) <= set(res), (rank, sorted(res))
        for tag, r in res.items():
            assert "error" not in r and not r["bad"], (rank, tag, r)
            resumed = "to" in tag
            assert r["steps"] == ([2, 3, 4] if resumed else [1, 2, 3, 4]), (rank, tag, r)
            if resumed:
                assert r["exact"] == r["dense"] > 0, (rank, tag, r)
                assert all(v <= _BOUND[k] for k, v in r["rel_l2"].items()), (rank, tag, r)
                if tag.endswith("to0"):
                    assert not r["rel_l2"], (rank, tag, r)  # torch AdamW: every moment exact
                assert r["groups"] == expect[tag], (rank, tag, r)


_needs_cpu_fsdp2 = pytest.mark.skipif(
    tuple(int(x) for x in __import__("torch").__version__.split("+")[0].split(".")[:2]) < (2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails ('Stream' object has no attribute 'record_event')",
)


@_needs_cpu_fsdp2
def test_native_fsdp2_resume_across_fp32_embedding_groups(tmp_path):
    pytest.importorskip("trl")
    ddp32 = ["ddp_bits32", "ddp", 32]
    fs32, fs0 = ["fsdp2_bits32", "fsdp2", 32], ["fsdp2_bits0", "fsdp2", 0]
    _run(tmp_path, "ddp", [[32]], {})
    plan = [[32], [0], [0, fs32], [32, fs0], [8, fs0], [4, fs0], [8, ddp32], [4, ddp32], [0, ddp32]]
    plan += [[32, fs32], [8, fs32], [0, fs0], [32, ddp32]]  # worked before: unchanged
    results = _run(tmp_path, "fsdp2", plan, {"UNSLOTH_FSDP2": "1", "UNSLOTH_FSDP2_DCP_OPTIM": "0"})
    _check(
        results,
        {
            "fsdp2_fsdp232to0": 2,
            "fsdp2_fsdp20to32": 3,
            "fsdp2_fsdp20to8": 2,
            "fsdp2_fsdp20to4": 2,
            "fsdp2_ddp32to8": 2,
            "fsdp2_ddp32to4": 2,
            "fsdp2_ddp32to0": 2,
            "fsdp2_fsdp232to32": 3,
            "fsdp2_fsdp232to8": 2,
            "fsdp2_fsdp20to0": 2,
            "fsdp2_ddp32to32": 3,
        },
    )


@_needs_cpu_fsdp2
def test_native_fsdp2_resume_fp32_embedding_groups_with_replicated_params(tmp_path):
    # Replicated bf16 norms split each mixed group by kind; min_4bit_numel = 128 keeps their moments packed.
    pytest.importorskip("trl")
    ddp32, fs32 = ["ddp_bits32", "ddp", 32], ["fsdp2_bits32", "fsdp2", 32]
    mixed = {"RESUME_TEST_MIXED": "1"}
    _run(tmp_path, "ddp", [[32]], mixed)
    plan = [[32], [0, fs32], [8, fs32], [0, ddp32], [8, ddp32], [32, ddp32]]
    env = {"UNSLOTH_FSDP2": "1", "UNSLOTH_FSDP2_DCP_OPTIM": "0", **mixed}
    _check(
        _run(tmp_path, "fsdp2", plan, env),
        {
            "fsdp2_fsdp232to0": 3,
            "fsdp2_fsdp232to8": 3,
            "fsdp2_ddp32to0": 3,
            "fsdp2_ddp32to8": 3,
            "fsdp2_ddp32to32": 4,
        },
    )


@_needs_cpu_fsdp2
def test_native_fsdp2_sharded_dcp_resume_across_fp32_embedding_groups(tmp_path):
    pytest.importorskip("trl")
    fs32, fs0 = ["fsdp2_bits32", "fsdp2", 32], ["fsdp2_bits0", "fsdp2", 0]
    plan = [[32], [0], [0, fs32], [32, fs0], [8, fs32], [32, fs32]]
    _check(
        _run(tmp_path, "fsdp2", plan, {"UNSLOTH_FSDP2": "1", "UNSLOTH_FSDP2_DCP_OPTIM": "1"}),
        {
            "fsdp2_fsdp232to0": 2,
            "fsdp2_fsdp20to32": 3,
            "fsdp2_fsdp232to8": 2,
            "fsdp2_fsdp232to32": 3,
        },
    )
