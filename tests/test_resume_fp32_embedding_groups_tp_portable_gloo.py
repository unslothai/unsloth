# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Resume torch AdamW / AdamW4bit from a checkpoint whose AdamW4bit (embedding_bits = 32) moved the embedding
and lm_head into their own trailing group:

* tensor parallel (gloo, 2 CPU ranks) AdamW4bit 32 -> torch AdamW matched the saved ids to the wrong
  parameters (AttributeError '_local_tensor' on a replicated weight)
* the name-keyed optimizer.pt a TP run writes, read on one CPU by torch AdamW or AdamW4bit 8 / 4, was refused
  ("groups with different hyperparameters (optim_bits = 32 ... vs '<unset>' ...)")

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


def trainable(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def moments(model, inner):
    # float32 moments of every trainable weight, decoded with each group's eps
    eps = {id(p): g["eps"] for g in inner.param_groups for p in g["params"]}
    result = {}
    for n, p in trainable(model):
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
            size, offset = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)
            return v[tuple(slice(a, a + b) for a, b in zip(offset, size))]

        w = {k: shard(v, params[k]) for k, v in w.items()}
        m = {k: tuple(shard(x, params[k]) for x in v) for k, v in m.items()}
    return w, m


def trial(bits, src = None, opts = None):
    # src = (directory, layout, bits) of a checkpoint-2 written by another trial; opts: lora, amsgrad
    opts = opts or {}
    suffix = "".join(f"_{k}" for k in sorted(opts) if opts[k])
    tag = (f"{layout}_bits{bits}" if src is None else f"{layout}_{src[1]}{src[2]}to{bits}") + suffix
    torch.manual_seed(601)
    lora = bool(opts.get("lora"))
    model, tok = FastLanguageModel.from_pretrained(
        str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
        full_finetuning = not lora, use_gradient_checkpointing = False, local_files_only = True,
    )
    if lora:
        model = FastLanguageModel.get_peft_model(
            model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout = 0, bias = "none", use_gradient_checkpointing = False, random_state = 3,
        )
    rows = [dict(input_ids = [3, i + 8, 321, 33, i + 321, 44, 407, 2]) for i in range(20)]
    args = trl.SFTConfig(
        output_dir = str(out / tag), use_cpu = True, bf16 = False, fp16 = False,
        optim = "adamw_4bit_unsloth" if bits else "adamw_torch",
        optim_args = f"embedding_bits={bits}" if bits else None,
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
        if not bits:
            # torch AdamW keeps this run's own options (fused, amsgrad, ...), not the writer's
            for g in groups:
                for k in ("amsgrad", "foreach", "fused", "capturable", "maximize", "differentiable"):
                    if g.get(k) != inner.defaults.get(k):
                        res["bad"].append(["option", k, g.get(k), inner.defaults.get(k)])
            if bool(opts.get("amsgrad")) != bool(inner.defaults.get("amsgrad")):
                res["bad"].append(["amsgrad requested", inner.defaults.get("amsgrad")])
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
        for n, p in trainable(model):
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
            for n, p in trainable(model):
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
                        ratio = float((x - y).norm() / y.norm().clamp_min(1e-30))
                        if not (torch.isfinite(x).all() and torch.isfinite(y).all() and ratio == ratio):
                            res["bad"].append(["finite moment", n])
                        err[key] = max(err.get(key, 0.0), ratio)
            dense = 2 * sum(aw._saved_bits(inner.state[p]) is None for _, p in trainable(model))
            res.update(exact = exact, dense = dense, rel_l2 = err)

        def on_step_end(self, args, state, control, optimizer = None, lr_scheduler = None, **kw):
            inner = check(state, optimizer, lr_scheduler)
            if src is None and state.global_step == 2:
                torch.save(
                    {"weights": {n: local(p) for n, p in model.named_parameters()}, "moments": moments(model, inner)},
                    Path(args.output_dir) / f"rank{rank}.pt",
                )

    cb = Check()
    extra = {}
    if opts.get("amsgrad"):
        extra["optimizer_cls_and_kwargs"] = (
            torch.optim.AdamW, dict(lr = 1e-3, eps = 1e-8, weight_decay = 0.01, amsgrad = True),
        )
    trainer = trl.SFTTrainer(
        model = model, processing_class = tok, args = args,
        train_dataset = Dataset.from_list(rows), callbacks = [cb], **extra,
    )
    if layout == "fsdp2":
        assert fsdp2_native.is_native_fsdp2(model)
    try:
        trainer.train(resume_from_checkpoint = str(out / src[0] / "checkpoint-2") if src else None)
        if src is not None:
            moved = [n for n, p in trainable(model) if not torch.equal(cb.before[n], local(p))]
            if not moved or not set(TABLES) & {n for n, _ in trainable(model)} <= set(moved):
                res["bad"].append(["not trained", moved])
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    barrier()
    return tag, res


results = {}
for item in plan:
    src = tuple(item[1]) if len(item) > 1 and item[1] else None
    tag, r = trial(item[0], src, item[2] if len(item) > 2 else None)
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
                if tag.split("_")[1].endswith("to0"):
                    assert not r["rel_l2"], (rank, tag, r)  # torch AdamW: every moment exact
                assert r["groups"] == expect[tag][0], (rank, tag, r)
                assert set(r["rel_l2"]) == set(expect[tag][1]), (
                    rank,
                    tag,
                    r,
                )  # the codecs that engaged


def test_tp_and_portable_resume_across_fp32_embedding_groups(tmp_path):
    pytest.importorskip("trl")
    tp32, tp0 = ["tp_bits32", "tp", 32], ["tp_bits0", "tp", 0]
    lora32 = ["tp_bits32_lora", "tp", 32]
    amsgrad, lora = {"amsgrad": True}, {"lora": True}
    plan = [
        [32],
        [0],
        [0, tp32],
        [32, tp32],
        [8, tp32],
        [0, tp0],
        [0, tp32, amsgrad],
        [32, None, lora],
        [0, lora32, lora],
    ]
    tp = _run(tmp_path, "tp", plan, {"UNSLOTH_TP_SIZE": "2"})
    fsdp2 = _run(tmp_path, "fsdp2", [[32]], {"UNSLOTH_FSDP2": "1"})
    # one process reading the name-keyed optimizer.pt of the same TP / FSDP2 checkpoints
    fs32 = ["fsdp2_bits32", "fsdp2", 32]
    plan = [
        [0, tp32],
        [8, tp32],
        [4, tp32],
        [32, tp32],
        [0, tp0],
        [0, tp32, amsgrad],
        [0, fs32],
        [8, fs32],
        [4, fs32],
    ]
    one = _run(tmp_path, "one", plan, {})
    _check(fsdp2, {"fsdp2_bits32": None})
    _check(
        tp,
        {
            "tp_tp32to0": (4, ()),
            "tp_tp32to32": (4, ("other4",)),
            "tp_tp32to8": (4, ("table8", "other4")),
            "tp_tp0to0": (4, ()),
            "tp_tp32to0_amsgrad": (4, ()),
            "tp_tp32to0_lora": (2, ()),
        },
    )
    _check(
        one,
        {
            "one_tp32to0": (2, ()),
            "one_tp32to8": (2, ("table8", "other4")),
            "one_tp32to4": (2, ("table4", "other4")),
            "one_tp32to32": (3, ("other4",)),
            "one_tp0to0": (2, ()),
            "one_tp32to0_amsgrad": (2, ()),
            "one_fsdp232to0": (2, ()),
            "one_fsdp232to8": (2, ("table8", "other4")),
            "one_fsdp232to4": (2, ("table4", "other4")),
        },
    )


def test_merged_fp32_embedding_group_keeps_other_checks():
    from unsloth.models.portable_resume import _check_merged_groups

    a = dict(params = ["proj"], initial_lr = 1e-3, lr = 5e-4, eps = 1e-5, weight_decay = 0.01)
    b = dict(a, params = ["table"], optim_bits = 32)
    _check_merged_groups(["proj", "table"], {"proj": a, "table": b}, a, merge_fp32_embeddings = True)
    refused = [
        dict(b, **change)
        for change in (
            dict(initial_lr = 2e-3),
            dict(lr = 1e-4),
            dict(eps = 1e-8),
            dict(weight_decay = 0.0),
            dict(optim_bits = 8),
        )
    ]
    # a third saved group with equal decayed lr but another base lr is not mergeable either
    c = dict(a, params = ["proj2"], initial_lr = 2e-3)
    with pytest.raises(RuntimeError, match = "different hyperparameters"):
        _check_merged_groups(
            ["proj", "proj2", "table"],
            {"proj": a, "proj2": c, "table": b},
            a,
            merge_fp32_embeddings = True,
        )
    for other, allow in [(b, False)] + [(o, True) for o in refused]:
        with pytest.raises(RuntimeError, match = "different hyperparameters"):
            _check_merged_groups(
                ["proj", "table"], {"proj": a, "table": other}, a, merge_fp32_embeddings = allow
            )
