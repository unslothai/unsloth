# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Native FSDP2 (gloo, 2 CPU ranks, bf16 weights) Trainer resume_from_checkpoint into and out of Unsloth's
AdamWBF16 (float32 moments plus a per-weight stochastic rounding sr_seed), passed as optimizer_cls_and_kwargs:

* torch AdamW / bitsandbytes AdamW8bit / AdamW4bit -> AdamWBF16 raised KeyError 'sr_seed' / 'exp_avg' or
  refused the group keys ('param_groups.0.amsgrad'): AdamWBF16 needed its own sr_seed and torch's moment names.
* AdamWBF16 -> torch AdamW / bitsandbytes / torchao / AdamW4bit refused the full optimizer.pt
  ('state.<name>.sr_seed') or carried sr_seed into the other optimizer's state from optimizer_dcp/.

Every resumed run must restore the saved weights and float32 moments (within the receiver's own precision),
steps, eps, weight decay and the schedule, keep no foreign keys, then train to step 4."""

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
from unsloth.models import portable_resume as pr
from unsloth.optimizers import adamw_4bit as aw

warnings.simplefilter("ignore")
dist.init_process_group("gloo")
rank = dist.get_rank()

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
dist.barrier()
TABLES = ("model.embed_tokens.weight", "lm_head.weight")
# optimizer kind -> (Trainer optim, optim_args)
OPTIM = {
    "t": ("adamw_torch", None),
    "u32": ("adamw_4bit_unsloth", "embedding_bits=32"),
    "bnb": ("adamw_bnb_8bit", None),
    "ao4": ("adamw_torch_4bit", None),
    "ao8": ("adamw_torch", None),  # torchao AdamW8bit / AdamWFp8 through optimizer_cls_and_kwargs
    "aof8": ("adamw_torch", None),
    "u": ("adamw_4bit_unsloth", None),
    "bf16w": ("adamw_torch", None),  # Unsloth AdamWBF16 through optimizer_cls_and_kwargs
}
DTYPE = getattr(torch, os.environ.get("RESUME_TEST_DTYPE", "float32"))


def local(x):
    x = x.to_local() if isinstance(x, DTensor) else x
    return x.detach().clone() if torch.is_tensor(x) else x


def dense(x):
    # torchao's packed subclasses implement no clone: decode first
    x = x.to_local() if isinstance(x, DTensor) else x
    x = x.dequantize() if type(x).__module__.startswith("torchao") else x
    return x.detach().clone()


def moments(model, inner):
    # float32 moments of every trainable weight, decoded from whatever this optimizer stores
    eps = {id(p): g["eps"] for g in inner.param_groups for p in g["params"]}
    result = {}
    for n, p in model.named_parameters():
        st, shape = inner.state[p], local(p).shape
        if pr._torchao_low_bit(inner):
            a, b = dense(st["exp_avg"]), dense(st["exp_avg_sq"])
        elif "m_codes" in st:
            a, b = aw._dequantize_4bit(st, local(p).numel(), inner._table, eps[id(p)])
        elif "state1" in st and local(st["state1"]).dtype == torch.uint8:
            a, b = [aw._dequantize_8bit(local(st["state" + k]), st["absmax" + k], st["qmap" + k].float()) for k in "12"]
        elif "state1" in st:
            a, b = st["state1"], st["state2"]
        else:
            a, b = st["exp_avg"], st["exp_avg_sq"]
        result[n] = (local(a).reshape(shape).float(), local(b).reshape(shape).float())
    return result


def reference(src_layout, ckpt, model):
    ref = torch.load(ckpt.parent / f"rank{rank}.pt", weights_only = True)
    w, m = ref["weights"], ref["moments"]
    if src_layout != layout:
        # a DDP file read under FSDP2: compare this rank's slice
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        params = dict(model.named_parameters())

        def shard(v, p):
            if not isinstance(p, DTensor):
                return v
            size, offset = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)
            return v[tuple(slice(a, a + b) for a, b in zip(offset, size))]

        w = {k: shard(v, params[k]) for k, v in w.items()}
        m = {k: tuple(shard(x, params[k]) for x in v) for k, v in m.items()}
    return w, m


def is_kind(inner, kind):
    if kind == "t":
        return type(inner) is torch.optim.AdamW
    if kind in ("u32", "u"):
        return isinstance(inner, aw.AdamW4bitFromTrainer)
    if kind == "bf16w":
        return type(inner).__name__ == "AdamWBF16"
    if kind == "bnb":
        return pr._is_bnb_adam(inner)
    name = {"ao4": "AdamW4bit", "ao8": "AdamW8bit", "aof8": "AdamWFp8"}[kind]
    return type(inner).__name__ == name and pr._torchao_low_bit(inner)


def trial(kind, src = None):
    # src = (directory, layout, kind) of a checkpoint-2 written by another trial
    tag = f"{layout}_{kind}" if src is None else f"{layout}_{src[1]}{src[2]}to{kind}"
    torch.manual_seed(601)
    model, tok = FastLanguageModel.from_pretrained(
        str(fixture), max_seq_length = 64, dtype = DTYPE, load_in_4bit = False,
        full_finetuning = True, use_gradient_checkpointing = False, local_files_only = True,
    )
    rows = [dict(input_ids = [3, i + 8, 321, 33, i + 321, 44, 407, 2]) for i in range(20)]
    optim, optim_args = OPTIM[kind]
    args = trl.SFTConfig(
        output_dir = str(out / tag), use_cpu = True, bf16 = False, fp16 = False,
        optim = optim, optim_args = optim_args,
        adam_epsilon = 1e-5 if src is None else 1e-8, max_steps = 4,
        per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_length = 64,
        dataset_num_proc = 1, lr_scheduler_type = "linear", warmup_steps = 0, learning_rate = 1e-3,
        weight_decay = 0.01, max_grad_norm = 1.0, report_to = "none", logging_steps = 1,
        save_strategy = "steps" if src is None else "no", save_steps = 2, disable_tqdm = True,
        gradient_checkpointing = False, seed = 425,
    )
    extra = {}
    if kind in ("ao8", "aof8"):
        import torchao.optim

        cls = torchao.optim.AdamW8bit if kind == "ao8" else torchao.optim.AdamWFp8
        extra["optimizer_cls_and_kwargs"] = (cls, dict(lr = 1e-3, eps = args.adam_epsilon))
    elif kind == "bf16w":
        from unsloth.optimizers import AdamWBF16

        extra["optimizer_cls_and_kwargs"] = (AdamWBF16, dict(lr = 1e-3, eps = args.adam_epsilon))
    res = {"steps": [], "bad": []}
    trainer = None

    def check(state, optimizer, lr_scheduler):
        inner = fsdp2_native._inner_optimizer(optimizer)
        if not is_kind(inner, kind):
            res["bad"].append(["class", type(inner).__name__])
        groups = inner.param_groups
        want = 1e-3 * (4 - state.global_step) / 4
        lrs = [float(g["lr"]) for g in groups]
        if len(groups) != len(lr_scheduler.base_lrs):
            res["bad"].append(["scheduler", state.global_step, len(groups), len(lr_scheduler.base_lrs)])
        if any(abs(x - want) > 1e-9 for x in lrs + [float(x) for x in lr_scheduler.get_last_lr()]):
            res["bad"].append(["lr", state.global_step, lrs])
        if any(float(g["eps"]) != 1e-5 for g in groups):  # the saved eps, not this run's 1e-8
            res["bad"].append(["eps", [float(g["eps"]) for g in groups]])
        if (kind == "u32") != any(g.get("optim_bits") == 32 for g in groups):
            res["bad"].append(["split", [g.get("optim_bits") for g in groups]])
        decay = set(trainer.get_decay_parameter_names(model))
        wd = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
        for n, p in model.named_parameters():
            st = inner.state[p]
            if wd[id(p)] != (0.01 if n in decay else 0.0):
                res["bad"].append(["weight_decay", n, wd[id(p)]])
            if int(st["step"]) != state.global_step:
                res["bad"].append(["step", n, st.get("step")])
            if pr._torchao_low_bit(inner) and ("state1" in st or "state2" in st):
                res["bad"].append(["foreign keys", n, sorted(st)])
            if kind == "bf16w":
                if sorted(st) != ["exp_avg", "exp_avg_sq", "sr_seed", "step"] or any(
                    local(st[k]).dtype != torch.float32 for k in ("exp_avg", "exp_avg_sq")
                ) or local(st["sr_seed"]).dtype != torch.int64:
                    res["bad"].append(["bf16 state", n, {k: str(getattr(v, "dtype", v)) for k, v in st.items()}])
            elif "sr_seed" in st:
                res["bad"].append(["foreign keys", n, sorted(st)])
        if kind != "bf16w" and any("seed" in g for g in groups):
            res["bad"].append(["foreign group key", sorted(groups[0])])
            if not torch.isfinite(local(p)).all():
                res["bad"].append(["finite", n])
        res["steps"].append(state.global_step)
        res["groups"] = len(groups)
        return inner

    class Check(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer = None, lr_scheduler = None, **kw):
            if src is None:
                return
            inner = fsdp2_native._inner_optimizer(optimizer)
            missing = [n for n, p in model.named_parameters() if not inner.state.get(p)]
            if missing:
                res["bad"].append(["no state", missing[:3]])
                return
            if pr._torchao_low_bit(inner) and any(
                "exp_avg" not in inner.state[p] for p in model.parameters()
            ):
                res["bad"].append(["no exp_avg", sorted(inner.state[next(model.parameters())])])
                return
            check(state, optimizer, lr_scheduler)
            self.before = {n: local(p) for n, p in model.named_parameters()}
            w, m = reference(src[1], out / src[0] / "checkpoint-2", model)
            if any(not torch.equal(v, w[n]) for n, v in self.before.items()):
                res["bad"].append(["weights"])
            res["dtype"] = str(next(model.parameters()).dtype)
            now = moments(model, inner)
            err = {}
            for n, p in model.named_parameters():
                for i, (x, y) in enumerate(zip(now[n], m[n])):
                    y = y.float()
                    err[f"{n}.{i}"] = float((x - y).norm() / y.norm().clamp_min(1e-30))
            res["rel_l2"] = max(err.values())
            res["worst"] = max(err, key = err.get)
            if pr._torchao_low_bit(inner):
                # torchao packing the saved float32 moments itself: the resumed state must be exactly that
                # (not a bf16 copy of them, not a stale or zero moment).
                off = []
                for n, p in model.named_parameters():
                    for i, y in enumerate(m[n]):
                        buffer = inner._new_buffer(p, i == 0)
                        buffer = buffer.to_local() if isinstance(buffer, DTensor) else buffer
                        buffer.copy_(y.float().reshape(buffer.shape))
                        if not torch.equal(dense(buffer).float().reshape(now[n][i].shape), now[n][i]):
                            off.append(f"{n}.{i}")
                res["requant_off"] = off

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
        train_dataset = Dataset.from_list(rows), callbacks = [cb], **extra,
    )
    if layout == "fsdp2":
        assert fsdp2_native.is_native_fsdp2(model)
    try:
        trainer.train(resume_from_checkpoint = str(out / src[0] / "checkpoint-2") if src else None)
        if src is not None and hasattr(cb, "before"):
            moved = [n for n, p in model.named_parameters() if not torch.equal(cb.before[n], local(p))]
            if not set(TABLES) <= set(moved):
                res["bad"].append(["not trained", moved])
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    dist.barrier()
    return tag, res


results = {}
for item in plan:
    tag, r = trial(item[0], tuple(item[1]) if len(item) > 1 else None)
    results[tag] = r
    if rank == 0:
        print("TRIAL", tag, json.dumps(r), flush = True)
(out / f"result_{layout}{rank}.json").write_text(json.dumps(results))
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
        # adamw_bnb_8bit runs bitsandbytes' CPU 8-bit AdamW instead of falling back to torch AdamW
        UNSLOTH_CPU_8BIT_OPTIMIZER = "1",
        OMP_NUM_THREADS = "1",
        MKL_NUM_THREADS = "1",
        WANDB_DISABLED = "true",
        HF_HUB_OFFLINE = "1",
        ACCELERATE_USE_CPU = "true",
        GLOO_SOCKET_IFNAME = "lo",
        # torchao's 4-bit and 8-bit steps compile one function: keep this run's inductor cache private
        TORCHINDUCTOR_CACHE_DIR = str(tmp_path / "inductor"),
        TORCHINDUCTOR_FX_GRAPH_CACHE = "0",
        TORCHINDUCTOR_AUTOGRAD_CACHE = "0",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
        **extra_env,
    )
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(probe), str(tmp_path), str(_ROOT), layout, json.dumps(plan)]
    proc = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 1800, cwd = tmp_path)
    files = [tmp_path / f"result_{layout}{rank}.json" for rank in (0, 1)]
    (tmp_path / "stdout.txt").write_text(proc.stdout)
    (tmp_path / "stderr.txt").write_text(proc.stderr)
    errors = [line for line in proc.stderr.splitlines() if "rank0]" in line or "Error" in line]
    assert proc.returncode == 0 and all(f.is_file() for f in files), (
        proc.stdout[-3000:] + "\n".join(errors)[-8000:] + proc.stderr[-3000:]
    )
    return [json.loads(f.read_text()) for f in files]


# Requantized into the receiver: 8-bit blockwise stays within a few percent, 4-bit within its own resolution.
# bf16 weights: torch AdamW keeps bf16 moments (its own rounding of the saved float32 values); AdamWBF16 keeps
# float32 ones (exact, a bf16 copy would be ~4e-3 off); 8-bit / 4-bit within their codec's error.
_BOUND = {"t": 8e-3, "bnb": 0.05, "ao8": 0.05, "u": 0.3, "bf16w": 1e-6}


def _check(results, expect):
    for rank, res in enumerate(results):
        print(rank, json.dumps(res))
        assert set(expect) <= set(res), (rank, sorted(res))
        for tag, r in res.items():
            assert "error" not in r and not r["bad"], (rank, tag, r)
            resumed = "to" in tag
            assert r["steps"] == ([2, 3, 4] if resumed else [1, 2, 3, 4]), (rank, tag, r)
            if resumed:
                source, kind = tag.rsplit("to", 1)
                bound = _BOUND[kind]
                if kind.startswith("ao") and source.endswith(kind):
                    # Same torchao class: the saved codes come back as they were, also on bf16 weights
                    # (packing a bf16 copy of the float32 moments moves the codes).
                    bound = 1e-6
                assert r["rel_l2"] <= bound, (rank, tag, r)
                if kind.startswith("ao"):
                    assert r["requant_off"] == [], (rank, tag, r)
                assert r["groups"] == expect[tag], (rank, tag, r)


def _version(name):
    try:
        module = __import__(name)
    except Exception:
        return None
    return tuple(int(x) for x in module.__version__.split("+")[0].split(".")[:2])


def _bnb_cpu_8bit():
    try:
        from unsloth_zoo.cpu.trainer import _cpu_8bit_adamw_works
    except Exception:
        return False
    try:
        return bool(_cpu_8bit_adamw_works())
    except Exception:
        return False


_SKIPS = (
    pytest.mark.skipif(
        tuple(int(x) for x in __import__("torch").__version__.split("+")[0].split(".")[:2])
        < (2, 7),
        reason = "torch < 2.7: CPU FSDP2 all-gather fails",
    ),
    pytest.mark.skipif(_version("torchao") is None, reason = "needs torchao"),
    pytest.mark.skipif(_version("bitsandbytes") is None, reason = "needs bitsandbytes"),
    pytest.mark.skipif(_version("trl") is None, reason = "needs trl"),
)


def _skips(fn):
    for mark in _SKIPS:
        fn = mark(fn)
    return fn


_FSDP2 = {"UNSLOTH_FSDP2": "1"}


_BF16 = {"UNSLOTH_FSDP2": "1", "RESUME_TEST_DTYPE": "bfloat16"}


@_skips
@pytest.mark.parametrize("dcp", ["0", "1"])
def test_fsdp2_resume_into_adamw_bf16(tmp_path, dcp):
    if not _bnb_cpu_8bit():
        pytest.skip("bitsandbytes CPU 8-bit AdamW unavailable")
    src = {k: [f"fsdp2_{k}", "fsdp2", k] for k in ("t", "bnb", "u", "bf16w")}
    plan = [[k] for k in src] + [["bf16w", v] for v in src.values()]
    _check(
        _run(tmp_path, "fsdp2", plan, {**_BF16, "UNSLOTH_FSDP2_DCP_OPTIM": dcp}),
        {f"fsdp2_fsdp2{k}tobf16w": 2 for k in src},
    )


@_skips
@pytest.mark.parametrize("dcp", ["0", "1"])
def test_fsdp2_resume_out_of_adamw_bf16(tmp_path, dcp):
    if not _bnb_cpu_8bit():
        pytest.skip("bitsandbytes CPU 8-bit AdamW unavailable")
    src = ["fsdp2_bf16w", "fsdp2", "bf16w"]
    kinds = ("t", "bnb", "ao8", "u")
    plan = [["bf16w"]] + [[k, src] for k in kinds]
    _check(
        _run(tmp_path, "fsdp2", plan, {**_BF16, "UNSLOTH_FSDP2_DCP_OPTIM": dcp}),
        {f"fsdp2_fsdp2bf16wto{k}": 2 for k in kinds},
    )


@_skips
def test_ddp_optimizer_pt_resumes_on_fsdp2_across_adamw_bf16(tmp_path):
    _run(tmp_path, "ddp", [["t"], ["bf16w"]], {"RESUME_TEST_DTYPE": "bfloat16"})
    plan = [["bf16w", ["ddp_t", "ddp", "t"]], ["t", ["ddp_bf16w", "ddp", "bf16w"]]]
    _check(
        _run(tmp_path, "fsdp2", plan, {**_BF16, "UNSLOTH_FSDP2_DCP_OPTIM": "0"}),
        {"fsdp2_ddpttobf16w": 2, "fsdp2_ddpbf16wtot": 2},
    )
