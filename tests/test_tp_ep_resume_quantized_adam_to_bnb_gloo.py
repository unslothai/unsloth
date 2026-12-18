# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Resume a real SFTTrainer run (save at step 2, resume to step 4) on 2 Gloo CPU ranks (TP / EP)
with another quantized AdamW backend or from a one-process save:

* TP: Unsloth AdamW4bit (embedding_bits 4 / 8) -> bitsandbytes AdamW8bit loaded the replicated
  embedding / lm_head 4-bit or 8-bit codes as if they were moments (max 0 or 255 instead of ~0.01),
  silently
* TP: torchao AdamW4bit / AdamW8bit -> bitsandbytes AdamW8bit: "OptimState4bit only supports
  .view()" / OptimState8bit aten.clamp (the torchao moments reached bitsandbytes undecoded)
* TP: a one-process torchao AdamW4bit / AdamW8bit save resumed with the same optimizer: "Attempted
  to access the data pointer on an invalid python storage" (the mmap span check read the subclass)
* EP: a one-process AdamW4bit save (LoRA with trained embed_tokens / lm_head) resumed on EP2 with
  another embedding_bits: refused (positional groups [4, 2] vs [6, 0]); TP already names them

Each resumed moment must equal the receiving optimizer's own encoding of the writer's decoded
step-2 moment on every rank; a same-optimizer bitsandbytes TP resume must end on the uninterrupted
run's weights."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import hashlib, json, os, sys, warnings
from pathlib import Path

out, root, layout, plan = Path(sys.argv[1]), sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
import unsloth
from unsloth import FastLanguageModel
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import torch
import tokenizers
import transformers
import trl
from datasets import Dataset
from torch.distributed.tensor import DTensor
from transformers import PreTrainedTokenizerFast, TrainerCallback

assert not torch.cuda.is_available()
from unsloth.models import fsdp2_native
from unsloth.models.fsdp2_bnb_optim import _quantize_into
from unsloth.models.portable_resume import _is_bnb_adam
from unsloth.optimizers import adamw_4bit as aw

warnings.simplefilter("ignore")
torch.set_num_threads(1)
moe = layout == "ep" or any(item[-1] == "moe" for item in plan)
plan = [item[:-1] if item[-1] == "moe" else item for item in plan]
rank = int(os.environ.get("RANK", "0"))
fixture = out / ("fixture_moe" if moe else "fixture")
if rank == 0 and not fixture.exists():
    torch.manual_seed(190)
    kw = dict(
        vocab_size = 512, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32, max_position_embeddings = 256,
        tie_word_embeddings = False, bos_token_id = 3, eos_token_id = 2,
    )
    if moe:
        kw.update(moe_intermediate_size = 64, decoder_sparse_step = 1, num_experts = 4, num_experts_per_tok = 2)
        transformers.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(**kw)).save_pretrained(fixture)
    else:
        transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**kw)).save_pretrained(fixture)
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(512)}, unk_token = "t0"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tk, unk_token = "t0", pad_token = "t1", eos_token = "t2",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(fixture)
if layout != "one":
    import torch.distributed as dist
    dist.init_process_group("gloo")
    dist.barrier()


def local(x):
    x = x.to_local() if isinstance(x, DTensor) else x
    return x.detach().clone() if torch.is_tensor(x) else x


def dense(v):
    v = aw._local(v)
    return v.dequantize().float() if type(v).__module__.startswith("torchao.") else v.float()


def decode(inner, p, st):
    n, shape = local(p).numel(), local(p).shape
    if "m_codes" in st:
        g = next(g for g in inner.param_groups if any(q is p for q in g["params"]))
        a, b = aw._dequantize_4bit(st, n, inner._table, g["eps"])
    elif "state1" in st and local(st["state1"]).dtype == torch.uint8:
        if hasattr(inner, "_table"):
            a, b = [aw._dequantize_8bit(st["state" + i], st["absmax" + i], st["qmap" + i].float()) for i in "12"]
        else:  # stock bitsandbytes: its own blockwise decoder
            import bitsandbytes.functional as F
            a, b = [F.dequantize_blockwise(local(st["state" + i]), absmax = local(st["absmax" + i]),
                    code = local(st["qmap" + i]), blocksize = 256).float() for i in "12"]
    elif "state1" in st:
        a, b = local(st["state1"]).float(), local(st["state2"]).float()
    else:
        a, b = dense(st["exp_avg"]), dense(st["exp_avg_sq"])
    return local(a).reshape(shape), local(b).reshape(shape)


def shard_of(full, p):
    if not isinstance(p, DTensor) or full.shape == local(p).shape:
        return full
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    shape, off = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)
    return full[tuple(slice(o, o + s) for o, s in zip(off, shape))]


def optim(code):
    if code == "a4":
        return dict(optim = "adamw_torch_4bit"), {}
    if code == "a8":
        from torchao.optim import AdamW8bit
        return dict(optim = "adamw_torch"), {"optimizer_cls_and_kwargs": (AdamW8bit, dict(lr = 1e-3, weight_decay = 0.01))}
    if code == "b8":
        return dict(optim = "adamw_bnb_8bit"), {}  # kept on CPU by UNSLOTH_CPU_8BIT_OPTIMIZER = 1
    return dict(optim = "adamw_4bit_unsloth", optim_args = f"embedding_bits={code[1:]}"), {}


def trial(dst, src = None, src_layout = None):
    # src: the writer's code; its checkpoint-2 and decoded step-2 moments are under out / <layout>_<src>
    tag = f"{layout}_{dst}" if src is None else f"{layout}_{src_layout}{src}to{dst}"
    wdir = None if src is None else out / f"{src_layout}_{src}"
    torch.manual_seed(601)
    model, tok = FastLanguageModel.from_pretrained(
        str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
        full_finetuning = not moe, use_gradient_checkpointing = False, local_files_only = True,
    )
    if moe:
        model = FastLanguageModel.get_peft_model(
            model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj", "embed_tokens", "lm_head"],
            use_gradient_checkpointing = False,
        )
    okw, extra = optim(dst)
    args = trl.SFTConfig(
        output_dir = str(out / tag), use_cpu = True, bf16 = False, fp16 = False, max_steps = 4,
        per_device_train_batch_size = 2, max_length = 64, dataset_num_proc = 1, lr_scheduler_type = "linear",
        learning_rate = 1e-3, weight_decay = 0.01, report_to = "none", logging_steps = 1,
        save_strategy = "steps" if src is None else "no", save_steps = 2, disable_tqdm = True, seed = 425, **okw,
    )
    res = {}

    class Check(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer = None, **kw):
            if src is None:
                return
            inner = fsdp2_native._inner_optimizer(optimizer)
            res["receiver"] = type(inner).__name__
            ref = torch.load(wdir / f"ref{rank if src_layout == layout else 0}.pt", weights_only = True)
            if hasattr(inner, "_load_dense"):
                # Unsloth AdamW4bit re-encodes with a per-slot rounding seed: same slot, same seed
                shadow = object.__new__(type(inner))
                shadow.__dict__ = vars(inner).copy()
                shadow.state = {p: {"step": 2} for p in model.parameters()}
                slots = inner._slots()
                count = max(len(inner.__dict__.get("_param_order", {})), len(slots))
            exact, total, codes, wrong = 0, 0, 0, []
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                st = inner.state[p]
                saved = [shard_of(x, p) for x in ref[name]]
                if int(st["step"]) != 2:
                    wrong.append([name, "step", int(st["step"])])
                total += 2
                if hasattr(inner, "_load_dense"):
                    j = next(i for i, (q, _) in enumerate(slots) if q is p)
                    want = shadow._load_dense(p, slots[j][1], aw._seed_index(j, count, p), *saved)
                    ok = set(want) <= set(st) and all(
                        torch.equal(local(st[k]).reshape(-1), local(v).reshape(-1)) for k, v in want.items()
                    )
                    ok = ok or all(torch.equal(x, y) for x, y in zip(decode(inner, p, st), saved))
                    exact += 2 * ok
                    if not ok:
                        wrong.append(name)
                    continue
                if _is_bnb_adam(inner):
                    # bitsandbytes' own 8-bit blockwise encoding of the saved moment (float32 state copied)
                    for i, y in zip("12", saved):
                        target = local(st["state" + i])
                        if target.dtype == torch.uint8:
                            want = torch.empty_like(target)
                            scale = torch.empty_like(local(st["absmax" + i]))
                            _quantize_into(y.contiguous(), local(st["qmap" + i]), want, scale)
                            ok = torch.equal(target, want) and torch.equal(local(st["absmax" + i]), scale)
                            codes += 1
                        else:
                            ok = torch.equal(target.reshape(y.shape), y.to(target.dtype))
                        exact += ok
                        if not ok:
                            wrong.append([name, "state" + i, float(target.float().abs().max()), float(y.abs().max())])
                    continue
                now = decode(inner, p, st)
                for x, y, key in zip(now, saved, ("exp_avg", "exp_avg_sq")):
                    if not torch.equal(x, y) and hasattr(inner, "_new_buffer"):
                        buf = inner._new_buffer(local(p), key == "exp_avg")
                        buf.copy_(y.contiguous().float())
                        y = dense(buf)
                    exact += torch.equal(x, y)
                    if not torch.equal(x, y):
                        wrong.append([name, key])
            res.update(exact = exact, moments = total, codes = codes, wrong = wrong[:4])

        def on_step_end(self, args, state, control, optimizer = None, **kw):
            if src is None and state.global_step == 2:
                inner = fsdp2_native._inner_optimizer(optimizer)
                ref = {n: decode(inner, p, inner.state[p]) for n, p in model.named_parameters() if p.requires_grad}
                torch.save(ref, Path(args.output_dir) / f"ref{rank}.pt")

    trainer = trl.SFTTrainer(
        model = model, processing_class = tok, args = args,
        train_dataset = Dataset.from_list([dict(input_ids = [3, i + 8, 321, 33, i + 321, 44, 407, 2]) for i in range(20)]),
        callbacks = [Check()], **extra,
    )
    if layout == "ep":
        from unsloth.models import ep_native
        assert ep_native.is_expert_parallel(model)
    try:
        trainer.train(resume_from_checkpoint = str(wdir / "checkpoint-2") if src else None)
        res["steps"] = trainer.state.global_step
        h = hashlib.sha256()
        for name, p in model.named_parameters():
            if p.requires_grad:
                h.update(name.encode() + local(p).contiguous().view(torch.uint8).numpy().tobytes())
        res["end"] = h.hexdigest()
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return tag, res


results = {}
for item in plan:
    tag, r = trial(*item)
    results[tag] = r
(out / f"result_{layout}{rank}.json").write_text(json.dumps(results))
"""


def _run(tmp_path, layout, plan):
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    env = dict(os.environ)
    for key in (
        "UNSLOTH_FSDP2",
        "UNSLOTH_FSDP2_DCP_OPTIM",
        "UNSLOTH_TP_SIZE",
        "UNSLOTH_EP_SIZE",
        "UNSLOTH_PARALLEL",
    ):
        env.pop(key, None)
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_NO_LOCAL_GPU = "1",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_CPU_COMPILE = "0",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_CPU_ADAMW4BIT_NATIVE = "0",
        UNSLOTH_CPU_SR_NATIVE = "0",
        UNSLOTH_CPU_8BIT_OPTIMIZER = "1",
        OMP_NUM_THREADS = "1",
        MKL_NUM_THREADS = "1",
        WANDB_DISABLED = "true",
        HF_HUB_OFFLINE = "1",
        ACCELERATE_USE_CPU = "true",
        GLOO_SOCKET_IFNAME = "lo",
        TORCHINDUCTOR_CACHE_DIR = str(tmp_path / "inductor"),
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
    )
    cmd = [sys.executable]
    if layout in ("tp", "ep"):
        env["UNSLOTH_TP_SIZE" if layout == "tp" else "UNSLOTH_EP_SIZE"] = "2"
        cmd += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(probe), str(tmp_path), str(_ROOT), layout, json.dumps(plan)]
    proc = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 2400, cwd = tmp_path)
    files = [tmp_path / f"result_{layout}{r}.json" for r in ((0,) if layout == "one" else (0, 1))]
    assert proc.returncode == 0 and all(f.is_file() for f in files), (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    return [json.loads(f.read_text()) for f in files]


_RECEIVER = {
    "a4": "AdamW4bit",
    "a8": "AdamW8bit",
    "b8": "AdamW",
    "u4": "AdamW4bitFromTrainer",
    "u8": "AdamW4bitFromTrainer",
    "u32": "AdamW4bitFromTrainer",
}


def _check(
    results,
    writers,
    readers,
    controls,
    codes = (),
):
    for rank, res in enumerate(results):
        print(rank, json.dumps(res, indent = 1))
        for tag in writers:
            assert "error" not in res[tag] and res[tag]["steps"] == 4, (rank, tag, res[tag])
        for tag, moments in readers.items():
            r = res[tag]
            assert "error" not in r and r["steps"] == 4, (rank, tag, r)
            assert r["receiver"] == _RECEIVER[tag.split("to")[-1]], (rank, tag, r)
            assert r["exact"] == r["moments"] == moments and not r["wrong"], (rank, tag, r)
            # the replicated embedding / lm_head (and large shards) really hold 8-bit codes
            assert tag not in codes or r["codes"] >= 4, (rank, tag, r)
        for tag, writer in controls.items():
            # same optimizer: the resumed run ends on the uninterrupted run's weights, bit for bit
            assert res[tag]["end"] == res[writer]["end"], (rank, tag, res[tag], res[writer])


@pytest.mark.timeout(3600)
def test_tp_ep_resume_quantized_adam_into_bnb_and_adamw4bit(tmp_path):
    pytest.importorskip("trl")
    pytest.importorskip("torchao.optim")
    pytest.importorskip("bitsandbytes")
    one = _run(tmp_path, "one", [["a4"], ["a8"]])
    _check(one, ["one_a4", "one_a8"], {}, {})
    tp_plan = [
        ["u4"],
        ["u8"],
        ["a4"],
        ["a8"],
        ["b8"],
        ["b8", "u4", "tp"],
        ["b8", "u8", "tp"],
        ["b8", "a4", "tp"],
        ["b8", "a8", "tp"],
        ["b8", "b8", "tp"],
        ["u8", "u8", "tp"],
        # one-process torchao saves resharded into TP with the same optimizer
        ["a4", "a4", "one"],
        ["a8", "a8", "one"],
    ]
    tp = _run(tmp_path, "tp", tp_plan)
    readers = ["tp_tpu4tob8", "tp_tpu8tob8", "tp_tpa4tob8", "tp_tpa8tob8", "tp_tpb8tob8"]
    _check(
        tp,
        ["tp_u4", "tp_u8", "tp_a4", "tp_a8", "tp_b8"],
        {tag: 28 for tag in readers + ["tp_tpu8tou8", "tp_onea4toa4", "tp_onea8toa8"]},
        {"tp_tpb8tob8": "tp_b8"},
        codes = readers,
    )
    one = _run(tmp_path, "one", [["u32", "moe"], ["u8", "moe"]])
    _check(one, ["one_u32", "one_u8"], {}, {})
    ep = _run(
        tmp_path,
        "ep",
        [["u8", "u32", "one"], ["u32", "u8", "one"], ["u32", "u32", "one"], ["u8", "u8", "one"]],
    )
    # 1 layer x (q_proj, v_proj) x (lora_A, lora_B) + embed_tokens + lm_head = 6 trainable tensors, 12 moments
    _check(
        ep,
        [],
        {"ep_oneu32tou8": 12, "ep_oneu8tou32": 12, "ep_oneu32tou32": 12, "ep_oneu8tou8": 12},
        {},
    )
