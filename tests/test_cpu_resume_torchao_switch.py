# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
import unsloth
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
import torch
assert not torch.cuda.is_available()
import torchao.optim
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainerCallback, TrainingArguments

warnings.simplefilter("ignore")
out = sys.argv[1]
rows = [{"input_ids": torch.arange(3 + i, 19 + i), "labels": torch.arange(3 + i, 19 + i)} for i in range(8)]
CLS = {"t": torch.optim.AdamW, "4": torchao.optim.AdamW4bit, "8": torchao.optim.AdamW8bit}


def dense(v):
    return v if type(v) is torch.Tensor else v.dequantize().float()


def expected(inner, p, key, saved):
    if type(inner) is torch.optim.AdamW:
        return dense(saved).to(p.dtype)  # torch's load casts moments to the parameter dtype
    buffer = inner._new_buffer(p, key == "exp_avg")
    if type(buffer) is type(saved) and getattr(buffer, "block_size", None) == getattr(saved, "block_size", None):
        return saved
    if type(buffer) is torch.Tensor:
        return dense(saved)
    buffer.copy_(dense(saved).float())
    return buffer


def same(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is torch.Tensor:
        return a.dtype == b.dtype and torch.equal(a, b)
    return a.block_size == b.block_size and all(
        torch.equal(getattr(a, f), getattr(b, f)) for f in ("codes", "scale", "qmap")
    )


def run(src, dst):
    tag = src + dst
    ckpt = os.path.join(out, "0" + src, "checkpoint-2") if src != "0" else None
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
        tie_word_embeddings = False,
    ))
    args = TrainingArguments(
        output_dir = os.path.join(out, tag), per_device_train_batch_size = 2, max_steps = 4,
        learning_rate = 1e-3, save_strategy = "steps" if ckpt is None else "no", save_steps = 2,
        report_to = "none", use_cpu = True, disable_tqdm = True, lr_scheduler_type = "linear",
        optim = "adamw_torch_4bit" if dst == "4" else "adamw_torch", dataloader_num_workers = 0,
        weight_decay = 0.01,
    )
    extra = {"optimizer_cls_and_kwargs": (torchao.optim.AdamW8bit, {"lr": 1e-3})} if dst == "8" else {}
    result = {}

    class Check(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer = None, **kwargs):
            if ckpt is None:
                return
            inner = getattr(optimizer, "optimizer", optimizer)
            assert type(inner) is CLS[dst], type(inner)
            saved = torch.load(os.path.join(ckpt, "optimizer.pt"), weights_only = False)
            live = [p for g in inner.param_groups for p in g["params"]]
            ids = [i for g in saved["param_groups"] for i in g["params"]]
            exact, packed, wrong = 0, 0, []
            for i, p in zip(ids, live):
                for key in ("exp_avg", "exp_avg_sq"):
                    got = inner.state[p][key]
                    want = expected(inner, p, key, saved["state"][i][key])
                    packed += type(got) is not torch.Tensor
                    if same(got, want):
                        exact += 1
                    else:
                        wrong.append([i, key, type(got).__name__, type(want).__name__])
            result.update(
                moments = 2 * len(live), exact = exact, packed = packed, wrong = wrong[:4],
                lr = [[type(g["lr"]).__name__, float(g["lr"])] for g in inner.param_groups],
                saved_lr = [float(g["lr"]) for g in saved["param_groups"]],
            )

    trainer = Trainer(model = model, args = args, train_dataset = rows, callbacks = [Check()], **extra)
    try:
        trainer.train(resume_from_checkpoint = ckpt)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        return result
    inner = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    result["steps"] = trainer.state.global_step
    result["end_types"] = sorted({type(s["exp_avg"]).__name__ for s in inner.state.values()})
    result["end_lr"] = sorted({type(g["lr"]).__name__ for g in inner.param_groups})
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        digest.update(name.encode())
        digest.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    result["end_weights"] = digest.hexdigest()
    return result


results = {}
for spec in sys.argv[3:]:
    results[spec] = run(spec[0], spec[1])
print("RESULT " + json.dumps(results))
"""

_SWITCHES = ("t4", "t8", "4t", "8t", "48", "84")
_SAME = ("tt", "44", "88")


def test_torchao_adamw_switch_on_resume(tmp_path):
    pytest.importorskip("torchao.optim")
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_NO_LOCAL_GPU = "1",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_CPU_COMPILE = "0",
        UNSLOTH_CPU_THREADS = "1",
        OMP_NUM_THREADS = "1",
        MKL_NUM_THREADS = "1",
        WANDB_DISABLED = "true",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
    )
    specs = ["0t", "04", "08", *_SWITCHES, *_SAME]
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path), str(_ROOT), *specs],
        env = env,
        capture_output = True,
        text = True,
        timeout = 1500,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-6000:]
    res = json.loads(lines[-1][len("RESULT ") :])
    print(json.dumps(res, indent = 1))
    for spec in specs:
        assert "error" not in res[spec], (spec, res[spec])
        assert res[spec]["steps"] == 4, (spec, res[spec])
    for spec in (*_SWITCHES, *_SAME):
        r, dst = res[spec], spec[1]
        assert r["exact"] == r["moments"] and not r["wrong"], (spec, r)
        assert (r["packed"] > 0) == (dst != "t"), (spec, r)
        assert all(t == ("float" if dst == "t" else "Tensor") for t, _ in r["lr"]), (spec, r)
        assert [v for _, v in r["lr"]] == pytest.approx(r["saved_lr"], rel = 1e-6), (spec, r)
        assert r["end_types"] == res["0" + dst]["end_types"], (spec, r)
        # the scheduler must not write torchao's tensor lr back into a torch AdamW group
        assert r["end_lr"] == res["0" + dst]["end_lr"], (spec, r)
    for spec in _SAME:
        assert res[spec]["end_weights"] == res["0" + spec[0]]["end_weights"], (spec, res[spec])


def test_requantize_packs_low_precision_moments_as_float32():
    pytest.importorskip("torchao.optim")
    import torch
    import torchao.optim

    from unsloth.models.portable_resume import _requantize

    p = torch.nn.Parameter(torch.zeros(64, 128, dtype = torch.bfloat16))
    for cls in (torchao.optim.AdamW4bit, torchao.optim.AdamW8bit):
        opt = cls([p], lr = 1e-3)
        moment = torch.randn(64, 128) * 1e-3
        moment[:16] = 0  # zero blocks: a bf16 / fp16 scale would underflow
        for dtype in (torch.bfloat16, torch.float16):
            low = moment.to(dtype)
            got = _requantize(opt, "exp_avg", low, p)
            want = opt._new_buffer(p, True)
            want.copy_(low.float())
            assert torch.equal(got.codes, want.codes) and torch.equal(got.scale, want.scale), (
                cls,
                dtype,
            )
            assert torch.isfinite(got.dequantize()).all(), (cls, dtype)


def test_scheduler_lrs_follow_the_receiving_optimizer():
    import torch

    from unsloth.models.portable_resume import remap_scheduler_state

    p = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([p], lr = 1e-3)
    saved = {"base_lrs": [torch.tensor(1e-3)], "_last_lr": [torch.tensor(5e-4)], "last_epoch": 2}
    out = remap_scheduler_state(opt, saved)
    assert out["base_lrs"] == [pytest.approx(1e-3)] and type(out["base_lrs"][0]) is float
    assert type(out["_last_lr"][0]) is float and out["last_epoch"] == 2
    plain = {"base_lrs": [1e-3], "_last_lr": [5e-4], "last_epoch": 2}
    assert remap_scheduler_state(opt, plain) is plain
