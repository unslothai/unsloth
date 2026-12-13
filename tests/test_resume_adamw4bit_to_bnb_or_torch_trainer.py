# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Single process Trainer: an adamw_4bit_unsloth checkpoint (default or 32-bit embeddings) resumes with
optim = "adamw_8bit" (bitsandbytes on CPU via UNSLOTH_CPU_8BIT_OPTIMIZER=1) or "adamw_torch". The packed
4-bit / blockwise 8-bit slots used to reach bitsandbytes as is (KeyError 'state1' at the first step), and
the 32-bit embedding groups AdamW4bit moved to the end failed the group count check."""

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
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

out, phase, bits, optim, ckpt = sys.argv[1], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
tok = PreTrainedTokenizerFast(tokenizer_object = Tokenizer(WordLevel(vocab, unk_token = "<unk>")),
                              pad_token = "<pad>", eos_token = "<eos>", unk_token = "<unk>")
rows = Dataset.from_dict({"input_ids": [list(range(3 + i, 19 + i)) for i in range(8)]})
torch.manual_seed(0)
model = LlamaForCausalLM(LlamaConfig(
    vocab_size = 128, hidden_size = 64, intermediate_size = 96, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
    tie_word_embeddings = False,
))
extra = {"optim_args": f"embedding_bits={bits}"} if bits != "default" else {}
args = unsloth.UnslothTrainingArguments(
    output_dir = out, use_cpu = True, report_to = "none", weight_decay = 0.01, learning_rate = 1e-3,
    optim = optim, per_device_train_batch_size = 2, max_steps = 4, save_steps = 2, save_strategy = "steps",
    lr_scheduler_type = "linear", disable_tqdm = True, dataloader_num_workers = 0, logging_steps = 1,
    dataset_kwargs = {"skip_prepare_dataset": True}, bf16 = False, fp16 = False, **extra,
)
trainer = unsloth.UnslothTrainer(model = model, args = args, train_dataset = rows, processing_class = tok)
losses = []
try:
    trainer.train(resume_from_checkpoint = ckpt if phase == "resume" else None)
except Exception as exc:
    print("RESULT " + json.dumps({"error": repr(exc)[:400]}))
    raise SystemExit(0)
inner = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
kinds = sorted({
    "4" if "m_codes" in s else "8" if "state1" in s and s["state1"].dtype == torch.uint8
    else "32" for s in inner.state.values() if s
})
print("RESULT " + json.dumps({
    "steps": trainer.state.global_step,
    "optimizer": type(inner).__module__.split(".")[0] + "." + type(inner).__name__,
    "groups": [len(g["params"]) for g in inner.param_groups],
    "decay": [g["weight_decay"] for g in inner.param_groups],
    "lrs": [h["learning_rate"] for h in trainer.state.log_history if "learning_rate" in h],
    "kinds": kinds,
    "finite": all(torch.isfinite(p).all().item() for p in model.parameters()),
}))
"""


def _bnb_cpu_8bit():
    try:
        import bitsandbytes as bnb
        import torch

        w = torch.nn.Parameter(torch.zeros(4096))
        w.grad = torch.ones(4096)
        opt = bnb.optim.AdamW8bit([w], lr = 1e-3)
        opt.step()
        return opt.state[w]["state1"].dtype == torch.uint8
    except Exception:
        return False


def _run(
    tmp_path,
    phase,
    bits,
    optim,
    out,
    ckpt = "",
):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_EP_", "UNSLOTH_CP_"))
        and k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "UNSLOTH_DISABLE_CPU_FALLBACK")
        and k != "UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS"
    }
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_CPU_COMPILE = "0",
        UNSLOTH_CPU_8BIT_OPTIMIZER = "1",
        OMP_NUM_THREADS = "1",
        WANDB_DISABLED = "true",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / f"compiled_{phase}"),
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(out), str(_ROOT), phase, bits, optim, str(ckpt)],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    if not lines and "No module named 'unsloth_zoo.cpu'" in proc.stderr:
        pytest.skip(reason = "installed unsloth_zoo predates the CPU backend")
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-6000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("bits", ["default", "32"])
@pytest.mark.parametrize("optim", ["adamw_8bit", "adamw_torch"])
def test_trainer_resume_adamw4bit_into_bnb_or_torch(tmp_path, bits, optim):
    if optim == "adamw_8bit" and not _bnb_cpu_8bit():
        pytest.skip(
            reason = "the CPU 8-bit backend needs bitsandbytes >= 0.50 with CPU 8-bit optimizers"
        )
    saved = _run(tmp_path, "save", bits, "adamw_4bit_unsloth", tmp_path / "run")
    assert "error" not in saved and saved["steps"] == 4, saved
    got = _run(
        tmp_path, "resume", bits, optim, tmp_path / "resumed", tmp_path / "run" / "checkpoint-2"
    )
    assert "error" not in got, got
    assert got["steps"] == 4 and got["finite"], got
    want = "bitsandbytes.AdamW" if optim == "adamw_8bit" else "torch.AdamW"
    assert got["optimizer"] == want, got
    # Trainer order (decay, no decay) restored, not AdamW4bit's trailing 32-bit embedding groups
    assert len(got["groups"]) == 2 and got["decay"] == [0.01, 0.0], got
    # the linear schedule continues where the save left off
    assert got["lrs"] == saved["lrs"][len(saved["lrs"]) - len(got["lrs"]) :], (saved, got)
    assert "4" not in got["kinds"], got
