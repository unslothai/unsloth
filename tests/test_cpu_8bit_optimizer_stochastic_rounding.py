# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU bfloat16 full finetuning with UNSLOTH_CPU_8BIT_OPTIMIZER=1 and a torchao / bitsandbytes 8-bit AdamW rounds
the bfloat16 weights stochastically, as the GPU Trainer does: round to nearest loses every update below half a
bfloat16 ULP, so at lr 1e-5 almost no weight moves. UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 and
optim_args = "bf16_stochastic_round=false" keep it off."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_cpu_backend_tiled_mlp import _tiny_checkpoint, _zoo_has_cpu_tiling

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys
import torch
import unsloth
from unsloth import FastLanguageModel
model_dir, out_dir, optim, optim_args, plain = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] or None, sys.argv[5]
if plain == "1":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype = torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(model_dir)
else:
    model, tok = FastLanguageModel.from_pretrained(model_dir, max_seq_length = 64, dtype = torch.bfloat16,
                                                   load_in_4bit = False, full_finetuning = True)
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
cfg = SFTConfig(output_dir = out_dir, optim = optim, optim_args = optim_args, per_device_train_batch_size = 2,
                max_steps = 3, learning_rate = 1e-5, weight_decay = 0.0, logging_steps = 1, report_to = "none",
                save_strategy = "no", seed = 0, max_length = 32, lr_scheduler_type = "constant",
                dataset_text_field = "text", packing = False)
rows = [{"text": " ".join(f"t{(3 * i + j) % 120 + 3}" for j in range(12))} for i in range(16)]
trainer = SFTTrainer(model = model, args = cfg, train_dataset = Dataset.from_list(rows), processing_class = tok)
before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
trainer.train()
inner = trainer.optimizer
while hasattr(getattr(inner, "optimizer", None), "param_groups"):
    inner = inner.optimizer
moved = [(p.detach() != before[n]).float().mean().item() for n, p in model.named_parameters()
         if n in before and p.dim() == 2 and "embed" not in n and "lm_head" not in n]
print("PROBE " + json.dumps({
    "device_type": unsloth.DEVICE_TYPE,
    "optimizer": type(inner).__module__ + "." + type(inner).__name__,
    "dtype": str(next(iter(before.values())).dtype),
    "sr": getattr(inner, "_unsloth_bf16_stochastic_rounding", None),
    "moved": sum(moved) / max(1, len(moved)),
}))
"""


def _run(
    model_dir,
    tmp,
    optim,
    sr,
    optim_args = "",
    plain = "0",
):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "HF_HUB_OFFLINE": "1",
            "UNSLOTH_CPU_8BIT_OPTIMIZER": "1",
            "UNSLOTH_BF16_STOCHASTIC_ROUNDING": sr,
        }
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            _PROBE,
            model_dir,
            str(tmp / f"out_{optim}_{sr}_{plain}"),
            optim,
            optim_args,
            plain,
        ],
        capture_output = True,
        text = True,
        env = env,
        timeout = 900,
    )
    for line in out.stdout.splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:])
    pytest.fail(out.stdout[-2000:] + out.stderr[-4000:])


@pytest.mark.skipif(not _zoo_has_cpu_tiling(), reason = "unsloth_zoo without the CPU backend")
@pytest.mark.parametrize(
    "optim,package,module",
    [("adamw_torch_8bit", "torchao", "torchao."), ("adamw_8bit", "bitsandbytes", "bitsandbytes.")],
)
def test_cpu_8bit_optimizer_rounds_bf16_stochastically(tmp_path, optim, package, module):
    pytest.importorskip("trl")
    pytest.importorskip(package)
    model_dir = _tiny_checkpoint(str(tmp_path / "ckpt"))
    on = _run(model_dir, tmp_path, optim, "1")
    if on["device_type"] != "cpu":
        pytest.skip(f"this host does not select the CPU backend ({on['device_type']})")
    if not on["optimizer"].startswith(module):
        pytest.skip(f"{optim} is not kept on this CPU stack ({on['optimizer']})")
    off = _run(model_dir, tmp_path, optim, "0")
    assert on["optimizer"] == off["optimizer"], (on, off)
    assert on["dtype"] == "torch.bfloat16", on
    assert on["sr"] and not off["sr"], (on, off)
    assert on["moved"] > 2 * off["moved"], (on, off)
    if optim == "adamw_torch_8bit":
        named_off = _run(model_dir, tmp_path, optim, "1", "bf16_stochastic_round=false")
        assert not named_off["sr"], named_off
    # Only a model Unsloth loaded, as on GPU: a plain transformers model keeps the stock optimizer.
    stock = _run(model_dir, tmp_path, optim, "1", plain = "1")
    assert stock["optimizer"] == on["optimizer"] and not stock["sr"], stock
