# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A run resumes as if it had never stopped, with every optimizer the Trainer builds here. Adafactor's did not: its eps
is a pair, which the reader of packed Adam moments took as a number, and its float32 state was cast to bf16 weights."""

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
from transformers.optimization import Adafactor

from unsloth.models import portable_resume
from unsloth.optimizers import cpu_offload_step


def _model(dtype):
    torch.manual_seed(3)
    return torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.Linear(5, 3)).to(dtype)


def _adafactor(model):
    return Adafactor(model.parameters(), lr = 1e-2, relative_step = False, scale_parameter = False)


def _steps(model, optimizer, seeds):
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed)
        for p in model.parameters():
            p.grad = torch.randn(p.shape, generator = generator).to(p.dtype)
        optimizer.step()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_adafactor_resumes_as_if_never_stopped(dtype, tmp_path):
    whole, first = _model(dtype), _model(dtype)
    whole_optimizer, first_optimizer = _adafactor(whole), _adafactor(first)
    _steps(whole, whole_optimizer, range(6))
    _steps(first, first_optimizer, range(3))
    torch.save(first_optimizer.state_dict(), tmp_path / "optimizer.pt")

    second = _model(dtype)
    second.load_state_dict(first.state_dict())
    optimizer = _adafactor(second)
    saved = torch.load(tmp_path / "optimizer.pt", weights_only = False)
    saved = dict(saved, state = cpu_offload_step.float_moments_of(optimizer, saved))
    optimizer.load_state_dict(saved)
    portable_resume._keep_adafactor_precision(optimizer, saved)
    assert optimizer.state[second[0].weight]["exp_avg_sq_row"].dtype == torch.float32
    _steps(second, optimizer, range(3, 6))
    for a, b in zip(whole.parameters(), second.parameters()):
        assert torch.equal(a, b)


def test_other_optimizers_are_left_alone():
    model = _model(torch.bfloat16)
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.1, momentum = 0.9)
    _steps(model, optimizer, range(1))
    before = {p: dict(s) for p, s in optimizer.state.items()}
    portable_resume._keep_adafactor_precision(optimizer, optimizer.state_dict())
    assert all(optimizer.state[p][k] is v for p, s in before.items() for k, v in s.items())


@pytest.mark.parametrize(
    "group, eps",
    [
        ({"eps": 1e-6}, 1e-6),
        ({"eps": (1e-30, 1e-3)}, 1e-8),
        ({"eps": [None, 1e-3]}, 1e-8),
        ({"eps": None}, 1e-8),
        ({}, 1e-8),
    ],
)
def test_the_eps_of_packed_adam_moments(group, eps):
    assert cpu_offload_step._adam_eps(group) == eps
    p = torch.nn.Parameter(torch.zeros(1))
    optimizer = types.SimpleNamespace(param_groups = [{"params": [p], **group}])
    assert cpu_offload_step._optimizer_eps(optimizer, p) == eps


_ROOT = Path(__file__).resolve().parents[1]
_PROBE = r"""
import json, os, sys
import unsloth
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
from transformers.optimization import Adafactor, AdafactorSchedule
from unsloth.optimizers import adamw_4bit, muon

muon._patch_trainer_get_optimizer_cls_and_kwargs()
adamw_4bit._patch_trainer_get_optimizer_cls_and_kwargs()
out = sys.argv[1]
generator = torch.Generator().manual_seed(1)
rows = [{"input_ids": x, "labels": x} for x in torch.randint(3, 128, (16, 12), generator = generator)]


class NoNumbers(torch.optim.SGD):
    # Settings of other optimizers that may be None
    def __init__(self, params, lr):
        super().__init__(params, lr = lr, momentum = 0.9)
        for g in self.param_groups:
            g.update(eps = None, betas = None, clip_threshold = None)


# As unsloth.optimizers sets them for optim = "muon" and so on in Unsloth's own training arguments
OURS = {
    "muon": "unsloth_muon=1",
    "muon_8bit": "unsloth_muon=1,momentum_8bit=1",
    "adamw_4bit_unsloth": "unsloth_adamw_4bit=1",
}


def prebuilt(name, model):
    if name == "Adafactor(lr=None)":
        optimizer = Adafactor(model.parameters(), lr = None, relative_step = True, warmup_init = True)
        return optimizer, AdafactorSchedule(optimizer)
    if name == "Adafactor(beta1)":
        return Adafactor(model.parameters(), lr = 2e-3, relative_step = False, beta1 = 0.9), None
    if name == "torch.optim.Adafactor":
        return torch.optim.Adafactor(model.parameters(), lr = 2e-3), None
    if name == "settings of None":
        return NoNumbers(model.parameters(), lr = 2e-3), None
    return None, None


def run(name, dtype, resume):
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size = 128, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
    )).to(getattr(torch, dtype))
    folder = os.path.join(out, "".join(c if c.isalnum() else "_" for c in name + dtype))
    optimizers = prebuilt(name, model)
    args = TrainingArguments(
        output_dir = folder, per_device_train_batch_size = 2, max_steps = 4, learning_rate = 2e-3,
        save_strategy = "steps", save_steps = 2, logging_steps = 1, report_to = "none", use_cpu = True,
        disable_tqdm = True, lr_scheduler_type = "linear", weight_decay = 0.01,
        optim = "adamw_torch" if optimizers[0] is not None or name in OURS else name,
        optim_args = OURS.get(name),
    )
    trainer = Trainer(model = model, args = args, train_dataset = rows, optimizers = optimizers)
    trainer.create_optimizer()
    yield type(getattr(trainer.optimizer, "optimizer", trainer.optimizer)).__name__
    trainer.train(resume_from_checkpoint = os.path.join(folder, "checkpoint-2") if resume else None)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    yield losses, [p.detach().clone() for p in model.parameters()]


for name in sys.argv[3].split("|"):
    for dtype in ("float32", "bfloat16"):
        whole = run(name, dtype, False)
        try:
            kind = next(whole)
        except Exception as exc:  # its package is not installed, or it needs a GPU
            print("PROBE " + json.dumps([name, dtype, "unavailable", repr(exc)[:200]]), flush = True)
            continue
        try:
            losses, weights = next(whole)
            again = run(name, dtype, True)
            next(again)
            resumed_losses, resumed = next(again)
            off = max((a.float() - b.float()).abs().max().item() for a, b in zip(weights, resumed))
            verdict = "equal" if off == 0 and losses == resumed_losses and len(losses) == 4 else "differs"
            detail = [off, losses, resumed_losses]
        except Exception as exc:
            verdict, detail = "failed", repr(exc)[:300]
        print("PROBE " + json.dumps([name, dtype, verdict, kind, detail]), flush = True)
"""
_NEEDED = (
    "adafactor",
    "adamw_torch",
    "sgd",
    "adagrad",
    "rmsprop",
    "muon",
    "Adafactor(lr=None)",
    "Adafactor(beta1)",
    "torch.optim.Adafactor",
    "settings of None",
)
# bitsandbytes' 8-bit and paged optimizers are left out: on the CPU the Trainer uses torch AdamW for them.
_IF_INSTALLED = (
    "adamw_torch_fused",
    "ademamix",
    "muon_8bit",
    "adamw_4bit_unsloth",
    "adamw_torch_4bit",
    "schedule_free_adamw",
    "schedule_free_radam",
    "schedule_free_sgd",
    "stable_adamw",
)


def test_every_optimizer_resumes_as_if_never_stopped(tmp_path):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_EP_", "UNSLOTH_CP_"))
        and k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        WANDB_DISABLED = "true",
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            _PROBE,
            str(tmp_path),
            str(_ROOT),
            "|".join(_NEEDED + _IF_INSTALLED),
        ],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(tmp_path),
        timeout = 1200,
    )
    results = [json.loads(l[6:]) for l in out.stdout.splitlines() if l.startswith("PROBE ")]
    if not results and "No module named 'unsloth_zoo" in out.stderr:
        pytest.skip("unsloth_zoo has no CPU backend")
    assert len(results) == 2 * len(_NEEDED + _IF_INSTALLED), out.stderr[-3000:]
    print("\n".join(map(str, results)))
    kinds = {r[0]: r[3] for r in results if r[2] != "unavailable"}
    for name, kind in {
        "adafactor": "Adafactor",
        "muon": "UnslothMuon",
        "muon_8bit": "UnslothMuon",
        "adamw_4bit_unsloth": "AdamW4bitFromTrainer",
    }.items():
        assert kinds[name] == kind, kinds
    wrong = [
        r
        for r in results
        if r[2] in ("failed", "differs") or (r[2] == "unavailable" and r[0] in _NEEDED)
    ]
    assert not wrong, wrong
