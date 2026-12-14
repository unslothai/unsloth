# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
#
# PEFT trainable_token_indices trains token_adapter.trainable_tokens_delta. The embedding getters return the
# wrapper, whose .weight is a merged tensor rebuilt on every read, so the identity match never found the rows:
# embedding_learning_rate was ignored for them and they trained at the base learning rate (even at 0), on the GPU
# optimizer and on the CPU backend alike. Older checkpoints (rows in the base group) still resume.

import json
import os
import subprocess
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest

import unsloth  # noqa: F401  (must precede transformers/trl)

LR, EMBEDDING_LR = 1e-2, 1e-3
_ROOT = Path(__file__).resolve().parents[2]

# Shared by the GPU optimizer test (in process) and the CPU backend probe (subprocess).
_PROBE = r"""
import torch


def build(kind):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 1, tie_word_embeddings = kind == "tied",
    )
    rows, extra = {"embed_tokens": [3, 5], "lm_head": [3, 5]}, None
    if kind == "tied":
        rows = {"embed_tokens": [3, 5]}
    elif kind == "embed_copy":
        # A modules_to_save Embedding copy beside lm_head rows: saved with the module_identity marker before.
        rows, extra = {"lm_head": [3, 5]}, ["embed_tokens"]
    lora = LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], trainable_token_indices = rows,
        modules_to_save = extra,
    )
    return get_peft_model(LlamaForCausalLM(config), lora)


def lrs(model, optimizer):
    named = {id(p): n for n, p in model.named_parameters()}
    return {named[id(p)]: g["lr"] for g in optimizer.param_groups for p in g["params"]}


def resume(module, make_optimizer, kind):
    # A checkpoint from before the fix (rows in the base group) loads into the new layout by parameter.
    model = build(kind)
    real = module._trainable_token_row_ids
    module._trainable_token_row_ids = lambda model: set()
    try:
        old = make_optimizer(model)
    finally:
        module._trainable_token_row_ids = real
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.randn_like(p)
    old.step()
    saved = {id(p): old.state[p]["exp_avg"].clone() for g in old.param_groups for p in g["params"]}
    state = old.state_dict()
    new = make_optimizer(model)
    new.load_state_dict(state)
    moments = all(
        torch.equal(new.state[p]["exp_avg"], saved[id(p)]) for g in new.param_groups for p in g["params"]
    )
    return moments, lrs(model, new)
"""


def _gpu_optimizer(model, pass_model = True):
    # Trainer.train passes the model only when optimizer creation is delayed (FSDP); main then refused rows-only
    # models, and silently gave the rows the base rate otherwise.
    from transformers import Trainer
    from trl import SFTConfig

    from unsloth.trainer import UnslothTrainer

    args = SFTConfig(
        output_dir = "/tmp/unsloth-token-rows-test",
        learning_rate = LR,
        optim = "adamw_torch",
        report_to = [],
    )
    args.embedding_learning_rate = EMBEDDING_LR
    trainer = SimpleNamespace(args = args, model = model, optimizer = None)
    trainer.get_decay_parameter_names = MethodType(Trainer.get_decay_parameter_names, trainer)
    if pass_model:
        return UnslothTrainer.create_optimizer(trainer, model)
    return UnslothTrainer.create_optimizer(trainer)


def _check(lrs, tied):
    rows = {n: lr for n, lr in lrs.items() if "trainable_tokens_delta" in n}
    assert len(rows) == (1 if tied else 2), lrs
    assert set(rows.values()) == {EMBEDDING_LR}, lrs
    assert {lr for n, lr in lrs.items() if "lora_" in n} == {LR}, lrs


def _rows_lr(lrs):
    return {lr for n, lr in lrs.items() if "trainable_tokens_delta" in n}


@pytest.mark.parametrize("pass_model", [False, True])
@pytest.mark.parametrize("tied", [False, True])
def test_gpu_optimizer_gives_token_rows_embedding_learning_rate(tied, pass_model):
    pytest.importorskip("peft")
    probe = {}
    exec(_PROBE, probe)
    model = probe["build"]("tied" if tied else "untied")
    _check(probe["lrs"](model, _gpu_optimizer(model, pass_model)), tied)


@pytest.mark.parametrize("kind", ["untied", "tied", "embed_copy"])
def test_gpu_optimizer_resumes_a_checkpoint_saved_before_the_fix(kind):
    pytest.importorskip("peft")
    import unsloth.trainer as module

    probe = {}
    exec(_PROBE, probe)
    moments, lrs = probe["resume"](module, lambda model: _gpu_optimizer(model, False), kind)
    assert moments
    assert _rows_lr(lrs) == {EMBEDDING_LR}, lrs


_CPU_PROBE = (
    _PROBE
    + r"""
import json
import unsloth
import unsloth._cpu_init as module
from unsloth.trainer import UnslothTrainer, UnslothTrainingArguments

assert module.UnslothTrainer is UnslothTrainer, "the CPU backend did not load"


def make_optimizer(model):
    trainer = UnslothTrainer.__new__(UnslothTrainer)  # create_optimizer needs no dataset or tokenizer
    trainer.args = UnslothTrainingArguments(
        output_dir = "unused", learning_rate = %(lr)r, embedding_learning_rate = %(emb)r, report_to = [],
        optim = "adamw_torch",
    )
    trainer.model, trainer.optimizer, trainer.optimizer_cls_and_kwargs = model, None, None
    return trainer.create_optimizer()


out = {}
for kind in ("untied", "tied"):
    model = build(kind)
    out[kind] = lrs(model, make_optimizer(model))
out["resume"] = {kind: resume(module, make_optimizer, kind) for kind in ("untied", "tied", "embed_copy")}
print("PROBE " + json.dumps(out))
"""
    % {"lr": LR, "emb": EMBEDDING_LR}
)


def test_cpu_backend_gives_token_rows_embedding_learning_rate():
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    import importlib.util

    spec = importlib.util.find_spec("unsloth_zoo")
    if not (
        spec
        and any((Path(p) / "cpu" / "loader.py").is_file() for p in spec.submodule_search_locations)
    ):
        pytest.skip(
            reason = "installed unsloth_zoo predates the CPU backend (no unsloth_zoo/cpu/loader.py), "
            "so UNSLOTH_FORCE_CPU cannot load UnslothTrainer from unsloth/_cpu_init.py"
        )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "UNSLOTH_FORCE_CPU": "1",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
        }
    )
    out = subprocess.run(
        [sys.executable, "-c", _CPU_PROBE], capture_output = True, text = True, env = env, timeout = 1200
    )
    probe = next(
        (json.loads(line[6:]) for line in out.stdout.splitlines() if line.startswith("PROBE ")),
        None,
    )
    assert probe is not None, out.stderr[-3000:]
    _check(probe["untied"], tied = False)
    _check(probe["tied"], tied = True)
    for kind, (moments, resumed) in probe["resume"].items():
        assert moments, kind
        assert _rows_lr(resumed) == {EMBEDDING_LR}, (kind, resumed)


def test_previous_layout_resumes_after_tensor_parallel_split_the_groups(tmp_path):
    # Native TP / FSDP2 split each mixed DTensor / plain group before the checkpoint was saved, so the
    # checkpoint's groups are the split previous layout; matching the unsplit one restored the wrong lr.
    torch = pytest.importorskip("torch")
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, distribute_tensor

    from unsloth._optimizer_groups import (
        _EMBEDDING_SPLIT_MARKER,
        _TOKEN_ROWS_SPLIT,
        _group_layout,
        _install_legacy_resume,
    )
    from unsloth.models.fsdp2_native import split_param_groups

    started = not dist.is_initialized()
    if started:
        dist.init_process_group(
            "gloo", init_method = f"file://{tmp_path / 'pg'}", rank = 0, world_size = 1
        )
    try:
        mesh = init_device_mesh("cpu", (1,))
        sharded = torch.nn.Parameter(distribute_tensor(torch.randn(4, 4), mesh, [Replicate()]))
        plain, rows = torch.nn.Parameter(torch.randn(4)), torch.nn.Parameter(torch.randn(2, 4))
        before = [{"params": [sharded, plain, rows], "lr": LR, "weight_decay": 0.0}]
        old = torch.optim.AdamW(split_param_groups(before), lr = LR)
        for p in (sharded, plain, rows):
            p.grad = torch.ones_like(p)
        old.step()
        state = old.state_dict()
        saved = {id(p): old.state[p]["exp_avg"].clone() for p in (sharded, plain, rows)}
        marker = {"weight_decay": 0.0, _EMBEDDING_SPLIT_MARKER: _TOKEN_ROWS_SPLIT}
        after = [
            {"params": [sharded, plain], "lr": LR, **marker},
            {"params": [rows], "lr": EMBEDDING_LR, **marker},
        ]
        new = torch.optim.AdamW(after, lr = LR)
        _install_legacy_resume(new, previous_layouts = {None: _group_layout(before)})
        new.param_groups[:] = split_param_groups(new.param_groups)
        new.load_state_dict(state)

        def local(t):
            return t.full_tensor() if hasattr(t, "full_tensor") else t

        for p in (sharded, plain, rows):
            assert torch.equal(local(new.state[p]["exp_avg"]), local(saved[id(p)]))
        lrs = {id(p): g["lr"] for g in new.param_groups for p in g["params"]}
        assert (
            lrs[id(rows)] == EMBEDDING_LR and lrs[id(plain)] == LR and lrs[id(sharded)] == LR
        ), lrs
    finally:
        if started:
            dist.destroy_process_group()
