# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Collective forwards (FSDP, ZeRO-3, TP, EP, CP) turn GRPO packing and PrefixGrouper off: say so once,
on rank 0, and never under DDP / single GPU. Helpers are lifted from rl_replacements.py with ast."""

import ast
import multiprocessing
import os
import re
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "unsloth" / "models" / "rl_replacements.py"
SOURCE = SOURCE_PATH.read_text(encoding = "utf-8")
NAMES = ("_unsloth_grpo_collective_notice", "_unsloth_grpo_refuse_rank_local_forwards")
NOTICE = re.compile(r"Unsloth: GRPO .* turned off under ")


def _helpers():
    nodes = [
        n for n in ast.parse(SOURCE).body if isinstance(n, ast.FunctionDef) and n.name in NAMES
    ]
    namespace = {"os": os, "__name__": "_grpo_notice_test"}
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(SOURCE_PATH), "exec"), namespace)
    return namespace


def _setup(monkeypatch, collective):
    zoo = types.ModuleType("unsloth_zoo.rl_replacements")
    zoo.grpo_forwards_are_collective = lambda model: collective
    monkeypatch.setitem(sys.modules, "unsloth_zoo.rl_replacements", zoo)
    # A fresh owner of the once-per-process flag.
    monkeypatch.setitem(
        sys.modules, "unsloth.models.rl_replacements", types.ModuleType("rl_replacements")
    )
    for env in ("UNSLOTH_GRPO_SEQ_PACKING", "UNSLOTH_GRPO_PREFIX_GROUPER"):
        monkeypatch.delenv(env, raising = False)
    trainer = SimpleNamespace(
        accelerator = SimpleNamespace(unwrap_model = lambda m, keep_fp32_wrapper = False: m)
    )
    return _helpers()["_unsloth_grpo_refuse_rank_local_forwards"], trainer


def _notices(text):
    return [line for line in text.splitlines() if NOTICE.search(line)]


def test_collective_forwards_print_one_notice(monkeypatch, capsys):
    refuse, trainer = _setup(monkeypatch, True)
    for _ in range(3):  # called on every scoring pass and loss
        assert refuse(trainer, torch.nn.Linear(2, 2)) is True
    lines = _notices(capsys.readouterr().out)
    assert len(lines) == 1, lines
    assert "sequence packing and PrefixGrouper" in lines[0]
    assert "FSDP / DeepSpeed ZeRO-3" in lines[0]


@pytest.mark.parametrize(
    "attr, layout",
    [("_unsloth_ep", "expert parallel"), ("_unsloth_tp", "tensor parallel")],
)
def test_notice_names_the_layout(monkeypatch, capsys, attr, layout):
    refuse, trainer = _setup(monkeypatch, True)
    model = torch.nn.Linear(2, 2)
    model.__dict__[attr] = object()
    refuse(trainer, model)
    (line,) = _notices(capsys.readouterr().out)
    assert f"under {layout}:" in line


def test_ddp_and_single_gpu_print_nothing(monkeypatch, capsys):
    refuse, trainer = _setup(monkeypatch, False)
    model = torch.nn.Linear(2, 2)
    assert refuse(trainer, model) is False
    assert _notices(capsys.readouterr().out) == []
    assert "_unsloth_seq_packing_grad_ok" not in model.__dict__


def test_notice_names_only_what_was_on(monkeypatch, capsys):
    refuse, trainer = _setup(monkeypatch, True)
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER", "0")
    refuse(trainer, torch.nn.Linear(2, 2))
    (line,) = _notices(capsys.readouterr().out)
    assert "GRPO sequence packing turned off" in line
    refuse, trainer = _setup(monkeypatch, True)
    monkeypatch.setenv("UNSLOTH_GRPO_SEQ_PACKING", "0")
    refuse(trainer, torch.nn.Linear(2, 2))
    assert _notices(capsys.readouterr().out) == []


def test_generated_trainer_and_context_parallel_reach_the_notice():
    notice = (
        'RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_collective_notice))'
    )
    refuse = 'RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource(_unsloth_grpo_refuse_rank_local_forwards))'
    assert SOURCE.index(notice) < SOURCE.index(refuse)
    cp = (ROOT / "unsloth" / "context_parallel.py").read_text(encoding = "utf-8")
    assert '_unsloth_grpo_collective_notice(self.model, "context parallel")' in cp


def _rank(rank, world, init, collective, out):
    sys.stdout = open(out, "w")
    torch.distributed.init_process_group("gloo", init_method = init, rank = rank, world_size = world)
    try:

        class _MP:
            def setitem(self, mapping, key, value):
                mapping[key] = value

            def delenv(
                self,
                name,
                raising = True,
            ):
                os.environ.pop(name, None)

        refuse, trainer = _setup(_MP(), collective)
        for _ in range(3):
            refuse(trainer, torch.nn.Linear(2, 2))
        torch.distributed.barrier()
    finally:
        sys.stdout.flush()
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("collective", [True, False])
def test_two_gloo_ranks_print_on_rank_zero_only(collective):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        init = "file://" + os.path.join(tmp, "store")
        outs = [os.path.join(tmp, f"rank{r}.txt") for r in range(2)]
        procs = [
            ctx.Process(target = _rank, args = (r, 2, init, collective, outs[r])) for r in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(120)
            assert p.exitcode == 0
        counts = [len(_notices(Path(o).read_text())) for o in outs]
    assert counts == ([1, 0] if collective else [0, 0])
