# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import importlib.util
import logging
from pathlib import Path

import pytest

_TRAINING = Path(__file__).resolve().parents[1] / "core" / "training"
_TRAINER = _TRAINING / "trainer.py"


def _load(name):
    """By path: the core.training package import pulls in the whole Studio backend."""
    spec = importlib.util.spec_from_file_location(f"_st_{name}", _TRAINING / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parallel_launch = _load("parallel_launch")
_muon_args = _load("muon_args")
DISTRIBUTED_NS = _muon_args.DISTRIBUTED_NS
muon_ddp_optim_args = _muon_args.muon_ddp_optim_args


@pytest.mark.parametrize(
    "optim, optim_args, full, ranks, expected",
    [
        ("muon", None, True, 2, DISTRIBUTED_NS),
        ("Muon", "", True, 4, DISTRIBUTED_NS),
        ("muon", "ns_steps=5", True, 2, "ns_steps=5," + DISTRIBUTED_NS),
        ("muon", "distributed_ns=false", True, 2, "distributed_ns=false"),
        ("muon", None, False, 2, None),  # LoRA: measured no gain
        ("muon", None, True, 1, None),
        ("muon_8bit", None, True, 2, None),  # Core ignores it with 8-bit momentum
        ("adamw_8bit", None, True, 2, None),
        (None, None, True, 2, None),
    ],
)
def test_muon_ddp_optim_args(optim, optim_args, full, ranks, expected):
    assert muon_ddp_optim_args(optim, optim_args, full, ranks) == expected


def _apply_method():
    """trainer.py's _apply_muon_ddp_optim_args, run without importing Unsloth."""
    tree = ast.parse(_TRAINER.read_text(encoding = "utf-8"))
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_apply_muon_ddp_optim_args"
    )
    scope = {
        "_parallel_launch": parallel_launch,
        "muon_ddp_optim_args": muon_ddp_optim_args,
        "logger": logging.getLogger("t"),
    }
    exec(compile(ast.Module(body = [fn], type_ignores = []), str(_TRAINER), "exec"), scope)
    return scope["_apply_muon_ddp_optim_args"]


class _Trainer:
    def __init__(
        self,
        full,
        collective = False,
    ):
        self._full_finetuning = full
        self._collective = collective

    def _gguf_export_is_collective(self):
        return self._collective


@pytest.mark.parametrize(
    "world, parallel, full, collective, expected",
    [
        ("2", "", True, False, DISTRIBUTED_NS),
        ("1", "", True, False, None),
        ("2", "", False, False, None),
        ("2", "", True, True, None),  # FSDP2 / TP / PP / EP
        ("2", "cp=2", True, False, None),
    ],
)
def test_trainer_applies_it_on_plain_ddp_only(
    monkeypatch, world, parallel, full, collective, expected
):
    monkeypatch.setenv(parallel_launch._WORLD_ENV, world)
    monkeypatch.setenv("UNSLOTH_PARALLEL", parallel)
    config = {"optim": "muon"}
    _apply_method()(_Trainer(full, collective), config)
    assert config.get("optim_args") == expected


def test_trainer_applies_it_before_the_sft_config():
    src = _TRAINER.read_text(encoding = "utf-8")
    call = src.index(
        "self._apply_muon_ddp_optim_args(config_args)", src.index("def _train_worker(")
    )
    assert call < src.index("build_training_args(SFTConfig, **config_args)")
    assert "self._full_finetuning = bool(full_finetuning)" in src
