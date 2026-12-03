# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A multi-GPU GGUF run exports its LoRA GGUF with save_pretrained_gguf, which under FSDP2 / tensor / pipeline
parallel is a collective: rank 0 writes while the other ranks join the gather. Every rank must call it there;
under DDP only the main rank does."""

import ast
import contextlib
import json
import logging
import os
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO = Path(__file__).resolve().parents[3]
_TRAINER = _REPO / "studio" / "backend" / "core" / "training" / "trainer.py"
_METHODS = (
    "_finalize_training",
    "_export_gguf_lora",
    "_gguf_export_is_collective",
    "_patch_adapter_config",
)


def _methods(rank: int, world: int):
    """The trainer's own methods, bound to a _parallel_launch that reports `rank` of `world`."""
    cls = next(
        n
        for n in ast.parse(_TRAINER.read_text(encoding = "utf-8")).body
        if isinstance(n, ast.ClassDef) and n.name == "UnslothTrainer"
    )
    fns = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in _METHODS]
    launch = SimpleNamespace(
        is_main_rank = lambda: rank == 0,
        is_multi_process = lambda: world > 1,
        sync_stop = lambda stop, save: (stop, save),
    )
    namespace = {
        "os": os,
        "json": json,
        "Path": Path,
        "contextlib": contextlib,
        "logger": logging.getLogger(__name__),
        "_parallel_launch": launch,
        "_bitsandbytes_allows_4bit": lambda: False,
    }
    exec(compile(ast.Module(body = fns, type_ignores = []), str(_TRAINER), "exec"), namespace)
    return SimpleNamespace(**{name: namespace.get(name) for name in _METHODS})


@pytest.fixture
def core_layout(monkeypatch):
    """Stand-ins for the Core predicates the export asks: which layout holds this model."""
    layout = {"fsdp2": False, "tp": False, "pp": False, "ep": False}
    utils = types.ModuleType("unsloth.models._utils")
    utils._is_unsloth_tensor_parallel = lambda _m: layout["tp"]
    utils._is_unsloth_pipeline_parallel = lambda _m: layout["pp"]
    utils._is_unsloth_expert_parallel = lambda _m: layout["ep"]
    fsdp2 = types.ModuleType("unsloth.models.fsdp2_save")
    fsdp2.fsdp2_units = lambda _m: ["unit"] if layout["fsdp2"] else []
    for name, module in (
        ("unsloth", types.ModuleType("unsloth")),
        ("unsloth.models", types.ModuleType("unsloth.models")),
        ("unsloth.models._utils", utils),
        ("unsloth.models.fsdp2_save", fsdp2),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return layout


def _gguf(path: Path) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(b"GGUF")
    return path


def _trainer(rank, world, out, base, save_pretrained_gguf):
    methods = _methods(rank, world)
    progress = []
    trainer = SimpleNamespace(
        should_stop = False,
        save_on_stop = False,
        gguf_file = str(base),
        gguf_lora_outtype = None,
        tokenizer = SimpleNamespace(save_pretrained = lambda _d: None),
        trainer = SimpleNamespace(save_model = lambda: None),
        model = SimpleNamespace(save_pretrained_gguf = save_pretrained_gguf),
        load_in_4bit = False,
        is_cpt = False,
        _early_stopping = None,
        _early_stopping_summary = lambda: "",
        _update_progress = lambda **k: progress.append(k),
        progress = progress,
    )
    for name in _METHODS:
        if getattr(methods, name) is not None:
            setattr(trainer, name, getattr(methods, name).__get__(trainer))
    return trainer


def _run_ranks(tmp_path, world, save_for_rank):
    base = _gguf(tmp_path / "base" / "Qwen3-0.6B-Q4_K_M.gguf")
    out = tmp_path / "run"
    out.mkdir()
    (out / "adapter_config.json").write_text(json.dumps({"r": 16}))
    trainers = [_trainer(r, world, out, base, save_for_rank(r, out)) for r in range(world)]
    threads = [threading.Thread(target = t._finalize_training, args = (str(out),)) for t in trainers]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not any(t.is_alive() for t in threads)
    return trainers, out


def _collective_save(world, calls):
    """save_pretrained_gguf as fsdp2_export_on_writer runs it: every rank enters the gather, rank 0 writes."""
    gather = threading.Barrier(world, timeout = 5)

    def factory(rank, out):
        def save(directory, *_a, **_k):
            calls.append(rank)
            gather.wait()  # a rank that never calls leaves the others here until the timeout
            path = Path(directory) / "Qwen3-0.6B-Q4_K_M-LoRA-F16.gguf"
            if rank == 0:
                path.write_bytes(b"GGUF")
            gather.wait()
            return str(path)

        return save

    return factory


def test_fsdp2_every_rank_joins_the_export_and_only_rank0_records_it(tmp_path, core_layout):
    core_layout["fsdp2"] = True
    calls = []
    trainers, out = _run_ranks(tmp_path, 2, _collective_save(2, calls))
    assert sorted(calls) == [0, 1]
    assert len(list(out.glob("*.gguf"))) == 1
    messages = [p.get("status_message") or "" for p in trainers[0].progress]
    assert not any("export failed" in m for m in messages), messages
    # Only the main rank reports progress about the export.
    assert not any("Exporting" in (p.get("status_message") or "") for p in trainers[1].progress)


@pytest.mark.parametrize("layout", ["tp", "pp"])
def test_model_parallel_every_rank_joins_the_export(tmp_path, core_layout, layout):
    core_layout[layout] = True
    calls = []
    _, out = _run_ranks(tmp_path, 2, _collective_save(2, calls))
    assert sorted(calls) == [0, 1]
    assert len(list(out.glob("*.gguf"))) == 1


def test_ddp_exports_on_the_main_rank_only(tmp_path, core_layout):
    calls = []

    def factory(rank, out):
        def save(directory, *_a, **_k):
            calls.append(rank)
            path = Path(directory) / "Qwen3-0.6B-Q4_K_M-LoRA-F16.gguf"
            path.write_bytes(b"GGUF")
            return str(path)

        return save

    _, out = _run_ranks(tmp_path, 2, factory)
    assert calls == [0]
    assert len(list(out.glob("*.gguf"))) == 1


def test_an_export_refused_on_every_rank_warns_and_returns(tmp_path, core_layout):
    core_layout["ep"] = True
    calls = []

    def factory(rank, out):
        def save(*_a, **_k):
            calls.append(rank)
            raise RuntimeError("`save_pretrained_gguf` does not support an expert parallel model")

        return save

    trainers, out = _run_ranks(tmp_path, 2, factory)
    assert sorted(calls) == [0, 1]
    assert any("export failed" in (p.get("status_message") or "") for p in trainers[0].progress)
    assert trainers[0].progress[-1].get("is_completed") is True
    assert not list(out.glob("*.gguf"))
