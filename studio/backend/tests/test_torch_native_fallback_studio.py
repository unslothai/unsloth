# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "native, applied", [(True, True), (True, False), (False, False)], ids = ["2.14", "2.15", "2.11"]
)
def test_studio_processes_without_unsloth_install_cores_bmm_fallback(monkeypatch, native, applied):
    """torch 2.13 / 2.14 send torch.bmm to Triton; `import unsloth` repairs that, these processes never import it."""
    import importlib.util
    import types

    from core import _linux_cc
    from utils import torch_native_fallback as studio

    root = _BACKEND.parents[1] / "unsloth"
    spec = types.SimpleNamespace(submodule_search_locations = [str(root)])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    monkeypatch.delitem(sys.modules, "_unsloth_torch_native", raising = False)
    monkeypatch.setitem(sys.modules, "torch._native", types.ModuleType("torch._native"))
    if not native:
        monkeypatch.delitem(sys.modules, "torch._native")
    calls, compiler = [], []
    monkeypatch.setattr(
        _linux_cc,
        "ensure_linux_c_compiler",
        lambda log, warn, download: compiler.append((log, warn, download)),
    )
    real = importlib.util.module_from_spec

    def loaded(module_spec):
        module = real(module_spec)
        run = module_spec.loader.exec_module

        def execute(target):
            run(target)
            target.fix_torch_native_triton_fallback = lambda log: calls.append(log) or applied

        monkeypatch.setattr(module_spec.loader, "exec_module", execute, raising = False)
        return module

    monkeypatch.setattr(importlib.util, "module_from_spec", loaded)
    assert studio.install("log") is applied and calls == ["log"]
    assert compiler == [("log", False, False)] * native, "an installed ziglang, but no download"
    if native and sys.platform.startswith("linux"):
        driver = sys.modules["_unsloth_torch_native"]._DRIVER
        assert driver["ready"] is False, "standard kernels, without a warning"
        studio.triton_works_now()
        assert driver["ready"] is True
    assert studio.install("log") is False, "once per process"
    monkeypatch.delitem(sys.modules, "_unsloth_torch_native")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert studio.install() is False
    for rel in (
        "utils/torch_warmup.py",
        "core/inference/video_ltx25_te_worker.py",
        "core/inference/stt_transformers_worker.py",
        "core/training/diffusion_lora_trainer.py",
        "core/training/diffusion_ddp.py",
        "core/rag/embeddings.py",
        "core/systemone/laya_runtime.py",
    ):
        source = (_BACKEND / rel).read_text(encoding = "utf-8")
        assert "from utils.torch_native_fallback import install" in source, rel
