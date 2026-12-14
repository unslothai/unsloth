# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth eval --backend hf` never imports unsloth, so it must install the torch < 2.6
adapter_model.bin refusal on PEFT's torch_load itself (CVE-2025-32434)."""

from __future__ import annotations

import json
import sys
import types

import pytest

from unsloth_cli.tests.test_eval import _run, env  # noqa: F401  (fixture)


def _fake_peft(monkeypatch):
    loads = []
    mod = types.ModuleType("peft.utils.save_and_load")
    mod.torch_load = lambda f, *a, **k: loads.append(f) or {}
    peft = types.ModuleType("peft")
    utils = types.ModuleType("peft.utils")
    peft.utils, utils.save_and_load = utils, mod
    for name, m in (("peft", peft), ("peft.utils", utils), ("peft.utils.save_and_load", mod)):
        monkeypatch.setitem(sys.modules, name, m)
    return mod, loads


def _adapter(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"})
    )
    return adapter


@pytest.mark.parametrize("version, refused", [("2.5.1+cu124", True), ("2.6.0", False)])
def test_hf_backend_adapter_bin_refused_on_old_torch(env, tmp_path, monkeypatch, version, refused):
    import torch

    monkeypatch.setattr(torch, "__version__", version, raising = False)
    mod, loads = _fake_peft(monkeypatch)
    result = _run(
        str(_adapter(tmp_path)), "--tasks", "gsm8k", "--backend", "hf", "-o", str(tmp_path / "o")
    )
    assert result.exit_code == 0, result.output
    assert env["model_args"]["peft"].endswith("adapter")
    if refused:
        with pytest.raises(RuntimeError, match = "CVE-2025-32434"):
            mod.torch_load(str(tmp_path / "adapter" / "adapter_model.bin"))
        assert loads == []
    else:
        mod.torch_load("adapter_model.bin")
        assert loads == ["adapter_model.bin"]


def test_hf_backend_guard_is_idempotent_and_skips_plain_models(env, tmp_path, monkeypatch):
    import torch
    import unsloth_cli.commands.eval as evalmod

    monkeypatch.setattr(torch, "__version__", "2.5.1", raising = False)
    mod, _ = _fake_peft(monkeypatch)
    original = mod.torch_load
    # A plain model (no adapter) leaves PEFT alone; transformers guards pytorch_model.bin itself.
    result = _run("org/plain", "--tasks", "gsm8k", "--backend", "hf", "-o", str(tmp_path / "o"))
    assert result.exit_code == 0, result.output
    assert mod.torch_load is original
    evalmod._guard_peft_bin_on_old_torch()
    guarded = mod.torch_load
    evalmod._guard_peft_bin_on_old_torch()
    assert mod.torch_load is guarded is not original
