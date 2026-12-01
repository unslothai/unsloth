# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image-model .bin weights are never torch.load-ed on torch < 2.6 (CVE-2025-32434): not by the
memory planner's sizer, not by diffusers' own load_state_dict."""

from __future__ import annotations

import sys

import pytest
import torch


def _record_loads(monkeypatch):
    calls = []
    real = torch.load

    def load(*args, **kwargs):
        calls.append(args[0] if args else kwargs.get("f"))
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    return calls


@pytest.fixture
def bin_file(tmp_path):
    path = tmp_path / "diffusion_pytorch_model.bin"
    torch.save({"w": torch.zeros(4, 4)}, path)
    return path


@pytest.mark.parametrize("version", ["2.5.1+cu124", "2.4.0"])
def test_sizer_keeps_disk_size_on_old_torch(bin_file, monkeypatch, version):
    from core.inference.diffusion import DiffusionBackend

    calls = _record_loads(monkeypatch)
    monkeypatch.setattr(torch, "__version__", version)
    assert DiffusionBackend._bin_cast_bytes(bin_file, 2) is None
    assert calls == []


def test_sizer_still_prices_bin_on_current_torch(bin_file, monkeypatch):
    from core.inference.diffusion import DiffusionBackend

    calls = _record_loads(monkeypatch)
    monkeypatch.setattr(torch, "__version__", "2.6.0")
    assert DiffusionBackend._bin_cast_bytes(bin_file, 2) == 4 * 4 * 2
    assert calls


@pytest.fixture
def restore_diffusers():
    pytest.importorskip("diffusers")
    import diffusers.models.modeling_utils  # noqa: F401 - the usual importer

    saved = {
        name: mod.load_state_dict
        for name, mod in list(sys.modules.items())
        if name.startswith("diffusers") and hasattr(mod, "load_state_dict")
    }
    yield
    for name, fn in saved.items():
        setattr(sys.modules[name], "load_state_dict", fn)


def test_diffusers_load_refuses_bin_on_old_torch(bin_file, monkeypatch, restore_diffusers):
    from core.inference.diffusion_pickle_guard import install_diffusers_pickle_guard

    monkeypatch.setattr(torch, "__version__", "2.5.1")
    assert install_diffusers_pickle_guard() is True
    assert install_diffusers_pickle_guard() is True  # idempotent
    calls = _record_loads(monkeypatch)
    from diffusers.models import model_loading_utils, modeling_utils

    for loader in (model_loading_utils.load_state_dict, modeling_utils.load_state_dict):
        with pytest.raises(RuntimeError, match = "CVE-2025-32434"):
            loader(str(bin_file))
    assert calls == []


def test_diffusers_guard_is_a_no_op_on_current_torch(monkeypatch, restore_diffusers):
    from core.inference.diffusion_pickle_guard import install_diffusers_pickle_guard
    from diffusers.models import model_loading_utils

    before = model_loading_utils.load_state_dict
    monkeypatch.setattr(torch, "__version__", "2.6.0")
    assert install_diffusers_pickle_guard() is False
    assert model_loading_utils.load_state_dict is before
