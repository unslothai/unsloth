# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# Without bitsandbytes (MLX hosts, UNSLOTH_ZOO_DISABLE_GPU_INIT=1), unsloth_zoo's stub makes
# `from bitsandbytes.nn import Linear4bit` return an instance; isinstance on it raised TypeError.

import sys

import pytest
import torch

from unsloth import save as save_mod

stub = pytest.importorskip("unsloth_zoo.stubs.bitsandbytes_stub")


@pytest.fixture
def bnb_stub(monkeypatch):
    for name in [n for n in sys.modules if n == "bitsandbytes" or n.startswith("bitsandbytes.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    stub.inject_into_sys_modules()
    yield
    for name in [n for n in sys.modules if n == "bitsandbytes" or n.startswith("bitsandbytes.")]:
        sys.modules.pop(name, None)


def test_bare_params4bit_save_helpers_ignore_a_stubbed_bitsandbytes(bnb_stub):
    from bitsandbytes.nn import Linear4bit

    assert not isinstance(Linear4bit, type)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    state_dict = model.state_dict()
    assert save_mod._add_bare_params4bit_quant_state(model, state_dict) is state_dict
    with save_mod._save_bare_params4bit_quant_state(model):
        assert set(model.state_dict()) == set(state_dict)
