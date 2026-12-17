# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The block compile options keep eager's bf16 / fp16 casts between fused ops, so the no-grad graph (a
DPO / KTO reference, GRPO old-policy and reference logps) rounds like the grad graph;
UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS=0 drops them."""

import importlib.util
import os
import sys

import pytest
import torch

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "models",
    "_block_compile.py",
)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _supported():
    import torch._inductor.config as inductor_config
    return hasattr(inductor_config, "emulate_precision_casts")


@pytest.mark.skipif(not _supported(), reason = "torch without emulate_precision_casts")
def test_block_options_keep_eager_casts(monkeypatch):
    monkeypatch.delenv("UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS", raising = False)
    assert _load("_ublock_casts_on")._COMPILE_OPTIONS.get("emulate_precision_casts") is True


def test_block_options_casts_opt_out(monkeypatch):
    monkeypatch.setenv("UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS", "0")
    assert "emulate_precision_casts" not in _load("_ublock_casts_off")._COMPILE_OPTIONS
