# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The cached decode step projects only the target tokens, from a contiguous input, and hands the blocks a contiguous
input. A Linear on a strided batch takes another GEMM path, which rounds differently under block offload."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from core.inference import diffusion_qwenimage21 as q

torch = pytest.importorskip("torch")
qmod = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_diffusion_qwenimage21 import _inputs, _model, _render  # noqa: E402


@pytest.fixture(autouse = True)
def _stock_after(monkeypatch):
    monkeypatch.delenv(q.FAST_STEP_ENV, raising = False)
    q.uninstall()
    yield
    q.uninstall()


@pytest.mark.parametrize(
    "case",
    [
        {"batch": 2, "pad": 3},
        {"cond": (4, 4)},
        {"batch": 2, "cond": (4, 8), "target": (6, 4), "pad": 2},
    ],
)
def test_decode_step_projects_only_target_tokens_into_a_contiguous_block_input(case, monkeypatch):
    monkeypatch.setenv(q.ROW_LAYOUT_ENV, "0")
    m = _model()
    inp = _inputs(**case)
    ref = _render(m, inp)
    target = inp["latents"].shape[1]
    seen = {"img_in": [], "img_in_contiguous": [], "block0": []}
    hooks = [
        m.img_in.register_forward_hook(lambda mod, a, out: seen["img_in"].append(a[0].shape[1])),
        m.img_in.register_forward_hook(
            lambda mod, a, out: seen["img_in_contiguous"].append(a[0].is_contiguous())
        ),
        m.transformer_blocks[0].register_forward_pre_hook(
            lambda mod, a, kw: seen["block0"].append(kw["hidden_states"].is_contiguous()),
            with_kwargs = True,
        ),
    ]
    assert q.install()
    got = _render(m, _inputs(**case))
    for h in hooks:
        h.remove()
    for a, b in zip(ref, got):
        assert torch.equal(a, b)
    # step 0 prefills over every image token; each later step decodes the target only
    assert seen["img_in"][1:] == [target] * (len(ref) - 1)
    assert all(seen["img_in_contiguous"])
    assert all(seen["block0"][1:])
