# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 registers ``mode_blocks`` {image, image_cond} before ``txt_mode_blocks`` and ``single_transformer_blocks``, so
a streamed load kept the five reference-only ``image_cond`` blocks resident ahead of blocks every text-to-image step
runs (tester R12, Klein at 8 GB). Their groups now go resident last."""

from __future__ import annotations

import pathlib
import types

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

import core.inference.diffusion_memory as dm


class _Flux3Like(nn.Module):
    def __init__(self):
        super().__init__()
        self.x_embedder = nn.Linear(2, 2)
        self.mode_blocks = nn.ModuleDict(
            {
                "image": nn.ModuleList([nn.Linear(2, 2) for _ in range(2)]),
                "image_cond": nn.ModuleList([nn.Linear(2, 2) for _ in range(2)]),
            }
        )
        self.txt_mode_blocks = nn.ModuleList([nn.Linear(2, 2) for _ in range(2)])
        self.single_transformer_blocks = nn.ModuleList([nn.Linear(2, 2) for _ in range(3)])


def _groups(model):
    blocks = [
        *model.mode_blocks["image"],
        *model.mode_blocks["image_cond"],
        *model.txt_mode_blocks,
        *model.single_transformer_blocks,
    ]
    return [types.SimpleNamespace(modules = [b]) for b in blocks]


def test_reference_only_groups_sort_last(monkeypatch):
    monkeypatch.delenv(dm.COND_BLOCKS_LAST_ENV, raising = False)
    model = _Flux3Like()
    test = dm._cond_only_group_test(model)
    assert test is not None
    groups = _groups(model)
    flags = [test(g) for g in groups]
    assert flags == [False, False, True, True, False, False, False, False, False]
    ordered = [g for g in groups if not test(g)] + [g for g in groups if test(g)]
    assert [id(g.modules[0]) for g in ordered[-2:]] == [
        id(m) for m in model.mode_blocks["image_cond"]
    ]


def test_switch_and_absent_blocks_keep_registration_order(monkeypatch):
    monkeypatch.setenv(dm.COND_BLOCKS_LAST_ENV, "0")
    assert dm._cond_only_group_test(_Flux3Like()) is None
    monkeypatch.delenv(dm.COND_BLOCKS_LAST_ENV, raising = False)
    assert dm._cond_only_group_test(nn.Sequential(nn.Linear(2, 2))) is None


def test_both_denoiser_residency_sites_pass_the_predicate():
    src = pathlib.Path(dm.__file__).read_text(encoding = "utf-8")
    assert src.count("last = _cond_only_group_test(module)") == 2
