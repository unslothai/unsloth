# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
from tests.pp_gloo_train import (
    MOE,
    checkpoint,
    moe_layer_modes,
    ran_compiled,
    same_logs,
    same_training,
    train,
)


@pytest.mark.parametrize(
    "trainer,family",
    [("kto", "qwen3_moe"), *(("dpo", f) for f in MOE)],
)
def test_pp2_moe_router_loss_of_preference_trainers_matches_one_process(trainer, family, tmp_path):
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    for aux in (0.5, 0.0):
        kw = dict(trainer = trainer, args = dict(router_aux_loss_coef = aux))
        [one] = train(str(tmp_path), f"one{aux}", path, **kw)
        for on in moe_layer_modes():
            two = train(str(tmp_path), f"two{aux}{on}", path, "pp=2", 2, compile = on, **kw)
            ran_compiled(two, on)
            same_training(two, one)
            same_logs(two, one)


def test_pp2_padding_free_moe_dpo_matches_one_process(tmp_path):
    pytest.importorskip("trl")
    checkpoint("qwen3_moe", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = "dpo", args = dict(padding_free = True, router_aux_loss_coef = 0.5))
    [one] = train(str(tmp_path), "one", path, **kw)
    for on in moe_layer_modes():
        two = train(str(tmp_path), f"two{on}", path, "pp=2", 2, compile = on, **kw)
        ran_compiled(two, on)
        assert [res["padding_free"] for res in two] == [one["padding_free"]] * 2
        same_training(two, one)
    if not one["padding_free"]:
        pytest.skip(
            reason = "one process turns padding_free off with this TRL too: only padded rows compared"
        )


@pytest.mark.parametrize("trainer", ["sft", "dpo"])
@pytest.mark.parametrize("family", MOE)
def test_pp4_moe_with_checkpointing_matches_one_process(family, trainer, tmp_path):
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = trainer, gc = True, args = dict(router_aux_loss_coef = 0.5))
    [one] = train(str(tmp_path), "one", path, **kw)
    for on in moe_layer_modes():
        four = train(str(tmp_path), f"four{on}", path, "pp=4", 4, compile = on, **kw)
        ran_compiled(four, on)
        same_training(four, one)
