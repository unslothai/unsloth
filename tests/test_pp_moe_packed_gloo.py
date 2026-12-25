# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Packed and padding-free rows of mixture-of-experts models over two pipeline stages with Unsloth's
checkpointing: losses, every gradient and the weights equal one process. CPU gloo."""

import pytest
from tests.pp_gloo_train import MOE, checkpoint, same_training, train

ROWS = {
    "padding_free": dict(padding_free = True, packing = False, per_device_train_batch_size = 12),
    "packing": dict(packing = True, per_device_train_batch_size = 2, max_length = 48),
}


@pytest.mark.parametrize("family", MOE)
def test_packed_moe_rows_match_one_process(family, tmp_path):
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    for mode, aux in (("padding_free", 0.5), ("packing", 0.0)):
        args = dict(ROWS[mode], router_aux_loss_coef = aux)
        kw = dict(trainer = "sft", gc = "unsloth", args = args, rows = 80)
        [one] = train(str(tmp_path), f"one{mode}", path, **kw)
        if not any("position_ids" in s for s in one["seen"]):
            pytest.skip(
                "this transformers' model does not keep packed documents apart: Unsloth pads"
            )
        two = train(str(tmp_path), f"two{mode}", path, "pp=2", 2, **kw)
        for res in two:
            assert res["fold"]["packed"] >= 1, res["fold"]
        same_training(two, one)
