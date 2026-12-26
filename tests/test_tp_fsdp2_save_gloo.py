# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""model.save_pretrained after training on tensor parallel x native FSDP2 (gloo CPU ranks) writes the adapter of one
process, also for fused layers, whose tensor parallel shards hold a part of each of their halves."""

import pytest
import torch
from safetensors.torch import load_file

from tests.test_cp_tp_rl_gloo import _run

pytestmark = pytest.mark.timeout(900)


@pytest.mark.parametrize("arch", ["Qwen3Moe", "Phi3"])
def test_saved_adapter_matches_one_process(tmp_path, arch):
    _run(tmp_path, "sft", 4, arch, 1, None, save = True)
    results = _run(tmp_path, "sft", 2, arch, 4, "dp=2,tp=2,fsdp=1", save = True)
    assert all(result["is_tp"] for result in results)
    want, got = (load_file(tmp_path / f"adapter_{n}" / "adapter_model.safetensors") for n in (1, 4))
    assert want.keys() == got.keys() and want
    for key, value in want.items():
        assert value.abs().max() > 0, key
        torch.testing.assert_close(
            got[key], value, rtol = 1e-3, atol = 1e-5, msg = lambda why, key = key: f"{key}: {why}"
        )
