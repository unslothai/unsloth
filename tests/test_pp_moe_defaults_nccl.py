# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.


import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_moe_checkpoint_gloo import CASES, FAMILIES, _checkpoint, _close, _train  # noqa: E402

BLOCKS = tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 13)
needs_two_gpus = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason = "two pipeline stages over NCCL need two CUDA GPUs",
)


@needs_two_gpus
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("family", ("qwen3", *FAMILIES))
def test_pp2_moe_default_run_matches_one_gpu(family, case, tmp_path):
    """qwen3: a dense model takes the same compiled path. The first micro-batch has no padding, the next ones do: with
    the default offloaded checkpointing its recompute once got their mask (CheckpointError)."""
    four = CASES[case].get("four", 0)
    bf16 = torch.cuda.is_bf16_supported(including_emulation = False)
    compiles = BLOCKS and (bf16 or not (four and family == "qwen3_moe"))
    path = str(tmp_path / "model")
    _checkpoint(family, path)
    first = {"TEST_LONGEST_FIRST": "1"}
    for aux in (True, False) if family == "qwen3_moe" else (family != "qwen3",):
        [one] = _train(
            str(tmp_path), f"one{int(aux)}", 1, path, CASES[case], aux, gpus = "0", **first
        )
        two = _train(
            str(tmp_path), f"two{int(aux)}", 2, path, CASES[case], aux, gpus = "0,1", **first
        )
        # Gradients at the first step only, at identical weights: rounding grew to 4.3% after three updates.
        for res in two:
            assert res["memory"] == "unsloth_offload", res["memory"]  # the default stays on
            if compiles:
                assert res["compiled"] == "block", res["compiled"]
                [blocks] = res["blocks"].values()
                # A dense model trains eagerly on one card here: the run is too short to win its compile back.
                if any(alone["fallback"] for alone in one["blocks"].values()):
                    assert blocks["fallback"] == 2, (one["blocks"], blocks)
                else:
                    assert blocks["compiled"] == 2 and not blocks["fallback"], blocks
                    assert not blocks["recompile_limit"] + blocks["compile_error"], blocks
            assert (res["packed"] > 0) == (bool(four) and family != "qwen3")
            assert res["loss"] == pytest.approx(one["loss"], abs = 5e-3)
        _close({**two[0]["grads"][0], **two[1]["grads"][0]}, one["grads"][0], 3e-2)
        _close({**two[0]["weights"], **two[1]["weights"]}, one["weights"], 5e-3)
