# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A mixture-of-experts LoRA / QLoRA run that leaves everything at its default (offloaded gradient checkpointing,
compiled blocks) over two GPUs (UNSLOTH_PARALLEL=pp=2) against the same run on one GPU. NCCL, fp32, tiny checkpoints."""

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
@pytest.mark.parametrize("family", FAMILIES)
def test_pp2_moe_default_run_matches_one_gpu(family, case, tmp_path):
    four = CASES[case].get("four", 0)
    # Not compiled: older torch, and a 4-bit Qwen3-MoE without bf16 (loaded in forced float32, on one GPU too).
    bf16 = torch.cuda.is_bf16_supported(including_emulation = False)
    compiles = BLOCKS and (bf16 or not (four and family == "qwen3_moe"))
    path = str(tmp_path / "model")
    _checkpoint(family, path)
    for aux in (True, False) if family == "qwen3_moe" else (True,):
        [one] = _train(str(tmp_path), f"one{int(aux)}", 1, path, CASES[case], aux, gpus = "0")
        two = _train(str(tmp_path), f"two{int(aux)}", 2, path, CASES[case], aux, gpus = "0,1")
        # Qwen3-MoE on 2x RTX 3090 (bf16), worst tensor of the first / a later step: gradients 6e-3 / 4.3e-2, loss 2.4e-3.
        # One GPU with against without compiled layers: 1.4e-2 / 3.0e-2, 1.0e-3. Rounding grows with each update.
        for res in two:
            assert res["memory"] == "unsloth_offload", res["memory"]  # the default stays on
            if compiles:
                assert res["compiled"] == "block", res["compiled"]
                [blocks] = res["blocks"].values()
                [alone] = one["blocks"].values()
                if alone[
                    "fallback"
                ]:  # a layer that does not compile on one GPU either trains without it on both
                    assert blocks["fallback"] == 2, (alone, blocks)
                else:
                    assert blocks["compiled"] == 2 and not blocks["fallback"], blocks
                    assert not blocks["recompile_limit"] + blocks["compile_error"], blocks
            assert (res["packed"] > 0) == bool(four)
            assert res["loss"] == pytest.approx(one["loss"], abs = 5e-3)
        for step, want in one["grads"].items():
            limit = 3e-2 if step == 0 else 6e-2
            _close({**two[0]["grads"][step], **two[1]["grads"][step]}, want, limit)
        _close({**two[0]["weights"], **two[1]["weights"]}, one["weights"], 5e-3)
