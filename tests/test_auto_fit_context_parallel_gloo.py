# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The in-backward optimizer (optimizers/auto_fit.py) under context parallelism asked for in the config alone:
SFTConfig(context_parallel_size = 2) with native FSDP2 (UNSLOTH_FSDP2=1) and no UNSLOTH_CP_SIZE. auto_fit refuses
context parallelism (its calibration pass runs the class's training_step, below the CP wrapper, on the whole
sequence); the config-only request must be refused too, so the run trains like one process."""

import multiprocessing
import os

if os.environ.get("UNSLOTH_TEST_RANKS_ON_GPU") != "1" and (
    multiprocessing.parent_process() is not None
    or getattr(multiprocessing.current_process(), "_inheriting", False)
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402

import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_parallel_cp_compose_gloo import SEQ, _close, _ref, _spawn  # noqa: E402


@pytest.mark.parametrize("ga", [1, 2], ids = ["ga1", "ga2"])
def test_auto_fit_in_backward_is_refused_under_config_cp_with_native_fsdp2(ga):
    ref = _ref(2, mode = "full", ga = ga, fp32 = True)
    env = {"UNSLOTH_FSDP2": "1", "UNSLOTH_AUTO_FIT_OPTIMIZER": "in_backward"}
    for rank, res in enumerate(_spawn("train", 2, env, bs = 2, cp = 2, mode = "full", ga = ga, fp32 = True)):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["native_fsdp2"] and res["cp_group"] == [0, 1]
        assert res["seen_lengths"] == [SEQ // 2], res["seen_lengths"]
        assert not res["in_backward"], (rank, res["auto_fit_tier"])
        _close(res, ref, what = ("auto_fit cp2", ga, rank), state_atol = 1e-5)
