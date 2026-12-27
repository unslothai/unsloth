# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""bf16 weights step one at a time with random rounding: data parallel rows of stages or tensor parallel groups still
average their gradients once per step."""

import pytest

from tests import pp_gloo_train as script

COUNT = """
import atexit
from unsloth.models import tp_native as tpn
averaged, real_average = [], tpn._dp_average
def counted_average(params, mesh):
    averaged.append(len(params))
    return real_average(params, mesh)
tpn._dp_average = counted_average
import unsloth.models.pp_env as ppe
ppe._dp_average = counted_average
atexit.register(lambda: print("AVERAGED", len(averaged), min(averaged), flush = True))
"""


@pytest.mark.parametrize("clip", [1.0, 0.0], ids = ["clip", "no_clip"])
@pytest.mark.parametrize("layout", ["pp=2,dp=2", "tp=2,dp=2"])
def test_replicas_average_once_per_step(layout, clip, tmp_path, monkeypatch):
    pytest.importorskip("trl")
    mark = "\ngrads, times = "
    assert script.RUN.count(mark) == 1
    monkeypatch.setattr(script, "RUN", script.RUN.replace(mark, COUNT + mark))
    path = str(tmp_path / "model")
    script.checkpoint("llama", path)
    kw = dict(trainer = "sft", dtype = "auto", full = True, env = dict(UNSLOTH_CPU_BF16 = "1"))
    args = dict(max_steps = 2, max_grad_norm = clip)
    ranks = script.train(str(tmp_path), "four", path, layout, 4, args = args, **kw)
    [one] = script.train(
        str(tmp_path), "one", path, args = dict(args, gradient_accumulation_steps = 2), **kw
    )
    for rank, res in enumerate(ranks):
        log = (tmp_path / f"four.{rank}.log").read_text()
        count, weights = map(int, log.split("AVERAGED ")[1].split()[:2])
        assert count == 2 and weights > 10, (rank, count, weights)
        assert res["loss"] == pytest.approx(one["loss"], abs = 5e-3)
