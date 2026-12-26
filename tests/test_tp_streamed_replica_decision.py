# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""generate streams the offloaded layers exactly when the whole model, brought back to the GPU, is refused."""

from types import SimpleNamespace

import pytest
import torch
from unsloth.models import layout_offload, tp_replica, tp_streamed_replica

GiB = 1 << 30


def _swapper(host, pool):
    return SimpleNamespace(
        indices = [0, 1],
        host_weights = lambda: [],
        can_extend = lambda: True,
        host_bytes = lambda: host,
        pool_bytes = lambda: pool,
    )


@pytest.mark.parametrize(
    "whole, largest, host",
    [(20.0, 0.1, 9.0), (5.2, 0.4, 1.3), (60.0, 2.0, 28.0), (1.5, 0.05, 0.6), (60.0, 0.2, 4.0)],
)
def test_streams_exactly_when_the_whole_model_is_refused(monkeypatch, whole, largest, host):
    sizes = [largest] + [(whole - largest) / 64] * 64
    items = [(int(s * GiB), []) for s in sizes]
    host, pool = int(host * GiB), int(host * GiB / 8)
    free = [0]
    monkeypatch.setattr(tp_replica, "_items", lambda root, select: items)
    monkeypatch.setattr(tp_replica, "_bytes", lambda p: p)
    monkeypatch.setattr(tp_replica, "_dist", lambda: None)
    monkeypatch.setattr(tp_replica, "_device", lambda root: torch.device("cpu"))
    monkeypatch.setattr(tp_replica, "_free_bytes", lambda device: (free[0], "free"))
    monkeypatch.setattr(layout_offload.StageHost, "_budget", staticmethod(lambda: None))

    def fits(now):
        free[0] = now + pool - host  # the layers are back on the GPU
        try:
            tp_replica._plan(None, "all", True, "generate", False)
        except RuntimeError:
            return False
        return True

    seen = set()
    for step in range(200):
        now = int((whole * 0.8 + step * whole / 200) * GiB)
        fit = fits(now)
        free[0] = now
        streams = tp_streamed_replica._wanted(None, _swapper(host, pool), torch.device("cpu"))
        assert streams is (not fit), (now / GiB, fit, streams)
        seen.add(fit)
    assert seen == {True, False}
