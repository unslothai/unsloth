# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A failed denoiser capture must end in a clean eager state: the render that asked for it runs eager and returns the
eager result, later calls and device syncs work, and a later capture still records. Needs CUDA."""

from __future__ import annotations

import threading

import pytest
import torch

import core.inference.diffusion_cuda_graph as cg


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA graph capture needs a CUDA device")


class _Denoiser(torch.nn.Module):
    """``fault`` runs only while recording: what breaks the capture, and how."""

    def __init__(self, fault: str = "") -> None:
        super().__init__()
        torch.manual_seed(0)
        self.lin = torch.nn.Linear(16, 16)
        self.fault = fault

    def forward(
        self,
        x,
        return_dict = True,
    ):
        y = self.lin(x)
        if self.fault and torch.cuda.is_current_stream_capturing():
            if self.fault == "other_thread_sync":
                # What the cast-cache writer's device read did beside the first render's recording on sm120.
                seen: list = []

                def sync():
                    try:
                        torch.cuda.synchronize()
                    except (
                        RuntimeError
                    ) as exc:  # the sync itself is refused; the recording is invalidated
                        seen.append(exc)

                worker = threading.Thread(target = sync)
                worker.start()
                worker.join()
            elif self.fault == "left_open":
                # The recording raises with another stream current: capture_end refuses to end it ("Capture must
                # end on the same stream it began on"), so its stream would stay capturing.
                torch.cuda.set_stream(torch.cuda.Stream())
                raise RuntimeError("injected failure inside the recording")
        return (y,) if return_dict is False else y


@pytest.fixture
def fresh(monkeypatch):
    _cuda()
    monkeypatch.setattr(cg, "_FAILED_GRAPHS", [], raising = False)
    monkeypatch.setattr(cg, "_POOL_BOX", [None])
    main = torch.cuda.current_stream()
    yield
    torch.cuda.set_stream(main)


@pytest.mark.parametrize("fault", ["other_thread_sync", "left_open"])
def test_a_failed_capture_falls_back_to_a_working_eager_state(fresh, fault):
    x = torch.randn(4, 16, device = "cuda")
    bad = _Denoiser(fault).cuda()
    handle = cg.GraphedForward(bad).install().enable()
    try:
        with torch.inference_mode():
            out = bad(x, return_dict = False)[0]  # records, fails, runs eager
            assert handle.poisoned and handle.stats["captures"] == 0, handle.stats
            assert torch.equal(out, bad.lin(x))
            again = bad(x, return_dict = False)[0]
            assert torch.equal(again, bad.lin(x))
        torch.cuda.synchronize()
        assert not torch.cuda.is_current_stream_capturing()
        # The card still records: a later capture of a healthy module works and replays exactly.
        good = _Denoiser().cuda()
        ok = cg.GraphedForward(good).install().enable()
        try:
            with torch.inference_mode():
                good(x, return_dict = False)
                assert ok.stats["captures"] == 1 and not ok.poisoned, ok.capture_error
                assert torch.equal(good(x, return_dict = False)[0], good.lin(x))
        finally:
            ok.uninstall()
    finally:
        handle.uninstall()
