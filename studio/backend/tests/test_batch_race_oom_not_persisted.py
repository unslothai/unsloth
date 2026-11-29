# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A race verdict that is a capacity failure (out of memory) is never persisted, in both races:

- ``diffusion_batch_race.run_race`` (request sharing) and ``diffusion_minimax_h3_image_batch_race.run_race`` (the
  H3-Image batched forward) report the failed size but do not store it, so one transient OOM (a foreign process
  holding VRAM for a moment) cannot keep Auto off that size until someone races again;
- a genuine losing measurement is still stored, and so is a win.

CPU only: the generate callables are fakes and the store is a dict."""

from __future__ import annotations

import sys
import types
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.inference import diffusion_batch_race as race  # noqa: E402

_OOM = "CUDA out of memory. Tried to allocate 2.00 GiB"


def _fake_images(seeds):
    import numpy as np
    from PIL import Image
    return [Image.fromarray(np.full((4, 4, 3), int(s) % 251, dtype = "uint8")) for s in seeds]


# ------------------------------------------------------------------ request-sharing race


def _shared_generate(per_row_s, oom_rows = None):
    clock = {"t": 0.0}

    def generate(**kw):
        prompts = kw.get("prompts") or [kw.get("prompt")]
        rows = len(prompts)
        if oom_rows is not None and rows == oom_rows:
            raise RuntimeError(_OOM)
        clock["t"] += 1.0 if rows == 1 else per_row_s * rows
        return {"images": _fake_images(kw.get("seeds") or [kw.get("seed", 0)] * rows)}

    return generate, clock


def _store_into(monkeypatch, stored):
    def record(
        state,
        w,
        h,
        guidance,
        size,
        verdict,
        steps = None,
    ):
        stored[int(size)] = dict(verdict)
        return True

    monkeypatch.setattr(race, "record", record)


def test_request_race_does_not_persist_an_out_of_memory_size(monkeypatch):
    stored: dict = {}
    _store_into(monkeypatch, stored)
    generate, clock = _shared_generate(0.4, oom_rows = 4)
    report = race.run_race(
        generate,
        types.SimpleNamespace(cuda_graphs = ()),
        idle = lambda: True,
        width = 512,
        height = 512,
        sizes = (2, 4),
        repeats = 3,
        accuracy = False,
        clock = lambda: clock["t"],
    )
    four = report["sizes"]["4"]
    assert "out of memory" in four["failed"] and four["promoted"] is False
    assert four["persisted"] is False
    assert 4 not in stored, "an OOM verdict was persisted"
    assert stored[2]["promoted"] is True  # the race goes on and the measured size is stored


def test_request_race_still_persists_a_genuine_loss(monkeypatch):
    stored: dict = {}
    _store_into(monkeypatch, stored)
    generate, clock = _shared_generate(1.2)  # batched is slower than serial
    report = race.run_race(
        generate,
        types.SimpleNamespace(cuda_graphs = ()),
        idle = lambda: True,
        width = 512,
        height = 512,
        sizes = (2,),
        repeats = 3,
        accuracy = False,
        clock = lambda: clock["t"],
    )
    assert report["sizes"]["2"]["promoted"] is False and "failed" not in report["sizes"]["2"]
    assert stored[2]["promoted"] is False


# ------------------------------------------------------------------ H3-Image batched-forward race


def _h3_generate(
    h3_batch,
    pipe,
    clock,
    on_s,
    oom_on = False,
):
    def generate(*, prompt, seeds, batch_size, width, height, steps, guidance, live_preview):
        on = h3_batch.batched_mode() == h3_batch.MODE_ON
        if on and oom_on:
            raise RuntimeError(_OOM)
        pipe._unsloth_h3_last_stats = {"batched": [len(seeds)]} if on else {}
        clock["t"] += on_s if on else 1.0
        return {"images": _fake_images(seeds)}

    return generate


def _h3_race(monkeypatch, on_s, oom_on):
    from core.inference import diffusion_minimax_h3_image_batch_race as h3r

    stored: dict = {}

    def record(state, w, h, s, k, verdict):
        stored[int(k)] = dict(verdict)
        return True

    monkeypatch.setattr(h3r, "record", record)
    pipe = types.SimpleNamespace()
    state = types.SimpleNamespace(pipe = pipe, cuda_graphs = ())
    clock = {"t": 0.0}
    report = h3r.run_race(
        _h3_generate(h3r.h3_batch, pipe, clock, on_s, oom_on = oom_on),
        state,
        idle = lambda: True,
        width = 256,
        height = 256,
        steps = 4,
        sizes = (2,),
        repeats = 3,
        clock = lambda: clock["t"],
    )
    return report, stored


def test_h3_race_does_not_persist_an_out_of_memory_size(monkeypatch):
    report, stored = _h3_race(monkeypatch, 0.5, oom_on = True)
    v = report["sizes"]["2"]
    assert "out of memory" in v["failed"] and not v["serves"]
    assert v["persisted"] is False
    assert 2 not in stored, "an OOM verdict was persisted"


def test_h3_race_still_persists_a_genuine_loss_and_a_win(monkeypatch):
    report, stored = _h3_race(monkeypatch, 1.2, oom_on = False)
    assert report["sizes"]["2"]["promoted"] is False and "failed" not in report["sizes"]["2"]
    assert stored[2]["promoted"] is False and stored[2]["engaged"] is True
    report, stored = _h3_race(monkeypatch, 0.5, oom_on = False)
    assert report["sizes"]["2"]["serves"] and stored[2]["promoted"] is True
