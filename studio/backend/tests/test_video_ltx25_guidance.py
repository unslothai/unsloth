# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Guidance <= 1 on a dev LTX-2.5 model runs no negative row: rows counted on a tiny real Diffusers pipeline through
VideoBackend (helpers of test_video_batch_ltx25)."""

from __future__ import annotations

from core.inference import video_ltx25, video_ltx25_fused_guidance
from core.inference.video_ltx2 import ltx2_dev_guidance_kwargs
from test_video_batch_ltx25 import _backend

_SHAPE = dict(prompt = "rain on a tin roof", width = 64, height = 64, num_frames = 9, fps = 24, seed = 17)


def test_dev_guidance_one_runs_no_negative_row(monkeypatch):
    backend = _backend(monkeypatch, [])
    pipe = backend._state.pipe
    pipe._unsloth_ltx25_dev = True
    video_ltx25.prepare_scheduler(pipe, dev = True)
    rows: list = []
    pipe.transformer.register_forward_pre_hook(
        lambda _module, _args, kwargs: rows.append(int(kwargs["hidden_states"].shape[0])),
        with_kwargs = True,
    )
    keyed: list = []
    decide = video_ltx25_fused_guidance.decide
    monkeypatch.setattr(
        video_ltx25_fused_guidance,
        "decide",
        lambda state, **kw: keyed.append(kw["guidance"]) or decide(state, **kw),
    )
    # Per step: the text pass, then the STG and the modality pass.
    for guidance, text_rows, audio_cfg in ((3.0, 2, 7.0), (1.0, 1, 1.0), (0.0, 1, 1.0)):
        rows.clear()
        backend.generate(**_SHAPE, steps = 2, guidance = guidance, negative_prompt = "muffled")
        assert rows == [text_rows, 1, 1] * 2, guidance
        assert pipe.audio_guidance_scale == audio_cfg
    # A speed verdict stored at Guidance 1 timed the extra row, so it is not read any more.
    assert keyed == [3.0, None, None]


def test_older_diffusers_and_guided_dev_calls_are_unchanged():
    assert ltx2_dev_guidance_kwargs({"guidance_scale": None}, 1.0) == {}
    for guidance in (None, 1.5, 4.0):
        assert ltx2_dev_guidance_kwargs({"audio_guidance_scale": None}, guidance) == {}
