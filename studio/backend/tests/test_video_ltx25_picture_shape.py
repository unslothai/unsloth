# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A start picture LTX-2.5 cannot take a size from is refused at once, not after its turn in the queue."""

from __future__ import annotations

import base64
import io
import types

import pytest
from PIL import Image

import routes.video as video_routes
from core.inference.video_families import detect_video_family
from test_openai_videos_route import backend, client  # noqa: F401

PAGE = "/api/inference/video/generate"


def _picture(width: int, height: int) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (40, 120, 200)).save(buf, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def busy(client, backend, monkeypatch):
    """LTX-2.5 is loaded and renders another clip."""
    import core.inference.video as video_module

    monkeypatch.setattr(video_module, "assert_first_frame_pipeline_available", lambda *_a: None)
    backend.gate.clear()
    job = client.post("/v1/videos", json = {"prompt": "running"}).json()
    assert job["status"] in ("queued", "in_progress")
    backend._state = types.SimpleNamespace(
        family = detect_video_family("Lightricks/LTX-2.5-Diffusers"),
        h3_task = None,
        engine = "diffusers",
        repo_id = "Lightricks/LTX-2.5-Diffusers",
    )
    yield client
    backend.gate.set()


@pytest.mark.parametrize("size", [(922, 4096), (2400, 400)])
def test_a_shape_outside_the_range_is_refused_before_the_queue(busy, size):
    before = [entry.id for entry in video_routes._ordered_queue()]
    answer = busy.post(PAGE, json = {"prompt": "walk", "first_frame": _picture(*size)})
    assert answer.status_code == 400, answer.json()
    assert "1:4 to 4:1" in answer.json()["detail"]
    assert [entry.id for entry in video_routes._ordered_queue()] == before


def test_a_picked_size_and_a_normal_picture_are_queued(busy):
    picked = busy.post(
        PAGE,
        json = {
            "prompt": "walk",
            "first_frame": _picture(922, 4096),
            "width": 704,
            "height": 1280,
        },
    )
    assert picked.status_code == 200, picked.json()
    queued = {entry.id: entry for entry in video_routes._ordered_queue()}
    assert queued[picked.json()["video_id"]].size == "704x1280"
    normal = busy.post(PAGE, json = {"prompt": "walk", "first_frame": _picture(900, 1600)})
    assert normal.status_code == 200, normal.json()


def test_an_unreadable_picture_is_refused_before_the_queue(busy):
    before = [entry.id for entry in video_routes._ordered_queue()]
    broken = "data:image/png;base64," + base64.b64encode(b"not a picture").decode()
    answer = busy.post(
        PAGE, json = {"prompt": "walk", "first_frame": broken, "width": 704, "height": 1280}
    )
    assert answer.status_code == 400, answer.json()
    assert [entry.id for entry in video_routes._ordered_queue()] == before
