# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""generate_video's first_frame through the real MCP tool, the real route and the real engine's checks."""

from __future__ import annotations

import base64

import pytest

pytest.importorskip("fastmcp")

import routes.video as video_routes  # noqa: E402
from core.inference.video_families import detect_video_family  # noqa: E402

from .mcp_harness import run_tool  # noqa: E402
from .test_openai_videos_controls import _WAV  # noqa: E402
from .test_openai_videos_route import (  # noqa: E402,F401 -- fixtures are found by name
    _create,
    _healthy_diffusers,
    _reference_image_bytes,
    _wait_terminal,
    backend,
    client,
)

H3 = "MiniMaxAI/MiniMax-H3"


def _picture(size = (240, 420)) -> dict:
    data = base64.b64encode(_reference_image_bytes("PNG", size)).decode()
    return {"data_url": f"data:image/png;base64,{data}"}


def _load(
    backend,
    repo,
    task = None,
):
    backend._state.family = detect_video_family(repo)
    backend._state.h3_task = task
    backend._state.repo_id = repo


def _ask(monkeypatch, client, backend, **args):
    """("refused", sentence), or what the engine was given: ("ran", first, last, subjects, canvas)."""
    backend.last_generate_kwargs = {}
    result, _ = run_tool(monkeypatch, client.app, "generate_video", {"prompt": "a cat", **args})
    if result["isError"]:
        return "refused", result["content"][0]["text"]
    _wait_terminal(client, result["structuredContent"]["id"])
    got = backend.last_generate_kwargs["_resolved_inputs"]
    subjects = len(got.references.images) if got.references else 0
    return (
        "ran",
        got.first_frame is not None,
        got.last_frame is not None,
        subjects,
        (
            got.width,
            got.height,
        ),
    )


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("extra", [{}, {"size": "1344x768"}], ids = ["no size", "size"])
def test_a_start_picture_is_refused_where_it_would_become_a_subject(
    monkeypatch, client, backend, queued, extra
):
    _load(backend, H3, "ref2va")
    if queued:
        backend.loading = (H3,)
    outcome, text = _ask(monkeypatch, client, backend, first_frame = _picture(), **extra)
    # The Video page's own answer.
    assert outcome == "refused" and "to generate from a first or last frame" in text
    assert not backend.last_generate_kwargs and not video_routes._VIDEO_QUEUE


def test_a_start_picture_starts_the_clip_where_the_model_takes_one(monkeypatch, client, backend):
    for repo, task in ((H3, "fl2va"), ("Lightricks/LTX-2", None)):
        _load(backend, repo, task)
        ran, first, last, subjects, (width, height) = _ask(
            monkeypatch, client, backend, first_frame = _picture()
        )
        assert (ran, first, last, subjects) == ("ran", True, False, 0)
        assert width < height


def test_a_subject_picture_still_works_where_references_do(monkeypatch, client, backend):
    _load(backend, H3, "ref2va")
    outcome = _ask(monkeypatch, client, backend, reference_images = [_picture()])
    assert outcome[:4] == ("ran", False, False, 1)
    sound = {"data_base64": base64.b64encode(_WAV).decode(), "filename": "a.wav"}
    outcome, text = _ask(
        monkeypatch, client, backend, first_frame = _picture(), reference_audios = [sound]
    )
    assert outcome == "refused" and "add reference_images" in text


def test_an_api_callers_input_reference_keeps_its_meaning(client, backend):
    _load(backend, H3, "ref2va")
    picture = {"input_reference": ("a.png", _reference_image_bytes("PNG"), "image/png")}
    response = _create(client, {"prompt": "x"}, picture)
    assert response.status_code == 200, response.json()
    _wait_terminal(client, response.json()["id"])
    assert len(backend.last_generate_kwargs["_resolved_inputs"].references.images) == 1
    response = _create(client, {"prompt": "x", "input_reference_is_first_frame": "true"}, picture)
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "input_reference"
