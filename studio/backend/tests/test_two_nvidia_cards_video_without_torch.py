# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Two NVIDIA cards, no PyTorch and no pick: the Video page's load reaches the engine on the card of the Images page."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("av")

import routes.video as routes
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import sd_cpp_backend, video as v
from utils.api_errors import install_api_error_handlers

from .test_two_nvidia_cards_ranked_without_torch import LARGE, SMALL, pc  # noqa: F401
from .test_video_sd_cpp_native import (  # noqa: F401
    H3,
    WAN5B,
    _no_torch,
    _wait,
    engine,
    h3_on,
    served,
)


@pytest.fixture
def load(served, monkeypatch):  # noqa: F811
    monkeypatch.setattr(v, "get_video_backend", lambda: served.backend)
    app = FastAPI()
    install_api_error_handlers(app)
    app.include_router(routes.router)
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)

    def post(pick, **body):
        r = client.post(
            "/video/load", json = {"model_path": pick[0], "gguf_filename": pick[1], **body}
        )
        assert r.status_code == 200, r.text
        _wait(lambda: served.backend._loading is None or served.backend._loading.error)
        return served.backend.status()

    served.load = post
    return post


@pytest.fixture
def two_cards(pc, monkeypatch):  # noqa: F811
    def made_up(rows):
        pc(*rows, torch = False)
        listing = "\n".join(f"CUDA{i}\t{card[0]}" for i, (card, _used) in enumerate(rows))
        monkeypatch.setattr(sd_cpp_backend, "sd_cpp_device_listing", lambda _b: listing)
        return [{"vendor": "nvidia", "name": c[0], "memory_total_gb": c[1]} for c, _used in rows]

    return made_up


CARDS = [
    (((SMALL, 0.4), (LARGE, 0.6)), "CUDA1"),
    (((LARGE, 0.6), (SMALL, 0.4)), "CUDA0"),
    (((SMALL, 0.4), (LARGE, 22.0)), "CUDA0"),  # another program fills the faster one
    (((SMALL, 11.0), (SMALL, 0.4)), "CUDA1"),
]


@pytest.mark.parametrize("rows, card", CARDS)
def test_wan_goes_to_the_better_card(two_cards, load, served, rows, card):  # noqa: F811
    two_cards(rows)
    status = load(WAN5B)
    assert status["loaded"] and served.backend._state.pipe.device_name == card
    # A card picked on the page stays the one used.
    assert load(WAN5B, gpu_ids = [0])["loaded"]
    assert served.backend._state.pipe.device_name == "CUDA0"


@pytest.mark.parametrize("rows, card", CARDS)
def test_minimax_h3_goes_to_the_better_card(two_cards, load, h3_on, served, rows, card):  # noqa: F811
    inventory = two_cards(rows)
    assert h3_on("linux", *inventory)[0] == "cuda"
    pipe = served.backend._state.pipe
    assert f"diffusion={card}" in " ".join(pipe.offload_flags)
