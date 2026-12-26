# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Erase and Remove BG end with a step in the page: until then the model's raw picture must neither show nor be lost."""

from __future__ import annotations

import asyncio
import os
import sys
import time

import httpx
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from PIL import Image

from core.inference import image_gallery as gallery
from core.inference import image_sources
from test_diffusion_routes import client  # noqa: F401  (fixture)
from test_hosted_images import _b64, _png, page  # noqa: F401  (fixture)
from test_remote_unsloth_images import _generate, studios  # noqa: F401  (fixture)

KEY = "m1abc2de-0123456789"


@pytest.fixture
def shelf(monkeypatch, tmp_path):
    monkeypatch.setattr(gallery, "gallery_dir", lambda: tmp_path)
    clock = [1_000_000.0]
    monkeypatch.setattr(gallery.time, "time", lambda: clock[0])

    def save(**over):
        meta = dict(prompt = "a fox", width = 8, height = 8, steps = 1, guidance = 1.0, seed = 0)
        return gallery.save(
            Image.new("RGB", (8, 8), "green"), {**meta, "created_at": clock[0], **over}
        )

    return save, clock


def _ids(**kwargs):
    return [record["id"] for record in gallery.list_images(**kwargs)]


def test_the_raw_picture_is_listed_nowhere_while_its_page_works_on_it(shelf):
    save, _clock = shelf
    original = save()
    raw = save(unfinished = KEY, sources = {"init": {"id": original["id"]}})
    assert _ids() == [original["id"]] and _ids(archived = True) == []
    assert [r["id"] for r in gallery.versions(original["id"])] == [original["id"]]
    # Its own page still reaches it, by id and by key.
    assert raw["id"] in [r["id"] for r in gallery.versions(raw["id"])]
    assert [r["id"] for r in gallery.unfinished(KEY)] == [raw["id"]]
    assert gallery.owned_image_path(raw["id"]) is not None
    assert gallery.unfinished("someone-elses") == []


def test_a_page_that_is_gone_leaves_a_marked_picture(shelf):
    save, clock = shelf
    raw = save(unfinished = KEY)
    clock[0] += gallery.UNFINISHED_HIDDEN_S
    (listed,) = gallery.list_images()
    assert (listed["id"], listed["unfinished"]) == (raw["id"], KEY)
    assert gallery.delete(raw["id"]) and _ids() == [] and gallery.unfinished(KEY) == []


def test_clearing_the_gallery_leaves_the_page_its_picture(shelf):
    save, clock = shelf
    save()
    raw = save(unfinished = KEY)
    assert gallery.clear() == 1 and gallery.owned_image_path(raw["id"]) is not None
    clock[0] += gallery.UNFINISHED_HIDDEN_S
    assert gallery.clear() == 1 and gallery.owned_image_path(raw["id"]) is None


def test_a_clock_set_back_and_an_older_gallery_hide_nothing(shelf):
    save, clock = shelf
    old, raw = save(), save(unfinished = KEY)
    clock[0] -= 3600
    assert set(_ids()) == {old["id"], raw["id"]}
    assert "unfinished" not in next(r for r in gallery.list_images() if r["id"] == old["id"])


def test_each_account_finds_only_its_own(shelf, monkeypatch, tmp_path):
    save, _clock = shelf
    save(unfinished = KEY)
    (tmp_path / "other").mkdir()
    monkeypatch.setattr(gallery, "gallery_dir", lambda: tmp_path / "other")
    assert gallery.unfinished(KEY) == []


def test_a_local_order_carries_the_mark_and_only_when_asked(client):  # noqa: F811
    client.post("/api/inference/images/load", json = {"model_path": "unsloth/Z-Image-Turbo-GGUF"})
    url = "/api/inference/images/generate"
    (made,) = client.post(url, json = {"prompt": "a", "unfinished": KEY}).json()["images"]
    assert made["unfinished"] == KEY
    assert client.post(url, json = {"prompt": "a"}).json()["images"][0]["unfinished"] is None
    assert client.post(url, json = {"prompt": "a", "unfinished": "../x"}).status_code == 422


def test_a_paid_picture_is_kept_and_found_again(page):  # noqa: F811
    page.connect(lambda _request: httpx.Response(200, json = {"data": [{"b64_json": _b64(_png())}]}))
    source = _b64(_png())
    (made,) = asyncio.run(page.draw("openai", workflow = "edit", init_image = source, unfinished = KEY))
    assert made.unfinished == KEY and gallery.list_images() == []
    (found,) = asyncio.run(page.routes.list_gallery_images(unfinished = KEY)).images
    assert found.id == made.id and found.sources["init"]
    assert image_sources.path_for(page.folder, found.sources["init"]["key"]).is_file()


def test_another_computer_is_not_told(studios):  # noqa: F811
    (made,) = _generate(studios, unfinished = KEY).json()["images"]
    assert made["unfinished"] == KEY
    assert not any(b"unfinished" in request.content for request in studios.sent)


def test_the_library_says_so(shelf):
    from core import library

    save, clock = shelf
    save()
    save(unfinished = KEY)
    assert [item.get("unfinished") for item in library._image_items()] == [None]
    clock[0] += gallery.UNFINISHED_HIDDEN_S
    assert sorted(item.get("unfinished", False) for item in library._image_items()) == [False, True]
