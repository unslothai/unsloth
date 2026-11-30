# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
from io import BytesIO

import pytest
from PIL import Image

from models.inference import ImageUrl


def _png_b64() -> str:
    buf = BytesIO()
    Image.new("RGB", (2, 2), (1, 2, 3)).save(buf, format = "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_a_bare_base64_image_becomes_a_data_url():
    payload = _png_b64()
    assert ImageUrl(url = payload).url == "data:image/png;base64," + payload


@pytest.mark.parametrize(
    "url",
    ["https://images.example/cat.png", "data:image/jpeg;base64,/9j/4AAQ", "cat.png", "short"],
)
def test_urls_and_data_urls_are_left_alone(url):
    assert ImageUrl(url = url).url == url
