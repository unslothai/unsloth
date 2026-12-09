# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import io
import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.inference import worker


def _backend(size, key = "processor"):
    processor = types.SimpleNamespace(image_processor = types.SimpleNamespace(size = size))
    model = types.SimpleNamespace(config = types.SimpleNamespace(architectures = ["X"]))
    return types.SimpleNamespace(
        active_model_name = "m", models = {"m": {"model": model, key: processor}}
    )


def _size_dict(**fields):
    # transformers 5 SizeDict: attribute access, no dict.get.
    return types.SimpleNamespace(**fields)


@pytest.mark.parametrize(
    ("size", "side"),
    [
        ({"height": 896, "width": 896}, 896),  # Gemma 3
        ({"longest_edge": 1024}, 1024),  # Pixtral
        (_size_dict(longest_edge = 1540), 1540),  # Mistral Small 3.1, transformers 5
        ({"longest_edge": 4096}, 2048),
        ({"longest_edge": 16777216, "shortest_edge": 65536}, 800),  # Qwen3-VL pixel budget
        (_size_dict(longest_edge = 12845056, shortest_edge = 3136), 800),  # Qwen2.5-VL
        ({"height": 560, "width": 560}, 800),  # Mllama tiles past 560
        ({"shortest_edge": 336}, 800),  # LLaVA
        (None, 800),
    ],
)
def test_active_image_side_follows_the_processor_and_never_lowers(size, side):
    assert worker._active_image_side(_backend(size)) == side


def test_vision_processor_stored_as_tokenizer_is_read():
    assert worker._active_image_side(_backend({"longest_edge": 1024}, key = "tokenizer")) == 1024


def test_no_active_model_keeps_the_chat_cap():
    assert (
        worker._active_image_side(types.SimpleNamespace(models = {}, active_model_name = None)) == 800
    )


def test_worker_resizes_request_images_to_the_native_side():
    Image = pytest.importorskip("PIL.Image")
    buffer = io.BytesIO()
    Image.new("RGB", (3000, 2000), "white").save(buffer, "PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()

    images = worker._decoded_images(_backend({"longest_edge": 1540}), [encoded])
    assert images[0].size == (1540, 1026)
    images = worker._decoded_images(_backend({"height": 560, "width": 560}), [encoded])
    assert images[0].size == (800, 533)
