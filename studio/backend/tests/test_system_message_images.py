# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
from io import BytesIO

import pydantic
import pytest
from PIL import Image

from models.inference import AnthropicMessagesRequest, ChatCompletionRequest


def _png_b64() -> str:
    buf = BytesIO()
    Image.new("RGB", (2, 2), (1, 2, 3)).save(buf, format = "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.parametrize("role", ["system", "developer"])
def test_an_image_on_a_system_turn_is_refused(role):
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _png_b64()}}
    with pytest.raises(pydantic.ValidationError, match = "send the image in a user message"):
        ChatCompletionRequest(
            messages = [
                {"role": role, "content": [{"type": "text", "text": "ref"}, image]},
                {"role": "user", "content": "what is it?"},
            ]
        )
    ChatCompletionRequest(messages = [{"role": "user", "content": [image]}])


@pytest.mark.parametrize("kind", ["image", "document"])
def test_an_anthropic_system_media_block_is_refused(kind):
    block = {
        "type": kind,
        "source": {"type": "base64", "media_type": "image/png", "data": _png_b64()},
    }
    with pytest.raises(pydantic.ValidationError, match = 'not valid in "system"'):
        AnthropicMessagesRequest(
            model = "m",
            max_tokens = 8,
            system = [{"type": "text", "text": "be brief"}, block],
            messages = [{"role": "user", "content": "hi"}],
        )
