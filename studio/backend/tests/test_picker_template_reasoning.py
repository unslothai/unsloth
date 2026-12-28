# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio

import pytest

from hub.services.models import account_access
from picker.routes import templates

THINKING_TEMPLATE = (
    "{%- for message in messages %}{{ message.content }}{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{%- endif %}"
    "{%- endif %}"
)
PLAIN_TEMPLATE = "{%- for message in messages %}{{ message.content }}{%- endfor %}"


def _read(monkeypatch, template):
    monkeypatch.setattr(account_access, "require_model_access", lambda *a, **k: None)
    monkeypatch.setattr(templates, "read_default_chat_template", lambda *a, **k: template)
    return asyncio.run(
        templates.get_default_chat_template_route(
            model_name = "org/model",
            gguf_variant = None,
            hf_token = None,
            current_subject = "unsloth",
        )
    )


@pytest.mark.parametrize(
    ("template", "expected"),
    [(THINKING_TEMPLATE, True), (PLAIN_TEMPLATE, False), (None, None)],
)
def test_chat_template_route_reports_reasoning_support(monkeypatch, template, expected):
    assert _read(monkeypatch, template).supports_reasoning is expected
