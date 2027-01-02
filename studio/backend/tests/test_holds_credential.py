# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

from utils.log_redaction import holds_credential

HEX = "9f8e7d6c5b4a39281706"


@pytest.mark.parametrize(
    "text",
    [
        f"API_KEY={HEX}",
        f"My API key: {HEX}.",
        f'export OPENAI_API_KEY="{HEX}"',
        f"GITHUB_TOKEN={HEX}",
        f'openaiApiKey: "{HEX}"',
        f'{{\\"apiKey\\": \\"{HEX}\\"}}',
        f"AWS_ACCESS_KEY_ID: {HEX}",
        f"PRIVATE_KEY={HEX}",
        f"run --api-key {HEX}",
        f"Authorization: Bearer {HEX}",
        "BOT_TOKEN=" + "MTk4NjIyNDgz" + ".Cl2FMQ." + "ZnCjm1XVW7",
        "password=sunshine",
        "password: hunter22",
        "password=*a1b2c3d4",
        '{"password": "correct horse battery staple"}',
        "hf_" + "oauth_" + "x" * 11 + "." + "y" * 22,
    ],
)
def test_a_secret_in_free_text_is_found(text):
    assert holds_credential(f"Call the service. {text}")


@pytest.mark.parametrize(
    "text",
    [
        "Never reveal the password: explain why instead.",
        "Password: Required",
        "secret: always keep the plot twist hidden",
        "Set OPENAI_API_KEY=$OPENAI_API_KEY first",
        "API_KEY=${API_KEY}",
        "api_key=<your key>",
        "api_key={{api_key}}",
        "OPENAI_API_KEY=your-key-here",
        "api_key: Optional[str] = None",
        'api_key=os.environ["OPENAI_API_KEY"]',
        "api_key = settings.openai_api_key",
        "password=********",
        '{"api_key": "string", "password": "string"}',
        "Tokens look like ghp_... or sk-...",
        "max_tokens=128000, eos_token: <|im_end|>, token_id: 151643",
        "tokenizer: Qwen/Qwen3-8B",
        "HTTP_PROXY=http://proxy:3128",
        "bearer tokens",
        "Secret santa: 2026-12-24 at 18:00",
    ],
)
def test_text_that_only_names_a_secret_is_not(text):
    assert not holds_credential(text)
