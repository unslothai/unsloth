# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A scheduled run in a character's chat sends the texts the browser sends there.

studio/frontend/tests/character-prompt-parity.test.ts holds buildCharacterPrompt to the same file.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.characters.prompt import ChatTurn, character_prompt

FIXTURE = Path(__file__).resolve().parents[2] / "frontend/tests/fixtures/character-prompts.json"
_CASES = json.loads(FIXTURE.read_text(encoding = "utf-8"))["cases"]


def _utc(ms):
    return datetime.fromtimestamp(ms / 1000, tz = timezone.utc)


@pytest.mark.parametrize("case", _CASES, ids = [case["name"] for case in _CASES])
def test_a_character_prompt_is_the_one_chat_builds(case):
    prompt = character_prompt(
        case["character"],
        [ChatTurn(turn["role"], turn["text"], turn.get("kind")) for turn in case["turns"]],
        user = case["persona"]["name"],
        about_user = case["persona"]["description"],
        scene = case["scene"],
        seed = case["seed"],
        started_at = _utc(case["startedAt"]),
        now = _utc(case["now"]),
        model = case["model"],
        language = case["language"],
        with_examples = case.get("examples") != "never",
    )

    turns = [prompt.text(index) if sent else None for index, sent in enumerate(prompt.sent)]
    assert {"system": prompt.system, "turns": turns, "stop": prompt.stop} == case["sent"]
