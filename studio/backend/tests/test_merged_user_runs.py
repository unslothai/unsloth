# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from core.inference.chat_template_helpers import merged_user_runs


def test_back_to_back_user_turns_merge_with_images_in_order():
    turns = [
        {"role": "system", "content": [{"type": "text", "text": "sys"}]},
        {"role": "user", "content": [{"type": "image"}]},
        {"role": "user", "content": [{"type": "text", "text": "what is it?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "a cat"}]},
        {"role": "user", "content": "and this?"},
        {"role": "user", "content": [{"type": "image"}]},
    ]
    assert merged_user_runs(turns) == [
        turns[0],
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "what is it?"}]},
        turns[3],
        {"role": "user", "content": [{"type": "text", "text": "and this?"}, {"type": "image"}]},
    ]


def test_back_to_back_string_turns_stay_strings():
    merged = merged_user_runs([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])
    assert merged == [{"role": "user", "content": "a\n\nb"}]


def test_alternating_turns_are_untouched():
    turns = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert merged_user_runs(turns) == turns
