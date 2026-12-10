# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Expected strings: transformers apply_chat_template renders from Qwen/Qwen3-4B-Instruct-2507
(tokenizer_config.json at cdbee75f17), hard coded for offline runs."""

import ast
import os

import pytest
from jinja2 import Environment


CHAT_TEMPLATES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "chat_templates.py",
)


def _extract_template(name):
    tree = ast.parse(open(CHAT_TEMPLATES_PATH, encoding = "utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"Could not extract {name} from chat_templates.py")


ENVIRONMENTS = {
    "transformers": dict(trim_blocks = True, lstrip_blocks = True),
    "plain": dict(),
}

CASES = {
    "reasoning_content": (
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "A1", "reasoning_content": "r1"},
        ],
        "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>\n",
    ),
    "think_in_content": (
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "<think>\nr1\n</think>\n\nA1"},
            {"role": "user", "content": "b"},
            {"role": "assistant", "content": "A2"},
        ],
        "<|im_start|>user\na<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nr1\n</think>\n\nA1<|im_end|>\n"
        "<|im_start|>user\nb<|im_end|>\n"
        "<|im_start|>assistant\nA2<|im_end|>\n",
    ),
}


@pytest.mark.parametrize("env_name", sorted(ENVIRONMENTS))
@pytest.mark.parametrize("case", sorted(CASES))
def test_qwen3_instruct_matches_official_render(case, env_name):
    messages, expected = CASES[case]
    tmpl = Environment(**ENVIRONMENTS[env_name]).from_string(
        _extract_template("qwen3_instruct_template")
    )
    assert tmpl.render(messages = messages, add_generation_prompt = False) == expected
    assert (
        tmpl.render(messages = messages, add_generation_prompt = True)
        == expected + "<|im_start|>assistant\n"
    )


def test_qwen3_instruct_equals_trl_copy_of_official():
    # TRL matches templates by exact string; equality also lets stock TRL pick its 2507 training template.
    trl_utils = pytest.importorskip("trl.chat_template_utils")
    official = getattr(trl_utils, "qwen3_instruct_2507_chat_template", None)
    if official is None:
        pytest.skip("this TRL has no qwen3_instruct_2507_chat_template")
    assert _extract_template("qwen3_instruct_template") == official
