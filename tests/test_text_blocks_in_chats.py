# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Chat rows whose content is a list of text blocks, [{"type": "text", "text": ...}]: Llama 3 trained on the printed Python
list, Qwen's own Qwen3 template on empty turns, and most other templates stopped."""

import copy

import pytest

pytest.importorskip("transformers")
tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

LOOP = "{%- for m in messages %}{{- m.role[0] + ':' }}BODY{{- '|' }}{%- endfor %}"
STRINGS_ONLY = {
    "qwen3": "{%- if m.content is string %}{{- m.content }}{%- endif %}",
    "llama 3": "{{- m.content | trim }}",
    "qwen2.5": "{{- '' + m.content }}",
}
NATIVE = (
    "{%- if m.content is string %}{{- m.content }}{%- else %}{%- for b in m.content %}"
    "{{- '[' + b.type + ' ' + (b.text or '') + ']' }}{%- endfor %}{%- endif %}"
)


def _tokenizer(body):
    core = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token = "<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = core, unk_token = "<unk>")
    tokenizer.chat_template = LOOP.replace("BODY", body)
    return tokenizer_utils._apply_post_load_tokenizer_fixes(tokenizer)


def _turn(
    role,
    *texts,
    key = "text",
    **fields,
):
    return {"role": role, "content": [{"type": "text", key: text, **fields} for text in texts]}


def _render(body, row):
    before = copy.deepcopy(row)
    text = _tokenizer(body).apply_chat_template(row, tokenize = False)
    assert row == before, "the caller's rows are not changed"
    return text


@pytest.mark.parametrize("body", STRINGS_ONLY.values(), ids = STRINGS_ONLY)
def test_a_template_that_reads_strings_gets_strings(body):
    # Datasets fills the keys of other blocks with None.
    row = [_turn("system", "S"), _turn("user", "Q", "more", image = None), _turn("assistant", "A")]
    assert _render(body, row) == "s:S|u:Q\nmore|a:A|"
    assert _render(body, row[:2]) == "s:S|u:Q\nmore|"
    row = [_turn("user", "Q", " more", key = "value"), {"role": "assistant", "content": "A"}]
    assert _render(body, row) == "u:Q more|a:A|"


def test_a_template_that_reads_the_list_keeps_it():
    assert _render(NATIVE, [_turn("user", "Q", "more")]) == "u:[text Q][text more]|"
    assert _render(NATIVE, [_turn("user", "Q", key = "value")]) == "u:[text Q]|"


def test_each_role_is_looked_at():
    body = "{%- if m.role == 'system' %}{{- m.content }}{%- else %}" + NATIVE + "{%- endif %}"
    assert _render(body, [_turn("system", "S"), _turn("user", "Q")]) == "s:S|u:[text Q]|"


def test_calls_and_chats_with_tools_are_looked_at_on_their_own():
    # Llama 3.2 Vision reads lists, but not in the message that it writes the tools into. Kimi K2 not in calls.
    body = "{%- if tools or m.tool_calls %}{{- m.content }}{%- else %}" + NATIVE + "{%- endif %}"
    call = {"type": "function", "function": {"name": "f", "arguments": {}}}
    row = [_turn("user", "Q"), {**_turn("assistant", "A"), "tool_calls": [call]}]
    assert _render(body, row) == "u:[text Q]|a:A|"
    tools = [{"type": "function", "function": {"name": "f", "description": "D", "parameters": {}}}]
    text = _tokenizer(body).apply_chat_template(row, tools = tools, tokenize = False)
    assert text == "u:Q|a:A|"


def test_an_empty_text_is_text():
    assert (
        _render(
            STRINGS_ONLY["qwen2.5"],
            [_turn("user", "Q", key = "value"), _turn("assistant", "", key = "value")],
        )
        == "u:Q|a:|"
    )


def test_a_chat_with_a_picture_stays_as_it_is():
    picture = _turn("user", "Q")
    picture["content"].append({"type": "image"})
    assert _render(NATIVE, [picture, _turn("assistant", "A")]) == "u:[text Q][image ]|a:[text A]|"
    assert _render(STRINGS_ONLY["qwen3"], [picture, _turn("assistant", "A")]) == "u:|a:|"


def test_rows_prepared_with_lost_text_are_prepared_again():
    both = NATIVE.replace("b.text or ''", "b.text or b.value")
    bodies = {**STRINGS_ONLY, "loses value": NATIVE, "reads both": both}
    marked = {name for name, b in bodies.items() if "_unsloth_text_blocks" in vars(_tokenizer(b))}
    # Qwen2.5 stopped, so there is nothing to prepare again.
    assert marked == {"qwen3", "llama 3", "loses value"}


def test_the_mark_changes_the_key_of_cached_rows():
    from datasets.fingerprint import Hasher

    marked = _tokenizer(NATIVE)
    before = copy.deepcopy(marked)
    del before._unsloth_text_blocks
    assert Hasher.hash(marked) != Hasher.hash(before)
    assert Hasher.hash(marked) == Hasher.hash(_tokenizer(NATIVE))
