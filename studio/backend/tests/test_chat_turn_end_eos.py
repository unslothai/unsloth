# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stop at the turn end: a bare document eos like Qwen3.5's <|endoftext|> runs past it and loops."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.inference.chat_eos import (  # noqa: E402
    chat_eos_repair,
    merge_chat_eos_ids,
    post_tool_suppress_ids,
    resolve_chat_turn_end_eos_ids,
    resolve_chat_turn_end_eos_ids_using,
)


class _FakeTokenizer:
    def __init__(
        self,
        eos_id,
        chat_template = "",
        token_ids = None,
        unk_token_id = None,
    ):
        self.eos_token_id = eos_id
        self.chat_template = chat_template
        self.unk_token_id = unk_token_id
        self._ids = dict(token_ids or {})

    def convert_tokens_to_ids(self, tok):
        return self._ids.get(tok, self.unk_token_id)


_CHATML = "{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>{% endfor %}"


def test_qwen35_adds_im_end_from_template():
    tok = _FakeTokenizer(248044, chat_template = _CHATML, token_ids = {"<|im_end|>": 248046})
    assert resolve_chat_turn_end_eos_ids(tok) == [248044, 248046]


def test_marker_in_vocab_but_not_in_template_is_ignored():
    tok = _FakeTokenizer(248044, chat_template = "{{ messages }}", token_ids = {"<|im_end|>": 248046})
    assert resolve_chat_turn_end_eos_ids(tok) == [248044]


def test_harmony_template_is_left_untouched():
    # gpt-oss/harmony: <|end|> is a channel delimiter, not the turn end.
    harmony = "<|start|>assistant<|channel|>analysis<|message|>...<|end|>"
    tok = _FakeTokenizer(200002, chat_template = harmony, token_ids = {"<|end|>": 200007})
    assert resolve_chat_turn_end_eos_ids(tok) == [200002]


def test_llama3_eot_id_from_template():
    tok = _FakeTokenizer(128001, chat_template = "...<|eot_id|>...", token_ids = {"<|eot_id|>": 128009})
    assert resolve_chat_turn_end_eos_ids(tok) == [128001, 128009]


def test_gemma4_turn_marker_from_template():
    tok = _FakeTokenizer(
        1, chat_template = "...<start_of_turn>...<turn|>...", token_ids = {"<turn|>": 106}
    )
    assert resolve_chat_turn_end_eos_ids(tok) == [1, 106]


def test_resolve_using_reads_markers_from_template_but_ids_from_generation_tokenizer():
    # Marker strings from the mapped template, ids from the original (map_eos_token=True).
    template_tok = _FakeTokenizer(2, chat_template = _CHATML, token_ids = {"<|im_end|>": 2})
    id_tok = _FakeTokenizer(2, chat_template = "", token_ids = {"<|im_end|>": 7})
    assert resolve_chat_turn_end_eos_ids_using(template_tok, id_tok) == [2, 7]
    assert resolve_chat_turn_end_eos_ids_using(template_tok, template_tok) == [2]


def test_list_eos_preserved():
    tok = _FakeTokenizer([1, 2], chat_template = _CHATML, token_ids = {"<|im_end|>": 2})
    assert resolve_chat_turn_end_eos_ids(tok) == [1, 2]


def test_missing_marker_maps_to_unk_and_is_skipped():
    tok = _FakeTokenizer(7, chat_template = _CHATML, token_ids = {}, unk_token_id = 0)
    assert resolve_chat_turn_end_eos_ids(tok) == [7]


def test_starling_barred_end_of_turn_from_template():
    starling = "GPT4 Correct Assistant: hi<|end_of_turn|>"
    tok = _FakeTokenizer(2, chat_template = starling, token_ids = {"<|end_of_turn|>": 32000})
    assert resolve_chat_turn_end_eos_ids(tok) == [2, 32000]


def test_dict_chat_template_scans_all_variants():
    # chat_template may be a {name: template} dict; scan every variant.
    tmpl = {"default": "{{ messages }}", "tool_use": _CHATML}
    tok = _FakeTokenizer(2, chat_template = tmpl, token_ids = {"<|im_end|>": 5})
    assert resolve_chat_turn_end_eos_ids(tok) == [2, 5]


def test_list_of_dicts_chat_template_scans_all_variants():
    tmpl = [{"name": "default", "template": _CHATML}]
    tok = _FakeTokenizer(2, chat_template = tmpl, token_ids = {"<|im_end|>": 5})
    assert resolve_chat_turn_end_eos_ids(tok) == [2, 5]


def test_dict_harmony_template_left_untouched():
    tmpl = {"default": "<|start|>assistant<|channel|>analysis<|message|>...<|end|>"}
    tok = _FakeTokenizer(200002, chat_template = tmpl, token_ids = {"<|end|>": 200007})
    assert resolve_chat_turn_end_eos_ids(tok) == [200002]


def test_repair_adds_missing_turn_end():
    assert chat_eos_repair(248044, [248044, 248046]) == [248044, 248046]


def test_repair_from_missing_generation_config_eos():
    assert chat_eos_repair(None, [248046]) == [248046]


def test_repair_noop_when_already_covered():
    assert chat_eos_repair([248046, 248044], [248046]) is None


def test_repair_noop_when_no_turn_end_ids():
    assert chat_eos_repair(248044, []) is None


def test_merge_keeps_checkpoint_stops():
    # Gemma 4: the template names <turn|> (106) but not the tool handoff (50).
    assert merge_chat_eos_ids([1, 106, 50], [106]) == [1, 50, 106]


def test_merge_without_checkpoint_stops_keeps_turn_end_ids():
    assert merge_chat_eos_ids(None, [248044, 248046]) == [248044, 248046]


def test_merge_accepts_a_single_checkpoint_stop():
    assert merge_chat_eos_ids(2, [7]) == [2, 7]


_GEMMA4_TOK = _FakeTokenizer(106, token_ids = {"<|tool_response>": 50}, unk_token_id = 3)
_GEMMA4_RESULT = (
    "<|turn>model\n<|tool_call>call:f{}<tool_call|><|tool_response>response:f{}<tool_response|>"
)


def test_post_tool_prompt_suppresses_the_handoff_stop():
    assert post_tool_suppress_ids(_GEMMA4_TOK, _GEMMA4_RESULT, [1, 50, 106]) == [50]


def test_handoff_stop_stays_available_everywhere_else():
    for prompt in (
        "<|turn>user\nhi<turn|>\n<|turn>model\n",
        "<|turn>model\n<|tool_call>call:f{}<tool_call|>",  # a continued reply ending in a complete call
        "<|turn>model\n<|channel>thought\n",
        _GEMMA4_RESULT + "The answer",
        _GEMMA4_RESULT + "<|channel>thought\n",
        "<tool_response|><turn|>\n<|turn>model\n",
        "",
        None,
    ):
        assert post_tool_suppress_ids(_GEMMA4_TOK, prompt, [1, 50, 106]) == []


def test_handoff_suppression_needs_the_handoff_to_be_a_stop():
    assert post_tool_suppress_ids(_GEMMA4_TOK, _GEMMA4_RESULT, [106]) == []
    unknown = _FakeTokenizer(2, unk_token_id = 3)
    assert post_tool_suppress_ids(unknown, _GEMMA4_RESULT, [2, 7]) == []


def test_handoff_suppression_never_blocks_eos_through_a_shared_unk_id():
    # The marker is absent, so the lookup returns unk, which is also the eos here.
    tok = _FakeTokenizer(2, unk_token_id = 2)
    assert post_tool_suppress_ids(tok, _GEMMA4_RESULT, [2]) == []
