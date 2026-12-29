# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL 0.18.2 to 0.24.0 GRPO refuses a prompt ending on a tool result."""

import textwrap
import types

import pytest


# The render call of trl 0.18.2 to 0.23.1, then of 0.24.0.
_SOURCES = {
    "0.23.1": """\
    def render(self, inputs):
        prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]
        return prompts_text
""",
    "0.24.0": """\
    def render(self, inputs):
        prompts = [x["prompt"] for x in inputs]
        prompts_text = [
            maybe_apply_chat_template({"prompt": prompt}, self.processing_class)["prompt"] for prompt in prompts
        ]
        return prompts_text
""",
}


class _Tokenizer:
    chat_template = "{{ reasoning_effort }}"

    def apply_chat_template(
        self,
        messages,
        tools = None,
        tokenize = True,
        add_generation_prompt = False,
        continue_final_message = False,
        **kwargs,
    ):
        assert tokenize is False
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        text += "".join(f"[{k}={v}]" for k, v in kwargs.items())
        return text + "<assistant>" * add_generation_prompt


def _is_conversational(example):
    return isinstance(example["prompt"], list)


def _trl_0_23_1_render(
    example,
    tokenizer,
    tools = None,
    **template_kwargs,
):
    """The role check of trl 0.23.1 apply_chat_template; newer TRL lacks it."""
    if not _is_conversational(example):
        return example
    last_role = example["prompt"][-1]["role"]
    if last_role not in ("user", "assistant"):
        raise ValueError(f"Invalid role in the last message: {last_role}")
    prompt = tokenizer.apply_chat_template(
        example["prompt"],
        tools = tools,
        continue_final_message = last_role == "assistant",
        tokenize = False,
        add_generation_prompt = last_role == "user",
        **template_kwargs,
    )
    return {"prompt": prompt}


def _render(version, inputs, **trainer):
    from unsloth.models.rl_replacements import grpo_trainer_fix_maybe_apply_chat_template

    source = _SOURCES[version]
    patched = grpo_trainer_fix_maybe_apply_chat_template("render", source)
    assert patched != source, "the rewrite no longer matches this TRL"
    namespace = {
        "is_conversational": _is_conversational,
        "maybe_apply_chat_template": _trl_0_23_1_render,
    }
    exec(compile(textwrap.dedent(patched), "<trl>", "exec"), namespace)
    return namespace["render"](
        types.SimpleNamespace(processing_class = _Tokenizer(), **trainer), inputs
    )


def _chat(*turns):
    return [{"role": role, "content": content} for role, content in turns]


_CALL = (("user", "17*23?"), ("assistant", "Let me compute."))


@pytest.mark.parametrize("version", _SOURCES)
def test_a_prompt_ending_on_a_tool_result_asks_for_the_reply(version):
    rows = [
        {"prompt": _chat(*_CALL, ("tool", "391"))},
        {"prompt": _chat(*_CALL, ("tool", "391"), ("tool", "4"))},
        {"prompt": _chat(("user", "hi"))},
    ]
    assert _render(version, rows) == [
        "<user>17*23?<assistant>Let me compute.<tool>391<assistant>",
        "<user>17*23?<assistant>Let me compute.<tool>391<tool>4<assistant>",
        "<user>hi<assistant>",
    ]


@pytest.mark.parametrize("version", _SOURCES)
def test_other_prompts_still_go_through_trl(version):
    rows = [
        {"prompt": _chat(*_CALL, ("user", "So?"))},
        {"prompt": _chat(*_CALL)},
        {"prompt": "plain text"},
        {"prompt": ""},
    ]
    assert _render(version, rows) == [
        "<user>17*23?<assistant>Let me compute.<user>So?<assistant>",
        "<user>17*23?<assistant>Let me compute.",
        "plain text",
        "",
    ]
    with pytest.raises(ValueError, match = "Invalid role in the last message: system"):
        _render(version, [{"prompt": _chat(("system", "Be brief."))}])


def test_template_columns_reach_a_prompt_ending_on_a_tool_result():
    row = {"prompt": _chat(*_CALL, ("tool", "391")), "reasoning_effort": "low"}
    assert _render("0.23.1", [row]) == [
        "<user>17*23?<assistant>Let me compute.<tool>391[reasoning_effort=low]<assistant>"
    ]


def test_the_row_options_win_over_a_plain_column():
    row = {"prompt": _chat(("user", "hi")), "reasoning_effort": "high"}
    asked = _render("0.23.1", [row], _unsloth_batch_chat_kwargs = [{"reasoning_effort": "low"}])
    assert asked == ["<user>hi[reasoning_effort=low]<assistant>"]
