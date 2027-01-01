# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL 0.18.2 to 0.25.1 refuse a DPO/ORPO/CPO/KTO/BCO prompt that ends on a tool result."""

from itertools import takewhile

import pytest

from unsloth import _row_tools


class _Tokenizer:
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
        text = "".join(f"[{k}={v}]" for k, v in kwargs.items())
        text += "".join(f"<{m['role']}>{m['content']}" for m in messages)
        if tools:
            text = f"[tools={len(tools)}]" + text
        return text + "<assistant>" * add_generation_prompt


def _trl_0_23_1_render(
    example,
    tokenizer,
    tools = None,
    **template_kwargs,
):
    """The role check and prefix guard of trl 0.23.1 `apply_chat_template`; CI installs a newer TRL."""
    if not isinstance(example.get("prompt"), list):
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
    output = {}
    for key in ("chosen", "rejected", "completion"):
        if key in example:
            full = tokenizer.apply_chat_template(
                example["prompt"] + example[key], tools = tools, tokenize = False, **template_kwargs
            )
            prompt = "".join(
                x for x, _ in takewhile(lambda pair: pair[0] == pair[1], zip(prompt, full))
            )
            output[key] = full[len(prompt) :]
    output = {"prompt": prompt, **output}
    if "label" in example:
        output["label"] = example["label"]
    return output


@pytest.fixture
def trl_0_23_1(monkeypatch):
    monkeypatch.setitem(_row_tools._ORIGINAL, "maybe_apply_chat_template", _trl_0_23_1_render)
    monkeypatch.setitem(_row_tools._ORIGINAL, "renders_tool_result", False)


def _chat(*turns):
    return [{"role": role, "content": content} for role, content in turns]


def _render(example, **kwargs):
    return _row_tools._maybe_apply_chat_template(example, _Tokenizer(), **kwargs)


_CALL = (("user", "17*23?"), ("assistant", "Let me compute."), ("tool", "391"))
_PROMPT = "<user>17*23?<assistant>Let me compute.<tool>391<assistant>"


def test_a_paired_row_ending_on_a_tool_result_renders_like_trl_0_26(trl_0_23_1):
    row = {
        "prompt": _chat(*_CALL),
        "chosen": _chat(("assistant", "391")),
        "rejected": _chat(("assistant", "401")),
    }
    # Bytes from trl 0.26.0 `apply_chat_template` with the same tokenizer.
    assert _render(row) == {"prompt": _PROMPT, "chosen": "391", "rejected": "401"}


def test_an_unpaired_row_ending_on_a_tool_result_renders_like_trl_0_26(trl_0_23_1):
    row = {"prompt": _chat(*_CALL), "completion": _chat(("assistant", "391")), "label": True}
    assert _render(row) == {"prompt": _PROMPT, "completion": "391", "label": True}


def test_row_tools_and_template_kwargs_reach_a_prompt_ending_on_a_tool_result(trl_0_23_1):
    tool = {"type": "function", "function": {"name": "mul", "parameters": {"type": "object"}}}
    row = {
        "prompt": _chat(*_CALL),
        "completion": _chat(("assistant", "391")),
        "label": False,
        "tools": [tool],
    }
    assert _render(row, reasoning_effort = "low") == {
        "prompt": "[tools=1][reasoning_effort=low]<user>17*23?<assistant>Let me compute.<tool>391<assistant>",
        "completion": "391",
        "label": False,
    }


@pytest.mark.parametrize(
    "options, shown",
    [
        (None, ""),
        ({"enable_thinking": False, "reasoning_effort": None}, "[enable_thinking=False]"),
        ('{"enable_thinking": false}', "[enable_thinking=False]"),
    ],
)
def test_template_options_that_other_rows_set_stay_off_this_row(trl_0_23_1, options, shown):
    row = {
        "prompt": _chat(*_CALL),
        "completion": _chat(("assistant", "391")),
        "label": True,
        "chat_template_kwargs": options,
    }
    assert _render(row) == {"prompt": shown + _PROMPT, "completion": "391", "label": True}


def test_other_prompts_still_go_through_trl(trl_0_23_1):
    row = {
        "prompt": _chat(("user", "hi")),
        "chosen": _chat(("assistant", "A")),
        "rejected": _chat(("assistant", "B")),
    }
    assert _render(row) == {"prompt": "<user>hi<assistant>", "chosen": "A", "rejected": "B"}
    with pytest.raises(ValueError, match = "Invalid role in the last message: system"):
        _render(
            {
                "prompt": _chat(("system", "Be brief.")),
                "completion": _chat(("assistant", "ok")),
                "label": True,
            }
        )


def test_a_trl_that_renders_tool_results_is_left_alone(monkeypatch):
    seen = []
    monkeypatch.setitem(
        _row_tools._ORIGINAL, "maybe_apply_chat_template", lambda *a, **k: seen.append(a) or "trl"
    )
    monkeypatch.setitem(_row_tools._ORIGINAL, "renders_tool_result", True)
    assert (
        _render({"prompt": _chat(*_CALL), "completion": _chat(("assistant", "391")), "label": True})
        == "trl"
    )
    assert len(seen) == 1
