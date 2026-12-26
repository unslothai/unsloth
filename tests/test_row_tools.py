# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys
import types

import pytest

pytest.importorskip("trl")
pytest.importorskip("datasets")

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ("get_weather", "get_climate")


def _tools(name):
    return [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}]


def _run(out, route):
    fake = ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_GPU_PATH", "UNSLOTH_DISABLE_CPU_FALLBACK")
    env = {k: v for k, v in os.environ.items() if k not in fake}
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1", UNSLOTH_COMPILE_DISABLE = "1")
    path = [os.path.dirname(HERE), env.get("PYTHONPATH")]
    env["PYTHONPATH"] = os.pathsep.join(p for p in path if p)
    proc = subprocess.run(
        [sys.executable, os.path.join(HERE, "_row_tools_worker.py"), str(out), route],
        env = env,
        cwd = out,
        capture_output = True,
        text = True,
        timeout = 1200,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads((out / "prompts.json").read_text(encoding = "utf-8"))


# A route takes a minute or more, so one worker runs it for all its tests.
GPU, CPU = (
    pytest.param(route, marks = pytest.mark.xdist_group(f"row_tools_{route}"))
    for route in ("gpu", "cpu")
)


@pytest.fixture(scope = "module", params = [GPU, CPU])
def prompts(request, tmp_path_factory):
    return _run(tmp_path_factory.mktemp("row_tools"), request.param)


@pytest.mark.parametrize("kind", ["dpo", "kto", "orpo"])
def test_each_row_is_rendered_with_its_own_tools(prompts, kind):
    for name, other in (NAMES, NAMES[::-1]):
        for form in ("list", "json"):
            assert f'"name": "{name}"' in prompts[f"{kind}/{form}"][name]
            assert f'"name": "{other}"' not in prompts[f"{kind}/{form}"][name]
        assert "# Tools" not in prompts[f"{kind}/none"][name]


@pytest.mark.parametrize("prompts", [GPU], indirect = True)
@pytest.mark.parametrize("form", ["list", "json", "none"])
@pytest.mark.parametrize("kind", ["grpo", "rloo"])
def test_rollout_prompts_show_each_rows_tools(prompts, kind, form):
    seen = prompts[f"{kind}/{form}"]
    assert seen
    for text in seen:
        assert sum(f'"name": "{name}"' in text for name in NAMES) == (form != "none")


@pytest.mark.parametrize("prompts", [GPU], indirect = True)
@pytest.mark.parametrize("kind", ["grpo", "rloo", "online"])
def test_rollout_prompts_follow_each_rows_template_options(prompts, kind):
    seen = [text[text.index("<user>") :] for text in prompts[f"{kind}/options"]]
    asked = {
        f"<user>How warm is it?[effort=for-{name}][thinking={thinking}]<assistant>"
        for name, thinking in zip(NAMES, (False, True))
    }
    assert set(seen) == asked and all(seen.count(text) == len(seen) / 2 for text in asked)


def test_individually_encoded_function_schemas():
    from unsloth._row_tools import grpo_batch_tools, row_tools

    first, second = _tools("lookup")[0], _tools("search")[0]
    first["function"]["parameters"]["default"] = None
    strings = [json.dumps(first["function"]), json.dumps(second)]
    assert row_tools(strings) == [first, second]
    assert row_tools(json.dumps(strings)) == [first, second]
    assert grpo_batch_tools([{"prompt": "query", "tools": strings}]) == [
        ("query", [first, second], {})
    ]


def test_row_tools_reads_lists_and_json_and_ignores_the_rest():
    from unsloth._row_tools import grpo_batch_tools, row_tools

    schema = _tools("f")
    filled_by_arrow = [{**schema[0], "strict": None}]
    assert row_tools(filled_by_arrow) == row_tools(json.dumps(schema)) == schema
    assert row_tools([json.dumps(schema[0])]) == schema
    schema[0]["function"]["parameters"]["properties"] = {
        "unit": {"type": "string", "default": None}
    }
    assert row_tools(json.dumps(schema)) == row_tools([json.dumps(schema[0])]) == schema
    for empty in (None, [], "", "[]", "not json", "{}", 3, ["x"]):
        assert row_tools(empty) is None
    assert grpo_batch_tools([{"prompt": "a", "tools": []}, {"prompt": "b"}]) is None


@pytest.mark.parametrize("images", [None, ["image"]])
def test_grpo_tools_reach_the_content_blocks_of_a_vision_prompt(images):
    from types import SimpleNamespace

    from unsloth._row_tools import grpo_batch_tools, grpo_chat_template

    shown = []

    def render(conversation, tools = None):
        shown.append(tools)
        return {"input_ids": [[0]] * len(conversation)}

    rows = [
        {"prompt": [{"role": "user", "content": "How warm is it?"}], "tools": tools}
        for tools in (_tools("a"), _tools("b"), None)
    ]
    text = {"type": "text", "text": "How warm is it?"}
    blocks = [{"type": "image", "image": image} for image in images or ()] + [text]
    prompts = [[{"role": "user", "content": blocks}] for _ in rows]
    trainer = SimpleNamespace(
        processing_class = SimpleNamespace(apply_chat_template = render),
        _unsloth_batch_tools = grpo_batch_tools(rows),
    )
    out = grpo_chat_template(trainer, prompts)(conversation = prompts, tools = None)
    assert shown == [_tools("a"), _tools("b"), None]
    assert out == {"input_ids": [[0]] * 3}


def test_prompts_rendered_one_by_one_are_left_padded():
    from types import SimpleNamespace

    import torch

    from unsloth._row_tools import grpo_batch_tools, grpo_chat_template

    def render(
        conversation,
        tools = None,
        **kwargs,
    ):
        ids = torch.arange(1, 5 if tools else 3)[None]
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    prompts = [[{"role": "user", "content": text}] for text in ("a", "b")]
    rows = [{"prompt": prompts[0], "tools": _tools("f")}, {"prompt": prompts[1], "tools": None}]
    trainer = SimpleNamespace(
        processing_class = SimpleNamespace(apply_chat_template = render, pad_token_id = 9),
        _unsloth_batch_tools = grpo_batch_tools(rows),
    )
    out = grpo_chat_template(trainer, prompts)(
        conversation = prompts, padding = True, return_tensors = "pt"
    )
    assert out["input_ids"].tolist() == [[1, 2, 3, 4], [9, 9, 1, 2]]
    assert out["attention_mask"].tolist() == [[1, 1, 1, 1], [0, 0, 1, 1]]


TEMPLATE = (
    "{{ bos_token }}{% if tools %}T{% endif %}{% if enable_thinking is defined and not enable_thinking %}"
    "off{% endif %}{{ reasoning_effort }}{{ thinking_budget }}{{ thinking }}{{ style }}"
    "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}>{% endif %}"
)


def test_row_template_options_are_the_variables_the_template_reads():
    from unsloth._row_tools import row_template_options

    def options(**row):
        return row_template_options(row, TEMPLATE)

    assert options(reasoning_effort = "low", enable_thinking = False, thinking_budget = 0) == {
        "reasoning_effort": "low",
        "enable_thinking": False,
        "thinking_budget": 0,
    }
    nested = {"reasoning_effort": "low", "style": "terse", "enable_thinking": None, "unknown": 1}
    for form in (nested, json.dumps(nested)):
        # Arrow writes the options of the other rows as nulls: those stay with the template.
        assert options(reasoning_effort = "high", chat_template_kwargs = form) == {
            "reasoning_effort": "low",
            "style": "terse",
        }
    # Only the nested column reaches other variables, and a text column "thinking" is a reasoning trace.
    assert options(style = "terse", thinking = "First, I add") == {}
    assert options(thinking = True) == {"thinking": True}
    owned = {"chat_template": "x", "tools": [1], "messages": [], "tokenize": False}
    owned.update(add_generation_prompt = False, padding = True, bos_token = "x", return_dict = False)
    assert options(chat_template_kwargs = owned) == {}
    assert row_template_options({"chat_template_kwargs": {"style": "a"}}, None) == {}
    assert row_template_options({"thinking": True}, {"default": "", "tool": TEMPLATE}) == {
        "thinking": True
    }


def _trainer(render, rows, **kwargs):
    from types import SimpleNamespace

    from unsloth._row_tools import grpo_batch_tools

    processing_class = SimpleNamespace(
        apply_chat_template = render, chat_template = TEMPLATE, pad_token_id = 9
    )
    return SimpleNamespace(
        processing_class = processing_class,
        _unsloth_batch_tools = grpo_batch_tools(rows),
        **kwargs,
    )


def test_equal_rows_keep_the_batched_render_and_mixed_rows_do_not(monkeypatch):
    from unsloth._row_tools import grpo_batch_tools, grpo_chat_template

    seen = []

    def render(
        conversation,
        tools = None,
        **kwargs,
    ):
        seen.append((len(conversation), kwargs.pop("reasoning_effort", None), tools))
        assert kwargs == {"tokenize": True, "add_generation_prompt": True}
        return {"input_ids": [[len(seen)] for _ in conversation]}

    def run(rows, **kwargs):
        prompts = [row["prompt"] for row in rows]
        seen.clear()
        return grpo_chat_template(_trainer(render, rows), prompts)(
            conversation = prompts, tokenize = True, add_generation_prompt = True, **kwargs
        )["input_ids"]

    prompt = [{"role": "user", "content": "Same question"}]
    low = {"prompt": prompt, "chat_template_kwargs": {"reasoning_effort": "low", "tokenize": False}}
    high, plain = {"prompt": prompt, "reasoning_effort": "high"}, {"prompt": prompt}
    assert run([low, low, low], reasoning_effort = "medium") == [[1]] * 3
    assert seen == [(3, "low", None)]
    assert run([low, high, plain], reasoning_effort = "medium") == [[1], [2], [3]]
    assert seen == [(1, "low", None), (1, "high", None), (1, "medium", None)]
    menu = _tools("f")
    run([{**low, "tools": menu}, high])
    assert seen == [(1, "low", menu), (1, "high", None)]
    # The trainer's own tools win over a row's, as before.
    run([low, low], tools = menu)
    assert seen == [(2, "low", menu)]
    monkeypatch.setenv("UNSLOTH_ROW_TEMPLATE_OPTIONS", "0")
    assert grpo_batch_tools([low, high]) is None


def test_pictures_padded_to_the_batch_come_from_one_render():
    import torch

    from unsloth._row_tools import grpo_chat_template

    sizes = {"a": 2, "b": 3}

    def render(conversation, **kwargs):
        width = max(sizes[prompt[0]["content"]] for prompt in conversation)
        extra = 1 if kwargs.get("enable_thinking") is False else 0
        return {
            "input_ids": [[7] * (4 + extra) for _ in conversation],
            "pixel_values": torch.ones(len(conversation), width),
        }

    rows = [
        {"prompt": [{"role": "user", "content": "a"}], "enable_thinking": False},
        {"prompt": [{"role": "user", "content": "b"}]},
    ]
    prompts = [row["prompt"] for row in rows]
    out = grpo_chat_template(_trainer(render, rows), prompts)(conversation = prompts)
    assert [len(ids) for ids in out["input_ids"]] == [5, 4]
    assert out["pixel_values"].shape == (2, 3)


def test_later_renders_of_a_row_keep_its_options():
    from unsloth._row_tools import grpo_chat_template, row_prompt_text, row_tool_suffix_ids

    seen = []

    def render(conversation, **kwargs):
        seen.append(kwargs.get("enable_thinking"))
        return "text" if kwargs.get("tokenize") is False else {"input_ids": [[1]]}

    prompt = [{"role": "user", "content": "Same question"}]
    rows = [{"prompt": prompt, "enable_thinking": value} for value in (False, True)]
    trainer = _trainer(render, rows, chat_template_kwargs = {"enable_thinking": None})

    # The text whose picture token types the training forward takes.
    text = row_prompt_text(trainer, [prompt, prompt])
    for _ in rows:
        text({"prompt": prompt}, trainer.processing_class, **trainer.chat_template_kwargs)
    assert seen == [False, True]

    # TRL renders an environment's batch prompt by prompt.
    seen.clear()
    for index in range(2):
        grpo_chat_template(trainer, [prompt, prompt], index)(conversation = [prompt])
    assert seen == [False, True]

    # The tokens of a tool result end in the next generation prompt.
    trainer._get_tool_suffix_ids = lambda messages: dict(trainer.chat_template_kwargs)
    assert row_tool_suffix_ids(trainer, [], 1) == {"enable_thinking": True}
    assert trainer.chat_template_kwargs == {"enable_thinking": None}
    trainer._unsloth_batch_tools = None
    assert row_tool_suffix_ids(trainer, [], 1) == {"enable_thinking": None}


def test_online_dpo_hands_over_columns():
    from unsloth._row_tools import grpo_batch_tools
    columns = {"prompt": ["a", "b"], "enable_thinking": [False, None], "other": 3}
    assert grpo_batch_tools(columns) == [("a", None, {"enable_thinking": False}), ("b", None, {})]


def test_a_tool_loop_renders_the_unfinished_rows_with_their_own_options():
    from unsloth.models.rl_replacements import rl_trainer_row_tools_prompts
    from unsloth._row_tools import grpo_chat_template, tool_loop_rows

    # TRL 0.26 to 0.29: the length check, then the next turn.
    source = (
        "def _tool_call_loop(self, prompt_completion_tools, idxs_with_tool):\n"
        "    pct_ids = self.processing_class.apply_chat_template(\n"
        "        prompt_completion_tools,\n"
        "        tools=self.tools,\n"
        "        return_dict=False,\n"
        "        **self.chat_template_kwargs,\n"
        "    )\n"
        "    return pct_ids, self._generate_single_turn(\n"
        "        prompt_completion_tools\n"
        "    )\n"
    )

    def render(
        conversation,
        tools,
        return_dict,
        enable_thinking = None,
    ):
        assert tools == ["tool"] and return_dict is False
        return [[len(prompt), enable_thinking] for prompt in conversation]

    user = [{"role": "user", "content": "Same question"}]
    options = ({"enable_thinking": False}, {}, {"enable_thinking": True})
    rows = [{"prompt": user, **option} for option in options]
    trainer = _trainer(render, rows, tools = ["tool"], chat_template_kwargs = {})
    trainer._generate_single_turn = lambda prompts: grpo_chat_template(trainer, prompts)(
        conversation = prompts, tools = trainer.tools, return_dict = False
    )
    scope = {
        "_unsloth_grpo_chat_template": grpo_chat_template,
        "_unsloth_tool_loop_rows": tool_loop_rows,
    }
    exec(rl_trainer_row_tools_prompts("_tool_call_loop", source), scope)
    turns = [{"role": "assistant", "content": ""}, {"role": "tool", "content": "1"}]
    for called, asked in (([0, 2], [False, True]), ([2], [True]), ([1, 2], [None, True])):
        want = [[3, option] for option in asked]
        loop = scope["_tool_call_loop"](trainer, [user + turns for _ in called], called)
        assert loop == (want, want)


@pytest.mark.parametrize(
    "call",
    [
        "self.llm.chat(prompts)",
        "self.vllm_generation.generate(\n            prompts=prompts,\n        )",
    ],
)
def test_a_vllm_chat_call_drops_the_row_settings_with_a_warning(call):
    from unsloth._row_tools import drop_row_settings, grpo_chat_template
    from unsloth.models.rl_replacements import rl_trainer_row_tools_prompts

    source = (
        "def _generate_single_turn(self, prompts):\n"
        "    if self.use_vllm:\n"
        f"        return {call}\n"
    )
    patched = rl_trainer_row_tools_prompts("_generate_single_turn", source)
    ids = source.replace("chat(prompts)", "generate(ids)").replace("=prompts", "=prompt_ids")
    assert rl_trainer_row_tools_prompts("_generate_single_turn", ids) == ids

    scope = {"_unsloth_drop_row_settings": drop_row_settings}
    exec(patched, scope)
    rows = [{"prompt": "a", "enable_thinking": False}]
    engine = types.SimpleNamespace(chat = list, generate = lambda prompts: prompts)
    trainer = _trainer(None, rows, use_vllm = True, llm = engine, vllm_generation = engine)
    with pytest.warns(UserWarning, match = "ignores the tools and the chat template options"):
        assert scope["_generate_single_turn"](trainer, ["a"]) == ["a"]
    assert grpo_chat_template(trainer, ["a"]) is trainer.processing_class.apply_chat_template


def test_an_environment_may_supply_the_prompt():
    from unsloth._row_tools import grpo_batch_tools, grpo_chat_template

    rows = [{"environment": "a", "enable_thinking": False}, {"environment": "b"}]
    assert grpo_batch_tools(rows) == [(None, None, {"enable_thinking": False}), (None, None, {})]
    seen = []

    def render(conversation, **kwargs):
        seen.append(kwargs.get("enable_thinking"))
        return {"input_ids": [[1]]}

    prompts = [[{"role": "user", "content": "from reset"}]] * 2
    for index in range(2):
        grpo_chat_template(_trainer(render, rows), prompts, index)(conversation = prompts[:1])
    assert seen == [False, None]
