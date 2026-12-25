# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys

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


@pytest.fixture(scope = "module", params = ["gpu", "cpu"])
def prompts(request, tmp_path_factory):
    return _run(tmp_path_factory.mktemp("row_tools"), request.param)


@pytest.mark.parametrize("kind", ["dpo", "kto", "orpo"])
def test_each_row_is_rendered_with_its_own_tools(prompts, kind):
    for name, other in (NAMES, NAMES[::-1]):
        for form in ("list", "json"):
            assert f'"name": "{name}"' in prompts[f"{kind}/{form}"][name]
            assert f'"name": "{other}"' not in prompts[f"{kind}/{form}"][name]
        assert "# Tools" not in prompts[f"{kind}/none"][name]


@pytest.mark.parametrize("prompts", ["gpu"], indirect = True)
@pytest.mark.parametrize("form", ["list", "json", "none"])
@pytest.mark.parametrize("kind", ["grpo", "rloo"])
def test_rollout_prompts_show_each_rows_tools(prompts, kind, form):
    seen = prompts[f"{kind}/{form}"]
    assert seen
    for text in seen:
        assert sum(f'"name": "{name}"' in text for name in NAMES) == (form != "none")


def test_individually_encoded_function_schemas():
    from unsloth._row_tools import grpo_batch_tools, row_tools

    first, second = _tools("lookup")[0], _tools("search")[0]
    first["function"]["parameters"]["default"] = None
    strings = [json.dumps(first["function"]), json.dumps(second)]
    assert row_tools(strings) == [first, second]
    assert row_tools(json.dumps(strings)) == [first, second]
    assert grpo_batch_tools([{"prompt": "query", "tools": strings}]) == [("query", [first, second])]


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
    """TRL 0.25 to 0.28 ask the tokenizer for one padded tensor."""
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
