# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import asyncio
import copy
import importlib.util
import inspect
import os
import re
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "unsloth" / "models" / "rl_replacements.py"
HELPER_PATH = ROOT / "unsloth" / "models" / "_grpo_tool_loop.py"
NAMES = {
    "_TOOL_ROW_LOOP",
    "_TOOL_ROW_ASYNC_RESULT",
    "_TOOL_ROW_CARRIED",
    "_unsloth_block_names",
    "_unsloth_concurrent_tool_rows",
    "_POST_TOOL_GENERATE",
    "_unsloth_post_tool_budget",
    "_TOOL_LOOP_WHILE",
    "_TOOL_LOOP_EMPTY_BREAK",
    "_TOOL_LOOP_MULTIMODAL",
    "_unsloth_sync_server_tool_loop",
    "trainer__tool_call_loop",
}
LATENCY = 0.05


def _load():
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"))
    body = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in NAMES for t in n.targets))
    ]
    ns = {"re": re, "os": os}
    exec(compile(ast.Module(body = body, type_ignores = []), str(SOURCE_PATH), "exec"), ns)
    return ns


@pytest.fixture(scope = "module")
def helper():
    saved = {
        k: sys.modules.get(k)
        for k in ("unsloth", "unsloth.models", "unsloth.models._grpo_tool_loop")
    }
    for name in ("unsloth", "unsloth.models"):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = []
            sys.modules[name] = module
    spec = importlib.util.spec_from_file_location("unsloth.models._grpo_tool_loop", HELPER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["unsloth.models._grpo_tool_loop"] = module
    yield module
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


# The shape of TRL's GRPOTrainer._tool_call_loop (1.17 - main), trimmed of multimodal handling.
LOOP = """
    def _tool_call_loop(self, prompts, prompt_ids, completion_ids, completions, logprobs, images, multimodal_fields):
        tool_calls = [completion[0].get("tool_calls") for completion in completions]
        idxs_with_tool = [idx for idx, tool_call in enumerate(tool_calls) if tool_call]
        tool_calls = [tool_calls[idx] for idx in idxs_with_tool]
        tool_mask = [[1] * len(ids) for ids in completion_ids]
        tool_call_count = 0
        tool_failure_count = 0
        iteration_num = 0
        while idxs_with_tool and iteration_num < self.max_tool_calling_iterations:
            prompt_completion_tools = [prompts[i] for i in idxs_with_tool]

            # Call the tools, and build the new prompt for generation
            for idx in range(len(idxs_with_tool)):
                idx_with_tool = idxs_with_tool[idx]
                tool_call_list = tool_calls[idx]
                prompt_completion_tool = prompt_completion_tools[idx]
                sync_tool_dict = self._sync_tool_dicts[idx_with_tool]
                async_tool_dict = self._async_tool_dicts[idx_with_tool]
                prompt_completion_tool.append(completions[idx_with_tool][-1])
                async_coros = []
                tool_call_results = []
                for tool_call in tool_call_list:
                    tool_call_count += 1
                    if tool_call["type"] == "function":
                        function = tool_call["function"]
                        name = function["name"]
                        try:
                            if name in sync_tool_dict:
                                tool_call_results.append((name, sync_tool_dict[name](**function["arguments"])))
                            elif name in async_tool_dict:
                                async_coros.append((name, async_tool_dict[name](**function["arguments"])))
                            else:
                                raise ValueError(f"Tool {name} not found.")
                        except Exception as e:
                            tool_failure_count += 1
                            result = {"error": str(e)}
                            tool_call_results.append((name, result))
                    else:
                        tool_failure_count += 1
                        name = tool_call.get("name", "unknown")
                        tool_call_results.append((name, {"error": f"Unsupported tool call type: {tool_call['type']}"}))

                if async_coros:

                    async def _run_async_tools(async_coros):
                        coros = [coro for _, coro in async_coros]
                        results = await asyncio.gather(*coros, return_exceptions=True)
                        return [(name, result) for (name, _), result in zip(async_coros, results, strict=False)]

                    async_results = asyncio.run_coroutine_threadsafe(
                        _run_async_tools(async_coros), self.async_loop
                    ).result()

                    for name, result in async_results:
                        if isinstance(result, Exception):
                            tool_failure_count += 1
                            tool_call_results.append((name, {"error": str(result)}))
                        else:
                            tool_call_results.append((name, result))

                for name, result in tool_call_results:
                    tool_message = {"role": "tool", "name": name, "content": str(result)}
                    prompt_completion_tool.append(tool_message)
                    completions[idx_with_tool].append(tool_message)

            prompt_completion_tool_ids = []
            for idx in range(len(idxs_with_tool)):
                idx_with_tool = idxs_with_tool[idx]
                tool_messages = []
                for message in reversed(completions[idx_with_tool]):
                    if message["role"] == "tool":
                        tool_messages.insert(0, message)
                    else:
                        break
                suffix_ids = self._get_tool_suffix_ids(tool_messages)
                prompt_completion_tool_ids.append(prompt_ids[idx_with_tool] + completion_ids[idx_with_tool] + suffix_ids)

            overlong = [
                len(pct) - len(prompt_ids[i]) > self.max_completion_length
                for i, pct in zip(idxs_with_tool, prompt_completion_tool_ids, strict=True)
            ]
            idxs_with_tool = [idx for idx, o in zip(idxs_with_tool, overlong, strict=True) if not o]
            prompt_completion_tool_ids = [
                pct for pct, o in zip(prompt_completion_tool_ids, overlong, strict=True) if not o
            ]
            if not idxs_with_tool:
                break

            post_tool_ids, post_tool_logprobs = self._generate_single_turn(
                prompt_completion_tool_ids,
                None,
                {},
                num_generations=1,
            )

            for idx in range(len(idxs_with_tool)):
                idx_with_tool = idxs_with_tool[idx]
                completion_tool_length = len(prompt_completion_tool_ids[idx]) - len(prompt_ids[idx_with_tool])
                excess_length = completion_tool_length + len(post_tool_ids[idx]) - self.max_completion_length
                if excess_length > 0:
                    new_len = len(post_tool_ids[idx]) - excess_length
                    post_tool_ids[idx] = post_tool_ids[idx][:new_len]
                    if logprobs is not None:
                        post_tool_logprobs[idx] = post_tool_logprobs[idx][:new_len]

            for idx in range(len(idxs_with_tool)):
                idx_with_tool = idxs_with_tool[idx]
                prompt_length = len(prompt_ids[idx_with_tool])
                completion_length = len(completion_ids[idx_with_tool])
                tool_length = len(prompt_completion_tool_ids[idx]) - prompt_length - completion_length
                tool_mask[idx_with_tool] += [0] * tool_length + [1] * len(post_tool_ids[idx])
                if logprobs is not None:
                    logprobs[idx_with_tool] += [0.0] * tool_length + post_tool_logprobs[idx]
                completion_ids[idx_with_tool] = prompt_completion_tool_ids[idx][prompt_length:] + post_tool_ids[idx]

            post_tool_completions = [parse_response(ids) if ids else {} for ids in post_tool_ids]
            for idx in range(len(idxs_with_tool)):
                if post_tool_completions[idx]:
                    completions[idxs_with_tool[idx]].append(post_tool_completions[idx])
            tool_calls = [completion.get("tool_calls") for completion in post_tool_completions]
            idxs_with_tool = [idx for idx, tool_call in zip(idxs_with_tool, tool_calls, strict=True) if tool_call]
            tool_calls = [tool_call for tool_call in tool_calls if tool_call]
            iteration_num += 1
        return tool_mask, completions, completion_ids, logprobs, tool_call_count, tool_failure_count
"""

EOS, CALL_SLOW, CALL_SYNC, CALL_BOOM, CALL_NOPE, CALL_BAD = 2, 100, 101, 102, 103, 104
KINDS = [CALL_SLOW, CALL_SLOW, CALL_SYNC, CALL_SLOW, CALL_BOOM, CALL_NOPE, CALL_BAD]


def parse_response(ids):
    ids = list(ids)
    calls = []
    names = {CALL_SLOW: "slow_add", CALL_SYNC: "sync_echo", CALL_BOOM: "boom", CALL_NOPE: "nope"}
    for token, arg in zip(ids, ids[1:]):
        if token in names:
            calls.append(
                {"type": "function", "function": {"name": names[token], "arguments": {"a": arg}}}
            )
        elif token == CALL_BAD:
            calls.append({"type": "weird", "name": "w"})
    message = {"role": "assistant", "content": " ".join(map(str, ids))}
    if calls:
        message["tool_calls"] = calls
    return message


def _model(prompt):
    h = sum((i + 1) * t for i, t in enumerate(prompt)) % 9973
    tokens = [10 + (h * (k + 7)) % 80 for k in range(10 + h % 90)]
    if sum(1 for t in prompt if t == 300) < 2 and h % 3:
        tokens[3:5] = [KINDS[h % 7], h % 50]
    if h % 4:
        tokens.append(EOS)
    return tokens


class _Params:
    def __init__(
        self,
        max_tokens,
        min_tokens = 0,
    ):
        self.max_tokens, self.min_tokens, self.n = max_tokens, min_tokens, 1

    def clone(self):
        return copy.copy(self)


class _Engine:
    def __init__(self):
        self.decoded = 0
        self.max_tokens = []

    def generate(
        self,
        prompts,
        sampling_params = None,
        use_tqdm = False,
        **kwargs,
    ):
        params = (
            sampling_params
            if isinstance(sampling_params, list)
            else [sampling_params] * len(prompts)
        )
        self.max_tokens.append([p.max_tokens for p in params])
        outputs = []
        for prompt, p in zip(prompts, params):
            ids = _model(prompt["prompt_token_ids"])[: p.max_tokens]
            self.decoded += len(ids)
            outputs.append(ids)
        return outputs


def _run(
    source,
    rows = 8,
    max_completion_length = 60,
    mode = "colocate",
    min_tokens = 0,
):
    events = []

    async def slow_add(a):
        start = time.perf_counter()
        await asyncio.sleep(LATENCY)
        events.append(("slow_add", a, start, time.perf_counter()))
        return a + 1000

    async def boom(a):
        await asyncio.sleep(LATENCY / 2)
        raise ValueError(f"boom {a}")

    def sync_echo(a):
        events.append(("sync_echo", a, time.perf_counter(), time.perf_counter()))
        return {"echo": a}

    ns = {"asyncio": asyncio, "parse_response": parse_response, "gather_object": lambda x: x}
    exec(textwrap.dedent(source), ns)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target = loop.run_forever, daemon = True)
    thread.start()
    engine = _Engine()
    trainer = types.SimpleNamespace(
        use_vllm = True,
        vllm_mode = mode,
        accelerator = types.SimpleNamespace(num_processes = 1),
        max_completion_length = max_completion_length,
        max_tool_calling_iterations = 4,
        async_loop = loop,
        _sync_tool_dicts = [{"sync_echo": sync_echo}] * rows,
        _async_tool_dicts = [{"slow_add": slow_add, "boom": boom}] * rows,
        vllm_generation = types.SimpleNamespace(llm = engine),
    )

    def _get_tool_suffix_ids(tool_messages):
        out = []
        for message in tool_messages:
            out += [300] + [400 + ord(c) % 50 for c in str(message["content"])][:6] + [301]
        return out

    def _generate_single_turn(
        prompt_ids,
        images,
        multimodal_fields,
        num_generations = 1,
    ):
        params = _Params(trainer.max_completion_length, min_tokens)
        ids = trainer.vllm_generation.llm.generate(
            [{"prompt_token_ids": p} for p in prompt_ids], sampling_params = params, use_tqdm = False
        )
        return ids, [[-t / 1000 for t in row] for row in ids]

    trainer._get_tool_suffix_ids = _get_tool_suffix_ids
    trainer._generate_single_turn = _generate_single_turn
    prompt_ids = [[1, 5 + r, 7 * r % 13 + 1] for r in range(rows)]
    completion_ids = [
        [20 + r, KINDS[r % 7], r, CALL_SLOW, r + 50, EOS]
        if r % 2
        else [20 + r, KINDS[r % 7], r, EOS]
        for r in range(rows)
    ]
    completions = [[parse_response(c)] for c in completion_ids]
    prompts = [[{"role": "user", "content": f"q{r}"}] for r in range(rows)]
    logprobs = [[-0.5] * len(c) for c in completion_ids]
    start_len = sum(len(c) for c in completion_ids)
    try:
        out = ns["_tool_call_loop"](
            trainer, prompts, prompt_ids, completion_ids, completions, logprobs, None, None
        )
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
    kept = sum(sum(mask) for mask in out[0]) - start_len
    slow = sorted(e for e in events if e[0] == "slow_add")
    points = sorted([(s, 1) for *_, s, _ in slow] + [(e, -1) for *_, e in slow])
    overlap = peak = 0
    for _, step in points:
        overlap += step
        peak = max(peak, overlap)
    return {
        "out": out,
        "prompts": prompts,
        "events": sorted((e[0], e[1]) for e in events),
        "peak": peak,
        "decoded": engine.decoded,
        "discarded": engine.decoded - kept,
        "max_tokens": engine.max_tokens,
        "async_rows": sum(1 for e in events if e[0] == "slow_add"),
    }


def _rewrite(source, **env):
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return _load()["trainer__tool_call_loop"]("_tool_call_loop", source)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_rewrites_apply_compile_and_are_idempotent():
    head = _rewrite(LOOP)
    compile(textwrap.dedent(head), "loop", "exec")
    assert "_unsloth_run_tool_rows(self.async_loop" in head
    assert "async_results = _unsloth_tool_row_results[idx]" in head
    assert "with _unsloth_post_tool_budget_scope(" in head
    assert _rewrite(head) == head
    off = _rewrite(LOOP, UNSLOTH_GRPO_CONCURRENT_TOOLS = "0", UNSLOTH_GRPO_POST_TOOL_BUDGET = "0")
    assert "_unsloth_run_tool_rows" not in off and "_unsloth_post_tool_budget_scope" not in off


def test_concurrent_rows_and_post_tool_budget_keep_outputs_identical(helper):
    base = _run(LOOP)
    head = _run(_rewrite(LOOP))
    assert repr(head["out"]) == repr(base["out"])
    assert repr(head["prompts"]) == repr(base["prompts"])
    assert head["events"] == base["events"]
    assert base["async_rows"] >= 6
    # TRL awaits one row at a time (a row's own calls overlap); the rewrite awaits every row together.
    assert base["peak"] <= 2
    assert head["peak"] >= 6 and head["peak"] > 2 * base["peak"]
    assert base["discarded"] > 0
    assert head["discarded"] == 0
    assert head["decoded"] < base["decoded"]
    assert all(m <= 60 for call in head["max_tokens"] for m in call)


def test_budget_scope_leaves_other_modes_alone(helper):
    head = _rewrite(LOOP)
    for mode in ("server", None):
        base = _run(LOOP, mode = mode)
        out = _run(head, mode = mode)
        assert repr(out["out"]) == repr(base["out"])
        assert out["decoded"] == base["decoded"]


def test_min_tokens_above_budget_is_clamped(helper):
    base = _run(LOOP, min_tokens = 50)
    head = _run(_rewrite(LOOP), min_tokens = 50)
    assert repr(head["out"]) == repr(base["out"])


def test_budget_scope_restores_engine_and_skips_mismatched_rows(helper):
    engine = _Engine()
    trainer = types.SimpleNamespace(
        use_vllm = True,
        vllm_mode = "colocate",
        max_completion_length = 40,
        vllm_generation = types.SimpleNamespace(llm = engine),
    )
    with helper.post_tool_budget_scope(trainer, [10, 39, 45]):
        assert "generate" in engine.__dict__
        engine.generate([{"prompt_token_ids": [1]}] * 3, sampling_params = _Params(40))
        engine.generate([{"prompt_token_ids": [1]}] * 3, sampling_params = _Params(40))
    assert "generate" not in engine.__dict__
    # Only the first call is capped; a zero or negative budget still asks vLLM for one token.
    assert engine.max_tokens == [[30, 1, 1], [40, 40, 40]]
    with helper.post_tool_budget_scope(trainer, [10, 39]):
        engine.generate([{"prompt_token_ids": [1]}] * 3, _Params(40))
    assert engine.max_tokens[-1] == [40, 40, 40]


def test_budget_scope_skips_tensor_parallel(helper):
    for args, attr in ((types.SimpleNamespace(vllm_tensor_parallel_size = 2), 1), (None, 2)):
        engine = _Engine()
        trainer = types.SimpleNamespace(
            use_vllm = True,
            vllm_mode = "colocate",
            max_completion_length = 40,
            vllm_generation = types.SimpleNamespace(llm = engine),
            args = args,
            vllm_tensor_parallel_size = attr,
        )
        with helper.post_tool_budget_scope(trainer, [10, 39, 45]):
            assert "generate" not in engine.__dict__
            engine.generate([{"prompt_token_ids": [1]}] * 3, sampling_params = _Params(40))
        assert engine.max_tokens == [[40, 40, 40]]


def test_budget_scope_skips_unsloth_tensor_parallel_engine(helper):
    # UNSLOTH_TP_SIZE builds the engine with tensor_parallel_size while TRL's arg stays 1: a capped rank would
    # hand the engine a per-row list while a peer with no tool rows hands it one SamplingParams.
    engine = _Engine()
    engine._unsloth_tensor_parallel = 2
    trainer = types.SimpleNamespace(
        use_vllm = True,
        vllm_mode = "colocate",
        max_completion_length = 40,
        vllm_generation = types.SimpleNamespace(llm = engine),
        args = types.SimpleNamespace(vllm_tensor_parallel_size = 1),
    )
    with helper.post_tool_budget_scope(trainer, [10, 39, 45]):
        assert "generate" not in engine.__dict__
        engine.generate([{"prompt_token_ids": [1]}] * 3, sampling_params = _Params(40))
    assert engine.max_tokens == [[40, 40, 40]]


def test_run_tool_rows_matches_per_row_gather(helper):
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target = loop.run_forever, daemon = True)
    thread.start()

    async def ok(x):
        await asyncio.sleep(0.01)
        return x

    async def bad(x):
        raise KeyError(x)

    try:
        rows = [[("ok", ok(1)), ("bad", bad(2))], [], [("ok", ok(3))]]
        out = helper.run_tool_rows(loop, rows)
        assert [
            [(n, r if not isinstance(r, Exception) else repr(r)) for n, r in row] for row in out
        ] == [
            [("ok", 1), ("bad", "KeyError(2)")],
            [],
            [("ok", 3)],
        ]
        assert helper.run_tool_rows(loop, [[], []]) == [[], []]
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)


def test_installed_trl_tool_loop_is_rewritten():
    trl_grpo = pytest.importorskip("trl.trainer.grpo_trainer")
    method = getattr(trl_grpo.GRPOTrainer, "_tool_call_loop", None)
    if method is None:
        pytest.skip("TRL < 0.26 has no _tool_call_loop to rewrite")
    source = inspect.getsource(method)
    head = _rewrite(source)
    compile(textwrap.dedent(head), "loop", "exec")
    if "run_coroutine_threadsafe" in source:
        assert "_unsloth_run_tool_rows(self.async_loop" in head
    if re.search(r"= self\._generate_single_turn\(\s*prompt_completion_tool_ids", source):
        assert "_unsloth_post_tool_budget_scope" in head
