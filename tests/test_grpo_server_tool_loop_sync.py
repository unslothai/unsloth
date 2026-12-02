# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "unsloth" / "models" / "rl_replacements.py"
WORKER = Path(__file__).resolve().parent / "_grpo_server_tool_loop_worker.py"
NAMES = {
    "_TOOL_LOOP_WHILE",
    "_TOOL_LOOP_EMPTY_BREAK",
    "_TOOL_LOOP_MULTIMODAL",
    "_SERVER_PROCESS_SLICE",
    "_unsloth_sync_server_tool_loop",
    "_unsloth_rank_count_process_slice",
}


def _load():
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"))
    body = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in NAMES for t in n.targets))
    ]
    ns = {"re": re}
    exec(compile(ast.Module(body = body, type_ignores = []), str(SOURCE_PATH), "exec"), ns)
    return ns


LOOP = """def _tool_call_loop(self, prompts, prompt_ids, completion_ids, completions, logprobs, images, multimodal_fields):
    idxs_with_tool = [0]
    iteration_num = 0
    while idxs_with_tool and iteration_num < self.max_tool_calling_iterations:
        idxs_with_tool = [i for i in idxs_with_tool if i]
        if not idxs_with_tool:
            break  # all overlong, exit tool loop
        if self._is_vlm:
            pass
        elif multimodal_fields:
            pass
        iteration_num += 1
"""

SLICE = """def generate(self, prompts):
    accelerator = self.accelerator
    if self.mode == "server":
        process_slice = slice(
            accelerator.process_index * len(prompts),
            (accelerator.process_index + 1) * len(prompts),
        )
    return process_slice
"""


def test_tool_loop_transform_keeps_ranks_in_the_loop():
    ns = _load()
    out = ns["_unsloth_sync_server_tool_loop"](LOOP)
    compile(out, "loop", "exec")
    assert "while (idxs_with_tool or _unsloth_sync_tool_ranks) and iteration_num <" in out
    assert "not any(gather_object([bool(idxs_with_tool)]))" in out
    assert "elif multimodal_fields and idxs_with_tool:" in out
    assert ns["_unsloth_sync_server_tool_loop"](out) == out


@pytest.mark.parametrize(
    "source",
    [
        LOOP.replace(
            "if not idxs_with_tool:\n            break  # all overlong, exit tool loop\n", ""
        ),
        LOOP + "    raise NotImplementedError('Unsupported mode detected')\n",
        LOOP.replace(
            "while idxs_with_tool and",
            "sync_processes = 1\n    while (idxs_with_tool or sync_processes) and",
        ),
    ],
    ids = ["no_exit_check", "trl_refuses_server", "trl_already_fixed"],
)
def test_tool_loop_transform_is_all_or_nothing(source):
    assert _load()["_unsloth_sync_server_tool_loop"](source) == source


def test_server_slice_uses_gathered_counts():
    ns = _load()
    out = ns["_unsloth_rank_count_process_slice"](SLICE)
    assert "_unsloth_rank_counts = gather_object([len(prompts)])" in out
    assert "sum(_unsloth_rank_counts[: accelerator.process_index])" in out
    calls = []

    def gather_object(x):
        calls.append(x)
        return [3, 1, 2]

    class Acc:
        process_index = 2

    class G:
        mode = "server"
        accelerator = Acc()

    env = {"gather_object": gather_object}
    exec(out, env)
    assert env["generate"](G(), [0, 0]) == slice(4, 6)
    assert calls == [[2]]


@pytest.mark.parametrize(
    "module, cls",
    [("grpo_trainer", "GRPOTrainer"), ("distillation_trainer", "DistillationTrainer")],
)
def test_transform_engages_on_installed_trl(module, cls):
    import importlib
    import inspect
    import textwrap

    try:
        trainer = getattr(importlib.import_module(f"trl.trainer.{module}"), cls)
        source = textwrap.dedent(inspect.getsource(trainer._tool_call_loop))
    except Exception as e:
        pytest.skip(f"installed TRL has no {cls}._tool_call_loop: {e}")
    out = _load()["_unsloth_sync_server_tool_loop"](source)
    compile(out, cls, "exec")
    if "sync_processes" in source or "Unsupported mode detected" in source:
        assert out == source
    else:
        assert "not any(gather_object([bool(idxs_with_tool)]))" in out


def test_colocate_expert_parallel_idle_rank_joins_peer_generate(monkeypatch):
    # UNSLOTH_EP_SIZE + fast_inference: one DP x EP vLLM engine per rank, and every rank's engine must step together.
    import inspect
    import textwrap
    from types import SimpleNamespace

    import torch

    try:
        from trl.generation import vllm_generation as vg
        from trl.trainer import grpo_trainer as gt

        source = textwrap.dedent(inspect.getsource(gt.GRPOTrainer._tool_call_loop))
    except Exception as e:
        pytest.skip(f"installed TRL has no colocate VLLMGeneration tool loop: {e}")
    out = _load()["_unsloth_sync_server_tool_loop"](source)
    if out == source:
        pytest.skip("installed TRL's tool loop is not transformed")
    peer_rounds = iter([True])  # the other rank has one tool round left; this rank has none
    gns = dict(gt.__dict__, gather_object = lambda x: list(x) + [next(peer_rounds, False)])
    exec(compile(out, "<loop>", "exec"), gns)
    monkeypatch.setattr(vg, "SamplingParams", lambda **kw: kw, raising = False)

    generated = []
    engine = SimpleNamespace(
        _unsloth_expert_parallel = 2,
        llm_engine = SimpleNamespace(model_config = SimpleNamespace(max_model_len = 4096)),
        generate = lambda prompts, **kw: generated.append(list(prompts)) or [],
    )
    generation = SimpleNamespace(
        mode = "colocate",
        llm = engine,
        accelerator = SimpleNamespace(num_processes = 2, process_index = 0),
        temperature = 1.0,
        top_p = 1.0,
        top_k = -1,
        min_p = None,
        repetition_penalty = 1.0,
        max_completion_length = 64,
        enable_sleep_mode = False,
        logprobs = 0,
        structured_outputs_regex = None,
        generation_kwargs = {},
        return_sampling_mask = False,
        tensor_parallel_size = 1,
        model = torch.nn.Linear(1, 1),
    )

    class Trainer:
        use_vllm = True
        vllm_mode = "colocate"
        accelerator = generation.accelerator
        vllm_generation = generation
        max_tool_calling_iterations = 5
        max_completion_length = 64
        _is_vlm = False
        tools = []
        environment_factories = None
        _sync_tool_dicts = [{}, {}]
        _async_tool_dicts = [{}, {}]

        def _generate_single_turn(self, ids, images, *args, **kwargs):
            c = vg.VLLMGeneration.generate(generation, ids, images, num_generations = 1)[1]
            return (c, None, None) if "post_tool_sampling_mask" in out else (c, None)

    loop = gns["_tool_call_loop"]
    vals = {
        "prompts": [[{"role": "user", "content": "q"}] for _ in range(2)],
        "prompt_ids": [[1, 2], [1, 3]],
        "completion_ids": [[5], [6]],
        "completions": [[{"role": "assistant", "content": "a"}] for _ in range(2)],
        "logprobs": None,
        "sampling_mask": None,
        "images": None,
        "multimodal_fields": {},
    }
    loop(Trainer(), *[vals[p] for p in list(inspect.signature(loop).parameters)[1:]])
    # Without this empty generate, the peer's engine waits for this rank's engine forever.
    assert generated == [[]]


def _trl_has_server_tool_loop():
    try:
        import inspect

        from trl.generation import vllm_generation
        from trl.trainer import grpo_trainer
    except Exception:
        return False
    try:
        loop = inspect.getsource(grpo_trainer.GRPOTrainer._tool_call_loop)
        gen = inspect.getsource(vllm_generation.VLLMGeneration.generate)
    except Exception:
        return False
    ns = _load()
    return (
        ns["_unsloth_sync_server_tool_loop"](loop) != loop
        and ns["_unsloth_rank_count_process_slice"](gen) != gen
    )


@pytest.mark.skipif(
    not _trl_has_server_tool_loop(), reason = "needs a TRL (1.2+) whose server tool loop is unfixed"
)
@pytest.mark.parametrize("scenario", ["slice", "exit", "idle"])
def test_two_rank_server_tool_loop(scenario):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, MASTER_ADDR = "127.0.0.1")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node",
            "2",
            "--master-port",
            str(port),
            str(WORKER),
            "head",
            str(SOURCE_PATH),
            scenario,
        ],
        capture_output = True,
        text = True,
        timeout = 240,
        env = env,
    )
    out = proc.stdout + proc.stderr
    assert f"[head {scenario}] VERDICT PASS" in out, out[-4000:]
