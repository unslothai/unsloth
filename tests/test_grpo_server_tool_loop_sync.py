# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import os
import re
import socket
import subprocess
import sys
import textwrap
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
    ],
    ids = ["no_exit_check", "trl_refuses_server"],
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
    if "Unsupported mode detected" in source:
        assert out == source
    elif "sync_processes" in source:
        assert "sync_processes = sync_processes or _unsloth_tool_engine_spans_ranks\n" in out
    else:
        assert "not any(gather_object([bool(idxs_with_tool)]))" in out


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
    # Markers, not `!= source`: after `import unsloth` both may already be rewritten.
    return "_unsloth_tool_engine_spans_ranks" in ns["_unsloth_sync_server_tool_loop"](
        loop
    ) and "_unsloth_rank_counts" in ns["_unsloth_rank_count_process_slice"](gen)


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


EP_WORKER = Path(__file__).resolve().parent / "_grpo_ep_colocate_tool_loop_worker.py"


LOOP_TRL_SYNC = LOOP.replace(
    "    while idxs_with_tool and",
    "    sync_processes = self.use_vllm and (self.vllm_mode == 'server' or self.args.vllm_tensor_parallel_size > 1)\n"
    "    while (idxs_with_tool or sync_processes) and",
)


@pytest.mark.parametrize(
    "loop, flag", [(LOOP, "_unsloth_sync_tool_ranks"), (LOOP_TRL_SYNC, "sync_processes")]
)
def test_tool_loop_transform_syncs_engines_spanning_ranks(loop, flag):
    transform = _load()["_unsloth_sync_server_tool_loop"]
    out = transform(loop)
    assert out != loop and transform(out) == out
    compile(out, "loop", "exec")

    def sync(
        mode,
        attr = None,
        size = None,
        where = "vllm_generation",
    ):
        llm = type("LLM", (), {attr: size} if attr else {})()
        acc = type("Acc", (), {"num_processes": 2})()
        args = type("Args", (), {"vllm_tensor_parallel_size": 1})()
        trainer = type(
            "Tr", (), {"use_vllm": True, "vllm_mode": mode, "accelerator": acc, "args": args}
        )()
        if where == "vllm_generation":
            trainer.vllm_generation = type("VG", (), {"llm": llm})()
        else:
            trainer.llm = llm
        local = {"self": trainer}
        exec(
            textwrap.dedent(out.split("    while (idxs_with_tool")[0].split("\n", 1)[1]), {}, local
        )
        return bool(local[flag])

    assert sync("server")
    assert sync("colocate", "_unsloth_expert_parallel", 2)
    assert sync("colocate", "_unsloth_expert_parallel", 2, where = "llm")
    assert sync("colocate", "_unsloth_tensor_parallel", 2)
    assert not sync("colocate")
    assert not sync("colocate", "_unsloth_expert_parallel", 1)
    assert not sync("colocate", "_unsloth_expert_parallel", None)


def _trl_has_tool_loop():
    try:
        import inspect

        from trl.trainer import grpo_trainer
        loop = inspect.getsource(grpo_trainer.GRPOTrainer._tool_call_loop)
    except Exception:
        return False
    # After `import unsloth` the trainer class may already hold the rewritten loop: ask for the marker.
    return "_unsloth_tool_engine_spans_ranks" in _load()["_unsloth_sync_server_tool_loop"](loop)


@pytest.mark.skipif(not _trl_has_tool_loop(), reason = "needs a TRL (1.2+) with the GRPO tool loop")
@pytest.mark.parametrize(
    "scenario, ep, attr",
    [
        ("uneven", 2, "_unsloth_expert_parallel"),
        ("both", 2, "_unsloth_expert_parallel"),
        ("both", 2, "_unsloth_tensor_parallel"),
        ("uneven", 2, "_unsloth_tensor_parallel"),
        ("uneven", 1, "_unsloth_expert_parallel"),
    ],
)
def test_two_rank_colocated_engine_tool_loop(scenario, ep, attr):
    """A rank with fewer tool rounds keeps joining its peers' engine steps (with no prompts)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, MASTER_ADDR = "127.0.0.1", OMP_NUM_THREADS = "1")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node",
            "2",
            "--master-port",
            str(port),
            str(EP_WORKER),
            "head",
            str(SOURCE_PATH),
            scenario,
            str(ep),
            attr,
        ],
        capture_output = True,
        text = True,
        timeout = 240,
        env = env,
    )
    out = proc.stdout + proc.stderr
    assert f"[head {scenario} ep={ep}] VERDICT PASS" in out, out[-4000:]


@pytest.mark.parametrize(
    "statement",
    [
        # Wrapped across lines (TRL's line length) and with a trailing comment.
        "    sync_processes = self.use_vllm and (\n"
        "        self.vllm_mode == 'server' or self.args.vllm_tensor_parallel_size > 1\n"
        "    )\n",
        "    sync_processes = self.use_vllm and (self.vllm_mode == 'server')  # one engine per rank\n",
        "    sync_processes = (\n"
        "        self.use_vllm  # comment\n"
        "        and self.vllm_mode == 'server'\n"
        "    )  # trailing\n",
    ],
)
def test_trl_sync_processes_any_layout_still_syncs_spanning_engines(statement):
    source = LOOP.replace(
        "    while idxs_with_tool and",
        statement + "    while (idxs_with_tool or sync_processes) and",
    )
    compile(source, "loop", "exec")
    transform = _load()["_unsloth_sync_server_tool_loop"]
    out = transform(source)
    compile(out, "loop", "exec")
    assert out != source and transform(out) == out
    assert statement in out

    def sync(mode, size):
        llm = type("LLM", (), {"_unsloth_tensor_parallel": size})()
        args = type("Args", (), {"vllm_tensor_parallel_size": 1})()
        trainer = type("Tr", (), {"use_vllm": True, "vllm_mode": mode, "args": args})()
        trainer.vllm_generation = type("VG", (), {"llm": llm})()
        local = {"self": trainer}
        exec(
            textwrap.dedent(out.split("    while (idxs_with_tool")[0].split("\n", 1)[1]), {}, local
        )
        return bool(local["sync_processes"])

    assert sync("server", None)
    assert sync("colocate", 2)
    assert not sync("colocate", 1)
