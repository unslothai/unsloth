# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import re
import textwrap
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import unsloth  # noqa: F401
from unsloth.models import rl_replacements as rl

CALL = "_unsloth_same_tool_results("
GROUPED = """
    def _tool_call_loop(self, tool_call_results, idxs_with_tool):
        tool_failure_count = 0
        for idx in range(len(idxs_with_tool)):
            tool_call_results.append([])

        for idx in range(len(idxs_with_tool)):
            idx_with_tool = idxs_with_tool[idx]

            for name, result in tool_call_results[idx]:
                content = result if isinstance(result, list) else str(result)
                tool_message = {"role": "tool", "name": name, "content": content}
        return (
            tool_failure_count,
            tool_message,
        )
"""
BY_ROW = """
    def _tool_call_loop(self, tool_call_results, idxs_with_tool):
        tool_failure_count = 0
        for idx in range(len(idxs_with_tool)):
            for name, result in tool_call_results:
                content = result if isinstance(result, list) else str(result)
                tool_message = {"role": "tool", "name": name, "content": content}
        return tool_failure_count
"""
BY_CALL = """
    def _tool_call_loop(self, tool_calls):
        tool_failure_count = 0
        for name, result in tool_calls:
            tool_message = {"role": "tool", "name": name, "content": str(result)}
        return tool_failure_count
"""


def rewrite(source):
    return rl.grpo_trainer_tp_tool_results("_tool_call_loop", source)


@pytest.mark.parametrize(
    "source, before",
    [
        (GROUPED, "for idx in range(len(idxs_with_tool)):"),
        (BY_ROW, "for name, result in tool_call_results:"),
        (BY_CALL, 'tool_message = {"role"'),
    ],
)
def test_each_loop_of_trl_shares_its_answers_once(source, before):
    done = rewrite(source)
    ast.parse(textwrap.dedent(done))
    lines = done.splitlines()
    (at,) = [i for i, line in enumerate(lines) if CALL in line]
    assert lines[at + 1].strip().startswith(before)
    assert lines[:at] + lines[at + 1 :] == source.splitlines()
    assert ("blocks = False" in lines[at]) == ("isinstance(result, list)" not in source)
    assert rewrite(done) == done


@pytest.mark.parametrize(
    "source",
    [
        GROUPED.replace("idx in range(len(idxs_with_tool))", "idx, _ in enumerate(idxs_with_tool)"),
        GROUPED.replace("for name, result in", "for name, answer in"),
        BY_ROW.replace("for name, result in", "for name, answer in"),
        BY_ROW.replace("tool_failure_count", "failures"),
        re.sub(r"\bresult\b", "answer", BY_CALL),
    ],
)
def test_an_unknown_loop_stays_as_it_is(source):
    assert rewrite(source) == source


@pytest.mark.parametrize("trainer", ["grpo_trainer", "distillation_trainer"])
@pytest.mark.parametrize("concurrent", ["0", "1"])
def test_the_installed_trl_shares_once_after_our_other_rewrites(trainer, concurrent, monkeypatch):
    import importlib
    import inspect

    try:
        source = inspect.getsource(importlib.import_module(f"trl.trainer.{trainer}"))
    except ImportError:
        pytest.skip(f"this TRL has no {trainer}")
    names = [n for n in ast.walk(ast.parse(source)) if getattr(n, "name", "") == "_tool_call_loop"]
    if not names:
        pytest.skip(f"the {trainer} of this TRL runs no tools")
    lines = source.splitlines(keepends = True)
    loop = "".join(lines[names[0].lineno - 1 : names[0].end_lineno])
    monkeypatch.setenv("UNSLOTH_GRPO_CONCURRENT_TOOLS", concurrent)
    for edit in rl.RL_FUNCTIONS[trainer]:
        loop = edit("_tool_call_loop", loop)
    ast.parse(textwrap.dedent(loop))
    assert loop.count(CALL) == 1


def trainer_of(mesh, **given):
    model = torch.nn.Linear(1, 1)
    if mesh is not None:
        model.__dict__["_unsloth_tp_mesh"] = mesh
    accelerator = SimpleNamespace(device = torch.device("cpu"))
    return SimpleNamespace(model = model, accelerator = accelerator, **given)


@pytest.mark.parametrize(
    "given",
    [
        {},
        dict(_unsloth_tensor_parallel = True),  # pipeline stages without tensor parallel
        dict(_unsloth_tensor_parallel = True, use_vllm = True),
        dict(_unsloth_tensor_parallel = True, rollout_func = print),
    ],
)
def test_nothing_is_sent_where_no_peer_shares_the_rollout(given, monkeypatch):
    def send(*args, **kwargs):
        raise AssertionError("sent")

    monkeypatch.setattr(dist, "broadcast_object_list", send)
    results = [[("a", 1)]]
    got, failures = rl._unsloth_same_tool_results(trainer_of(None, **given), results, 2)
    assert got is results and failures == 2 and results == [[("a", 1)]]


class Answer:
    def __init__(self, rank):
        self.rank = rank

    def __str__(self):
        return f"answer of rank {self.rank}"


def _replica_worker(rank, store, out):
    from PIL import Image
    from torch.distributed.device_mesh import init_device_mesh

    dist.init_process_group("gloo", init_method = f"file://{store}", rank = rank, world_size = 4)
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names = ("dp", "tp"))
        trainer = trainer_of(mesh["tp"], _unsloth_tensor_parallel = True)
        share, sent = rl._unsloth_same_tool_results, []
        send = dist.broadcast_object_list
        dist.broadcast_object_list = lambda *a, **k: (sent.append(1), send(*a, **k))[1]
        # Only the first replica calls tools in this round: the second one must not be waited for.
        if rank < 2:
            image = Image.new("RGB", (2, 2), (rank, 0, 0))
            blocks = [dict(type = "image", image = image), dict(type = "text", text = f"{rank}")]
            rows, failed = share(
                trainer, [[("a", Answer(rank)), ("b", None)], [], [("c", blocks)]], rank
            )
            assert rows[:2] == [[("a", "answer of rank 0"), ("b", "None")], []] and failed == 0
            ((name, (picture, text)),) = rows[2]
            assert (
                name == "c"
                and text["text"] == "0"
                and picture["image"].getpixel((0, 0)) == (0, 0, 0)
            )
        root = rank // 2 * 2
        ((name, text),), failed = share(trainer, [("d", [Answer(rank)])], rank, blocks = False)
        assert (name, failed) == ("d", root) and isinstance(text, str)
        texts = [None] * 4
        dist.all_gather_object(texts, text)
        assert texts[0] == texts[1] != texts[2] == texts[3], texts
        assert len(sent) == (2 if rank < 2 else 1)
        torch.save(True, f"{out}/{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_each_replica_shares_only_inside_itself(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    if not dist.is_gloo_available():
        pytest.skip("needs gloo")
    monkeypatch.setenv(
        "UNSLOTH_FORCE_CPU", "1"
    )  # the processes import unsloth again, without a GPU
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    mp.spawn(_replica_worker, args = (tmp_path / "store", tmp_path), nprocs = 4)
    assert len(list(tmp_path.glob("*.pt"))) == 4
