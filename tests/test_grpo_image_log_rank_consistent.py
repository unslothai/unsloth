# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""GRPO's completion-table image gather must be entered by every rank or by none. TRL gathers only on ranks
whose batch has images, so a text-only rank next to an image rank leaves the image rank waiting in
gather_object. The statement is taken from the installed TRL _generate_and_score_completions after
Unsloth's rewrite and run on two gloo ranks on CPU."""

from __future__ import annotations

import ast
import datetime
import importlib.util
import multiprocessing
import os
import tempfile
import textwrap
import types
from collections import defaultdict
from pathlib import Path

import pytest


def test_unsloth_is_this_tree():
    import unsloth.models.rl_replacements as rr
    assert os.path.realpath(rr.__file__).startswith(os.path.realpath(os.getcwd()) + os.sep)


def _trl_function():
    spec = (
        importlib.util.find_spec("trl.trainer.grpo_trainer")
        if importlib.util.find_spec("trl")
        else None
    )
    if spec is None or spec.origin is None:
        pytest.skip("trl is not installed")
    source = Path(spec.origin).read_text(encoding = "utf-8")
    node = next(
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.FunctionDef) and n.name == "_generate_and_score_completions"
    )
    return "    " + ast.get_source_segment(source, node)


def image_log_statement(function):
    """The smallest if-statement holding both the image gather and the _logs image extend."""
    from unsloth.models.rl_replacements import grpo_trainer__generate_and_score_completions

    patched = textwrap.dedent(
        grpo_trainer__generate_and_score_completions("_generate_and_score_completions", function)
    )
    candidates = []
    for node in ast.walk(ast.parse(patched)):
        if isinstance(node, ast.If):
            segment = ast.get_source_segment(patched, node)
            if "gather_object(" in segment and 'self._logs["image' in segment:
                candidates.append(segment)
    if not candidates:
        pytest.skip("this TRL logs no completion-table images")
    return min(candidates, key = len)


def _compile(statement):
    code = "def run(self, images, has_images, prompts, gather_object):\n" + textwrap.indent(
        statement, "    "
    )
    namespace = {}
    exec(code, namespace)
    return namespace["run"]


def _trainer(log_completions = True):
    return types.SimpleNamespace(
        log_completions = log_completions, log_multimodal = True, _logs = defaultdict(list)
    )


def _rank(rank, init_file, statement, queue):
    import torch.distributed as dist
    try:
        dist.init_process_group(
            "gloo",
            init_method = f"file://{init_file}",
            rank = rank,
            world_size = 2,
            timeout = datetime.timedelta(seconds = 4),
        )

        def gather_object(obj):
            out = [None, None]
            dist.all_gather_object(out, obj)
            return [x for part in out for x in part]

        trainer = _trainer()
        prompts = ["a", "b"]
        # Rank 0's batch has images, rank 1's is text only.
        images = [["img0a"], ["img0b"]] if rank == 0 else None
        _compile(statement)(trainer, images, images is not None, prompts, gather_object)
        queue.put((rank, "ok", dict(trainer._logs)))
    except Exception as e:  # a gloo timeout or a closed peer
        queue.put((rank, "error", repr(e)[:200]))


def test_mixed_text_and_image_ranks_do_not_hang():
    statement = image_log_statement(_trl_function())
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    with tempfile.TemporaryDirectory() as d:
        init_file = os.path.join(d, "init")
        procs = [ctx.Process(target = _rank, args = (r, init_file, statement, queue)) for r in range(2)]
        for p in procs:
            p.start()
        results = {}
        for _ in range(2):
            rank, status, payload = queue.get(timeout = 60)
            results[rank] = (status, payload)
        for p in procs:
            p.join(timeout = 30)
            if p.is_alive():
                p.kill()
    assert results[0][0] == "ok" and results[1][0] == "ok", results
    logs = results[0][1]
    key = "images" if "images" in logs else "image"
    rows = logs[key]
    # Rank 0's two image rows, then rank 1's two empty rows: aligned with the four gathered prompts.
    assert len(rows) == 4
    assert rows[:2] == [["img0a"], ["img0b"]]
    assert all(r in (None, []) for r in rows[2:])


def test_no_gather_when_completion_logging_is_off():
    statement = image_log_statement(_trl_function())
    calls = []

    def gather_object(obj):
        calls.append(obj)
        return obj

    trainer = _trainer(log_completions = False)
    _compile(statement)(trainer, [["img"]], True, ["a"], gather_object)
    assert calls == [] and not trainer._logs


def test_text_only_everywhere_adds_no_image_column():
    statement = image_log_statement(_trl_function())
    trainer = _trainer()
    _compile(statement)(trainer, None, False, ["a", "b"], lambda obj: list(obj))
    assert not any(trainer._logs.values())
