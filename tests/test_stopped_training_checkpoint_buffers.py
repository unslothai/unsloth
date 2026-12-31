# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""train() stopped by Ctrl-C or an error frees the smart checkpointing buffers, and the next run counts its layers anew."""

from __future__ import annotations

import functools
import os
import re
import types

import pytest

import unsloth  # noqa: F401
from unsloth.models import _utils, rl
from unsloth_zoo import gradient_checkpointing as zoo_gc


def _wrapped(run, reset):
    source = open(rl.__file__, encoding = "utf-8").read()
    body = source[source.index("def prepare_for_training_mode(f):") :]
    body = body[: re.search(r"\n    return wrapper\n", body).end()]
    scope = dict(functools = functools, os = os, _unsloth_reset_stray_compile_cache = lambda self: None)
    scope["reset_unsloth_gradient_checkpointing_buffers"] = reset
    exec(body, scope)
    return scope["prepare_for_training_mode"](run)


def _trainer():
    return types.SimpleNamespace(model = None, args = types.SimpleNamespace())


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError, SystemExit])
@pytest.mark.parametrize(
    "resets, wanted",
    [
        ([None], 1),
        ([RuntimeError("reset failed")], 1),
        ([KeyboardInterrupt(), None], 2),
        ([KeyboardInterrupt()] * 3, 3),
    ],
)
def test_a_stopped_run_frees_the_buffers_and_keeps_its_error(monkeypatch, error, resets, wanted):
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    stop, calls = error("stopped"), []

    def reset():
        calls.append(1)
        outcome = resets[len(calls) - 1]
        if outcome is not None:
            raise outcome

    def run(self):
        raise stop

    trainer = _trainer()
    with pytest.raises(error) as caught:
        _wrapped(run, reset)(trainer)
    assert caught.value is stop and len(calls) == wanted
    assert not hasattr(trainer, "_unsloth_training_completed")


def test_several_processes_do_not_wait_for_the_gpu_after_an_error(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    calls = []

    def run(self):
        raise RuntimeError("one rank failed")

    with pytest.raises(RuntimeError, match = "one rank failed"):
        _wrapped(run, lambda: calls.append(1))(_trainer())
    assert calls == []


def test_a_finished_run_resets_once(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    calls, trainer = [], _trainer()
    assert _wrapped(lambda self: "metrics", lambda: calls.append(1))(trainer) == "metrics"
    assert calls == [1] and trainer._unsloth_training_completed


@pytest.mark.parametrize("unfinished", [0, 7])
def test_the_next_run_starts_an_unfinished_count_again(monkeypatch, unfinished):
    calls = []
    monkeypatch.setattr(zoo_gc, "CURRENT_GC_INDEX", unfinished, raising = False)
    monkeypatch.setattr(
        zoo_gc, "reset_unsloth_gradient_checkpointing_buffers", lambda: calls.append(1)
    )
    # The entry every Trainer.train() passes, plain Transformers included.
    _utils._unsloth_reset_stray_compile_cache(types.SimpleNamespace(model = types.SimpleNamespace()))
    assert len(calls) == (unfinished > 0)
