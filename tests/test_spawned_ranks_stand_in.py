# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A process multiprocessing spawns from a test has the same bitsandbytes as the test: the package or the stand-in."""

import multiprocessing

import pytest

bnb = pytest.importorskip("bitsandbytes")


def _which(queue):
    import bitsandbytes
    queue.put(getattr(bitsandbytes, "__unsloth_shim__", False))


def test_a_spawned_process_has_the_bitsandbytes_of_the_test():
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target = _which, args = (queue,))
    process.start()
    process.join(120)
    assert process.exitcode == 0
    assert queue.get(timeout = 10) == getattr(bnb, "__unsloth_shim__", False)
