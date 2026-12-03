# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A model the capture cannot hook tells the run so, instead of training on with an empty tab."""

import ast
from pathlib import Path

_WORKER = Path(__file__).resolve().parents[1] / "core" / "training" / "worker.py"


def _capture_setup_handler():
    tree = ast.parse(_WORKER.read_text(encoding = "utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and "ActivationCaptureCallback" in ast.unparse(node.body[0]):
            (handler,) = node.handlers
            return handler
    raise AssertionError("activation capture setup block not found in worker.py")


def test_a_failed_capture_setup_warns_the_run():
    handler = _capture_setup_handler()
    puts = [
        call
        for call in ast.walk(handler)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "event_queue.put"
    ]
    assert puts, "the capture setup failure is only logged"
    event = ast.literal_eval(
        ast.unparse(puts[0].args[0]).replace("time.time()", "0")
    )
    assert event["type"] == "warning"
    assert "Interpretability" in event["message"]
