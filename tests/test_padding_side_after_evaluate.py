# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""After GRPO or RLOO, evaluate() leaves the padding of the next batch on the left."""

import importlib.util
import os
import re
import subprocess
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.parametrize("outer", [{}, {"padding_side": "right"}])
def test_generate_keeps_the_side_of_the_text_tokenizer_only(outer):
    for name in ("torch", "unsloth_zoo"):
        pytest.importorskip(name)
    from unsloth.models._utils import keep_processor_padding_side

    text = types.SimpleNamespace(padding_side = "right")
    processor = types.SimpleNamespace(tokenizer = text, **outer)
    model = types.SimpleNamespace(_saved_temp_tokenizer = processor)

    def generate(self):
        text.padding_side = processor.padding_side = "left"
        raise ValueError

    with pytest.raises(ValueError):
        keep_processor_padding_side(generate)(model)
    assert (text.padding_side, processor.padding_side) == ("right", "left")


def test_evaluate_keeps_the_padding_side():
    for name in ("torch", "trl"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(reason = f"needs {name}")
    # A real load patches Trainer for the whole process, so it gets its own.
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
    ]
    done = subprocess.run(
        command + [os.path.join(HERE, "_padding_side_after_evaluate_worker.py")],
        cwd = os.path.dirname(HERE),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output[-6000:]
    if not re.search(r"\b[1-9]\d* passed", output):
        pytest.skip(reason = output[-500:])
