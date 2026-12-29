# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""After SFT and for_inference, a batch of prompts is padded on the left again."""

import importlib.util
import os
import re
import subprocess
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _model(processor, **config):
    torch = pytest.importorskip("torch")
    model = torch.nn.Module()
    model.config = types.SimpleNamespace(**config)
    model._saved_temp_tokenizer = processor
    return model


def _processor(side, **inner):
    text = types.SimpleNamespace(padding_side = side, **inner)
    return types.SimpleNamespace(padding_side = "left", tokenizer = text)


@pytest.mark.parametrize("loader", ["FastModel", "FastLanguageModel"])
def test_modes_switch_the_text_tokenizer(loader):
    # Without unsloth_zoo, unsloth has no loaders.
    for name in ("torch", "unsloth_zoo"):
        pytest.importorskip(name)
    loader = getattr(pytest.importorskip("unsloth"), loader)

    def sides(processor, **config):
        model, found = _model(processor, **config), []
        for switch in (loader.for_inference, loader.for_inference, loader.for_training):
            switch(model)
            found.append(processor.tokenizer.padding_side)
        assert "_unsloth_training_padding_side" not in vars(processor.tokenizer)
        return found

    assert sides(_processor("right")) == ["left", "left", "right"]
    assert sides(_processor("left")) == ["left", "left", "left"]
    assert sides(_processor("right"), is_encoder_decoder = True) == ["right"] * 3
    assert sides(_processor("right", _unsloth_keep_padding_side = True)) == ["right"] * 3

    # A processor without a tokenizer, and one whose tokenizer has no side (tiktoken, mistral-common).
    for processor in (
        types.SimpleNamespace(padding_side = "right"),
        types.SimpleNamespace(padding_side = "right", tokenizer = object()),
    ):
        model = _model(processor)
        loader.for_inference(model)
        assert processor.padding_side == "left"
        loader.for_training(model)
        assert processor.padding_side == "right"


def test_prompts_after_sft_are_padded_on_the_left():
    for name in ("torch", "torchvision", "trl"):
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
        command + [os.path.join(HERE, "_padding_side_after_sft_worker.py")],
        cwd = os.path.dirname(HERE),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output[-6000:]
    if not re.search(r"\b[1-9]\d* passed", output):
        pytest.skip(reason = output[-500:])
