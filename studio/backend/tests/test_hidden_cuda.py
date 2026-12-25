# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A process that runs on the CPU gets no NVIDIA GPU, on Windows too: its driver reads an empty mask as no mask."""

import ast
import importlib
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]


@pytest.fixture(params = [("win32", "-1"), ("linux", ""), ("darwin", "")], ids = lambda p: p[0])
def value(request, monkeypatch):
    monkeypatch.setattr(sys, "platform", request.param[0])
    return request.param[1]


def test_the_value(value):
    from utils.hidden_cuda import hidden_cuda
    assert hidden_cuda() == value


def test_audio_on_the_cpu(value):
    from core.inference.audio_device import mask_accelerators_for_cpu_audio

    env = {"CUDA_VISIBLE_DEVICES": "0"}
    mask_accelerators_for_cpu_audio(env)
    assert env == {"CUDA_VISIBLE_DEVICES": value, "HIP_VISIBLE_DEVICES": "-1"}


def test_no_place_in_studio_hides_cuda_with_an_empty_text():
    """Every one of them goes through hidden_cuda()."""
    found = []
    for path in BACKEND.rglob("*.py"):
        if "tests" in path.relative_to(BACKEND).parts or "CUDA_VISIBLE_DEVICES" not in (
            text := path.read_text(encoding = "utf-8", errors = "replace")
        ):
            continue
        for node in ast.walk(ast.parse(text)):
            pairs = []
            if isinstance(node, ast.Assign):
                pairs = [
                    (t.slice, node.value) for t in node.targets if isinstance(t, ast.Subscript)
                ]
            elif isinstance(node, ast.Dict):
                pairs = list(zip(node.keys, node.values))
            elif isinstance(node, ast.Call):
                pairs = [(ast.Constant(k.arg), k.value) for k in node.keywords]
                if (
                    getattr(node.func, "attr", "") in ("setdefault", "putenv")
                    and len(node.args) == 2
                ):
                    pairs.append(tuple(node.args))
            for key, val in pairs:
                if (
                    getattr(key, "value", None) == "CUDA_VISIBLE_DEVICES"
                    and getattr(val, "value", None) == ""
                ):
                    found.append(f"{path.relative_to(BACKEND)}:{node.lineno}")
    assert found == []


@pytest.mark.parametrize(
    "module",
    ["core.training.token_preview", "core.rag.embed_llama_server", "core.systemone.native_worker"],
)
def test_the_users_of_it_import(module):
    assert importlib.import_module(module)
