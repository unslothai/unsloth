# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""save.py's bf16-or-f16 choices ask the device-aware probe, not torch.cuda."""

import ast
import os
import types
from pathlib import Path

_SAVE_PY = Path(__file__).resolve().parent.parent.parent / "unsloth" / "save.py"
_UTILS_PY = Path(__file__).resolve().parent.parent.parent / "unsloth" / "models" / "_utils.py"
_SAVE_SOURCE = _SAVE_PY.read_text(encoding = "utf-8")
_UTILS_SOURCE = _UTILS_PY.read_text(encoding = "utf-8")


def _function_source(source, name):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node)
    raise AssertionError(f"{name} not found")


def test_save_py_never_asks_cuda_directly_about_bf16():
    assert "torch.cuda.is_bf16_supported" not in _SAVE_SOURCE
    assert "is_bfloat16_supported" in _SAVE_SOURCE


def test_the_explicit_gguf_hardware_fallback_uses_the_device_probe(monkeypatch):
    namespace = {
        "os": os,
        "is_bfloat16_supported": lambda: False,
    }
    exec(_function_source(_SAVE_SOURCE, "_gguf_drops_bf16"), namespace)
    drops = namespace["_gguf_drops_bf16"]

    monkeypatch.delenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", raising = False)
    assert drops() is False

    monkeypatch.setenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", "1")
    assert drops() is True
    namespace["is_bfloat16_supported"] = lambda: True
    assert drops() is False

    def boom():
        raise RuntimeError("no accelerator here")

    namespace["is_bfloat16_supported"] = boom
    assert drops() is True


def test_the_merged_save_dtype_fallback_uses_the_device_probe():
    source = _function_source(_SAVE_SOURCE, "unsloth_generic_save")
    assert "torch.cuda.is_bf16_supported" not in source
    assert "is_bfloat16_supported()" in source


def test_the_mlx_probe_keeps_the_apple_gpu_family_answer():
    namespace = {
        "DEVICE_TYPE": "mlx",
        "torch": types.SimpleNamespace(
            cuda = types.SimpleNamespace(is_bf16_supported = lambda: True),
        ),
        "zoo_shares_xpu_bf16": lambda: False,
        "_BF16_BY_DEVICE": None,
        "SUPPORTS_BFLOAT16": False,
    }
    exec(_function_source(_UTILS_SOURCE, "is_bfloat16_supported"), namespace)
    assert namespace["is_bfloat16_supported"]() is True

    namespace["torch"].cuda.is_bf16_supported = lambda: False
    assert namespace["is_bfloat16_supported"]() is False
