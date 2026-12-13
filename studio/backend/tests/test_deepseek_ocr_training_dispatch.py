# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DeepSeek-OCR training (Torch collator, MLX resize skip) is picked from the loaded architecture."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.inference import model_ids

_TRAINING = Path(__file__).resolve().parents[1] / "core" / "training"


def _model(architectures):
    return SimpleNamespace(config = SimpleNamespace(architectures = architectures))


@pytest.mark.parametrize(
    "architectures, name, expected",
    [
        (["DeepseekOCRForCausalLM"], "deepseek-ai/DeepSeek-OCR", True),
        (["DeepseekOCR2ForCausalLM"], "deepseek-ai/DeepSeek-OCR-2", True),
        # A renamed local copy or fork keeps its architecture.
        (["DeepseekOCR2ForCausalLM"], "/data/models/receipt-reader", True),
        (["DeepseekOCRForCausalLM"], "team/invoice-v3", True),
        # A text model whose name holds both words is not OCR.
        (["LlamaForCausalLM"], "team/deepseek-ocr-notes", False),
        (["DeepseekV3ForCausalLM"], "someone/DeepSeek-V3-ocr-distill", False),
        # No architecture listed: the name still decides, as before.
        (None, "unsloth/DeepSeek-OCR", True),
        ([], "unsloth/Llama-3.2-1B", False),
    ],
)
def test_dispatch_follows_the_architecture(architectures, name, expected):
    assert model_ids.trains_as_deepseek_ocr(_model(architectures), name) is expected


def test_dict_config_and_missing_config():
    assert model_ids.trains_as_deepseek_ocr(
        SimpleNamespace(config = {"architectures": ["DeepseekOCR2ForCausalLM"]}), "x/y"
    )
    assert not model_ids.trains_as_deepseek_ocr(
        SimpleNamespace(config = {"architectures": ["Qwen2ForCausalLM"]}), "x/deepseek-ocr"
    )
    assert model_ids.trains_as_deepseek_ocr(object(), "deepseek-ai/DeepSeek-OCR")
    # mlx-vlm's OCR 2 ModelConfig has no architectures field.
    assert model_ids.trains_as_deepseek_ocr(
        SimpleNamespace(config = SimpleNamespace(model_type = "deepseekocr_2")), "me/receipt-reader"
    )
    assert not model_ids.trains_as_deepseek_ocr(None, None)


def _ocr_flag_sources(path, flag):
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    values = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == flag for t in node.targets)
    ]
    assert values, f"{path.name} no longer sets {flag}"
    return values


@pytest.mark.parametrize(
    "filename, flag",
    [("trainer.py", "is_deepseek_ocr"), ("worker.py", "_is_deepseek_ocr")],
)
def test_training_paths_use_the_architecture_check(filename, flag):
    for value in _ocr_flag_sources(_TRAINING / filename, flag):
        assert (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "trains_as_deepseek_ocr"
        ), ast.unparse(value)
