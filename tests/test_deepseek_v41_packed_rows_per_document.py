# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""DeepSeek-V4.1 runs every packed document in its own row (test_deepseek_v41_native.py checks packed documents past
the window match per-document runs), so it declares _unsloth_packed_rows_per_document: GRPO's packed logp path reads
it through the PEFT wrapper and skips its sliding-window length cap."""

import os
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_deepseek_v41_native import _tiny_model  # noqa: E402
from unsloth.models.deepseek_v41 import modeling as dsv41  # noqa: E402


def test_the_model_declares_per_document_packed_rows():
    model = _tiny_model()
    assert dsv41.DeepseekV41PreTrainedModel._unsloth_packed_rows_per_document is True
    assert model._unsloth_packed_rows_per_document is True
    assert model.model._unsloth_packed_rows_per_document is True


def test_the_flag_reaches_through_a_peft_wrapper():
    peft = pytest.importorskip("peft")
    model = _tiny_model()
    wrapped = peft.get_peft_model(
        model, peft.LoraConfig(r = 4, target_modules = ["self_attn.q_a_proj", "self_attn.q_b_proj"])
    )
    assert getattr(wrapped, "_unsloth_packed_rows_per_document", False) is True
