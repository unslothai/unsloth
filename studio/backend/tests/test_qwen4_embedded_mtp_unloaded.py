# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 GGUFs can embed their MTP head (blk.<n_layer>, nextn_predict_layers 1). llama.cpp skips those tensors unless
--spec-type draft-mtp loads them, so a load without MTP must not charge them to the fit."""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_nemotron35_planner import _nextn_gguf  # noqa: E402

from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402


def test_an_embedded_qwen4_head_leaves_the_fit_without_mtp(tmp_path):
    path = _nextn_gguf(tmp_path, "qwen4exp", 1)
    b = LlamaCppBackend(manages_processes = False)
    b._read_gguf_metadata(path)
    assert b._unloaded_nextn_bytes(path) == 4 * (1024 + 2048)


def test_a_qwen4_trunk_without_a_head_discounts_nothing(tmp_path):
    path = _nextn_gguf(tmp_path, "qwen4exp", 0)
    b = LlamaCppBackend(manages_processes = False)
    b._read_gguf_metadata(path)
    assert b._unloaded_nextn_bytes(path) == 0
