# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""On a real AMD APU (ROCm torch), the unmocked detectors route Qwen4's new MTP head to its deeper depth."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_drafter_launch_flags import _backend as _flags_backend  # noqa: E402
from test_qwen4_mtp_draft_depth import Q4, _depth, _head_gguf  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402


def test_a_real_amd_apu_drafts_the_new_head_deeper(tmp_path, monkeypatch):
    if not lc.LlamaCppBackend._amd_apu_wants_unified_memory():
        pytest.skip("needs a visible AMD APU under ROCm torch")
    monkeypatch.delenv(lc._QWEN4_MTP_NEW_HEAD_ENV, raising = False)
    monkeypatch.delenv(lc._QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV, raising = False)
    lc._qwen4_mtp_head_sha256.cache_clear()
    gguf = _head_gguf(tmp_path / "Qwen4-test.gguf")
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    backend._nextn_predict_layers = 1
    assert backend._mtp_draft_gpu_backend("/fake/llama-server") == "unified"
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = Q4,
        model_path = gguf,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert _depth(flags) == lc._qwen4_new_head_draft_n_max()
