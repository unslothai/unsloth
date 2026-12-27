# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Qwen3.8-Flash under context parallel: transformers before 5.26 is refused with the version that is needed."""

import sys

import pytest

pytest.importorskip("transformers.models.qwen4_exp", reason = "transformers without qwen4_exp")
pytest.importorskip("peft")


def test_an_older_transformers_is_named_in_the_refusal(monkeypatch):
    from tests.test_qwen4exp_parallel_gloo import build
    from unsloth.context_parallel import _check_cp_model

    model = build()
    modeling = sys.modules[type(model.get_base_model()).__module__]
    if hasattr(modeling, "prepare_compression_groups"):
        _check_cp_model(model, 2, "ulysses")
        for name in ("prepare_compression_groups", "select_compression_indices"):
            monkeypatch.delattr(modeling, name)
    with pytest.raises(NotImplementedError, match = r"needs transformers 5\.26 or newer, not \d"):
        _check_cp_model(model, 2, "ulysses")
