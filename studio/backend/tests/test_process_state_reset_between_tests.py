# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

dispatch = pytest.importorskip("diffusers.models.attention_dispatch")

pytestmark = pytest.mark.xdist_group("process_state_reset_between_tests")

_SEEN: dict = {}


def test_a_test_leaves_another_backend_active():
    registry = dispatch._AttentionBackendRegistry
    _SEEN["inherited"] = registry._active_backend
    _SEEN["other"] = (
        dispatch.AttentionBackendName.NATIVE
        if registry._active_backend == dispatch.AttentionBackendName._NATIVE_CUDNN
        else dispatch.AttentionBackendName._NATIVE_CUDNN
    )
    registry.set_active_backend(_SEEN["other"])
    assert registry.get_active_backend()[0] == _SEEN["other"]


def test_the_next_test_starts_on_the_backend_it_inherited():
    assert _SEEN, "test_a_test_leaves_another_backend_active must run first, on this worker"
    assert dispatch._AttentionBackendRegistry._active_backend == _SEEN["inherited"]


def test_a_test_leaves_dynamo_suppressing_errors():
    import torch._dynamo

    cfg = torch._dynamo.config
    _SEEN["suppress_errors"] = cfg.suppress_errors
    _SEEN["recompile_limit"] = getattr(cfg, "recompile_limit", None)
    cfg.suppress_errors = (
        not cfg.suppress_errors
    )  # the trainer's compile step sets it this way, no restore
    if hasattr(cfg, "recompile_limit"):
        cfg.recompile_limit = cfg.recompile_limit + 56


def test_the_next_test_starts_with_dynamo_as_it_found_it():
    import torch._dynamo

    assert (
        "suppress_errors" in _SEEN
    ), "test_a_test_leaves_dynamo_suppressing_errors must run first, on this worker"
    cfg = torch._dynamo.config
    assert cfg.suppress_errors == _SEEN["suppress_errors"]
    assert getattr(cfg, "recompile_limit", None) == _SEEN["recompile_limit"]
