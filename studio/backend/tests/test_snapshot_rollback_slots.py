# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""With three or more slots and a model drafter, llama.cpp builds without LLAMA_RS_KEEP_OPEN_CELLS can abort on a
rejected draft of a model that keeps rollback snapshots (Inkling 2, LFM2, Nemotron-H). Studio starts two slots there."""

from __future__ import annotations

import inspect

import pytest

from core.inference import llama_cpp as lc


def _binary(tmp_path, marker: bool):
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF")
    body = b"\0LLAMA_RS_KEEP_OPEN_CELLS\0" if marker else b"\0LLAMA_KV_ROWS_DISABLE\0"
    (tmp_path / "libllama.so").write_bytes(b"\x7fELF" + body)
    return str(server)


def _cap(
    binary,
    arch = "inkling2_loop",
    mode = "dspark",
    **kw,
):
    return lc._snapshot_rollback_slot_cap(binary, arch, mode, env = kw.pop("env", {}), **kw)


@pytest.mark.parametrize("arch", sorted(lc._SNAPSHOT_ROLLBACK_ARCHS))
def test_two_slots_with_a_drafter_on_an_old_build(tmp_path, arch):
    assert _cap(_binary(tmp_path, False), arch) == 2


def test_no_limit_on_a_build_that_keeps_the_snapshots(tmp_path):
    binary = _binary(tmp_path, True)
    assert _cap(binary) is None
    # the switch turns the fix off again
    assert _cap(binary, env = {"LLAMA_RS_KEEP_OPEN_CELLS": "0"}) == 2


@pytest.mark.parametrize("arch", ["qwen4exp", "qwen35moe", "gemma4", "nemochonk", "llama", None])
def test_other_models_keep_their_slots(tmp_path, arch):
    assert _cap(_binary(tmp_path, False), arch) is None


@pytest.mark.parametrize("mode", ["off", "ngram", "auto", None])
def test_no_limit_without_a_model_drafter(tmp_path, mode):
    assert _cap(_binary(tmp_path, False), mode = mode) is None


@pytest.mark.parametrize("mode", ["dspark", "dflash", "eagle3", "mtp", "mtp+ngram"])
def test_every_model_drafter_mode_is_limited(tmp_path, mode):
    assert _cap(_binary(tmp_path, False), mode = mode) == 2


def test_auto_counts_its_own_drafter(tmp_path):
    assert _cap(_binary(tmp_path, False), "nemotron_h", "auto", auto_drafter = True) == 2


def test_the_custom_arguments_name_the_drafter(tmp_path):
    binary = _binary(tmp_path, False)
    for kind in sorted(lc._RS_SEQ_SPEC_TYPES):
        assert _cap(binary, mode = "off", extra_args = ["--spec-type", kind]) == 2, kind
    # they replace Studio's choice, so a lookup alone needs no limit
    assert _cap(binary, mode = "dspark", extra_args = ["--spec-type", "ngram-mod"]) is None


def test_the_limit_lands_before_the_plan_and_leaves_a_user_slot_count():
    src = inspect.getsource(lc.LlamaCppBackend.load_model)
    guard = src.find("n_parallel > _snapshot_slots")
    assert guard != -1
    assert guard < src.find("_effective_ubatch = _ubatch_for_slots(n_parallel)")
    assert "if not _own_slots:" in src[guard : guard + 1200]
