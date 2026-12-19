# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NemoChonk draft-mtp is slower than no speculation on current llama.cpp, so Auto keeps ngram-mod."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import core.inference.llama_cpp as lc  # noqa: E402
from test_nemochonk_mtp_prebuilt_guard import _R14_1, _install, _resolver, _spec  # noqa: E402

_FIXED = {"published_repo": "unslothai/llama.cpp", "release_tag": "b13171-mix-ed41b12"}


@pytest.mark.parametrize("marker", [_FIXED, _R14_1, {}])
def test_auto_keeps_ngram_mod_on_a_fixed_build(monkeypatch, marker):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    _install(monkeypatch, marker, fixed_lib = True)
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "ngram-mod"
    assert backend.spec_fallback_reason == "mla_mtp_disabled"


def test_auto_without_ngram_mod_runs_no_speculation(monkeypatch):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    _install(monkeypatch, _FIXED, fixed_lib = True)
    backend = _resolver(monkeypatch, ngram = False)
    assert _spec(backend) is None
    assert backend.spec_fallback_reason == "mla_mtp_disabled"


@pytest.mark.parametrize("value", ["1", "true", "on"])
def test_env_restores_auto_mtp(monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_AUTO_MTP", value)
    _install(monkeypatch, _FIXED, fixed_lib = True)
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "draft-mtp"
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize(
    ("mode", "spec_type"), [("mtp", "draft-mtp"), ("mtp+ngram", "ngram-mod,draft-mtp")]
)
def test_forced_mtp_still_engages(monkeypatch, mode, spec_type):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    _install(monkeypatch, _FIXED, fixed_lib = True)
    backend = _resolver(monkeypatch)
    assert _spec(backend, mode) == spec_type


@pytest.mark.parametrize("arch", ["qwen4exp", "qwen35moe", "deepseek41"])
def test_other_archs_are_untouched(monkeypatch, arch):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    backend = _resolver(monkeypatch, arch = arch)
    assert backend._auto_mtp_slower_than_ngram() is False


def test_policy_helper(monkeypatch):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    assert lc._slow_arch_mtp_auto_enabled() is False
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_AUTO_MTP", "0")
    assert lc._slow_arch_mtp_auto_enabled() is False
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_AUTO_MTP", "1")
    assert lc._slow_arch_mtp_auto_enabled() is True
