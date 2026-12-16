# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import types

import utils.stale_packaging as stale


def _fake_packaging(monkeypatch, loaded_version):
    pkg = types.ModuleType("packaging")
    pkg.__version__ = loaded_version
    monkeypatch.setitem(sys.modules, "packaging", pkg)
    monkeypatch.setitem(sys.modules, "packaging.version", types.ModuleType("packaging.version"))
    monkeypatch.setitem(sys.modules, "packaging_extra", types.ModuleType("packaging_extra"))


def test_a_replaced_packaging_is_dropped_so_it_reimports(monkeypatch):
    _fake_packaging(monkeypatch, "26.4")
    monkeypatch.setattr(stale, "version", lambda name: "26.3")
    assert stale.drop_stale_packaging() is True
    assert "packaging" not in sys.modules
    assert "packaging.version" not in sys.modules
    assert "packaging_extra" in sys.modules


def test_a_matching_packaging_is_kept(monkeypatch):
    _fake_packaging(monkeypatch, "26.3")
    monkeypatch.setattr(stale, "version", lambda name: "26.3")
    assert stale.drop_stale_packaging() is False
    assert "packaging.version" in sys.modules


def test_nothing_loaded_is_a_no_op(monkeypatch):
    monkeypatch.delitem(sys.modules, "packaging", raising = False)
    assert stale.drop_stale_packaging() is False


def test_start_resyncs_before_loading_the_backend():
    from pathlib import Path

    colab = (Path(__file__).resolve().parents[1] / "colab.py").read_text()
    start = colab[colab.index("def start(") :]
    # _colab_wants_cloudflare imports main, which binds packaging.version.Version.
    assert start.index("drop_stale_packaging()") < start.index("_colab_wants_cloudflare(")
