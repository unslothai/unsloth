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


def test_start_and_the_nvfp4_install_both_resync():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    colab = (root / "colab.py").read_text()
    assert colab.index("drop_stale_packaging()") < colab.index("from run import run_server")
    nvfp4 = (root / "core/inference/diffusion_nvfp4_install.py").read_text()
    assert "drop_stale_packaging()" in nvfp4[nvfp4.index("def _import_flashinfer") :]
