# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import inspect
import socketserver
import sys
import types

import pytest


def _conftest():
    return next(
        module
        for module in list(sys.modules.values())
        if "_loaded_installers" in (getattr(module, "__dict__", None) or {})
    )


@pytest.mark.parametrize("value", ["x" * 40_000, b"y" * 40_000])
def test_a_long_parameter_stays_out_of_the_test_id(request, value):
    assert len(request.node.nodeid) < 300


def test_modules_are_found_by_the_start_and_the_end_of_their_name(monkeypatch):
    find = _conftest()._loaded_modules
    for name in (
        "core.inference.diffusion_memory",
        "copy.core.inference.diffusion_memory",
        "core.inference.diffusion_memory_probe",
        "storage.zz_probe",
        "hub.storage.zz_probe",
        "my_storage.zz_probe",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    assert find("core.inference.diffusion_memory\n") == [
        m for n, m in sys.modules.items() if n.endswith("core.inference.diffusion_memory")
    ]
    by_loop = [m for n, m in sys.modules.items() if n.startswith(("storage.", "hub.storage."))]
    found = find("\nstorage.", "\nhub.storage.")
    assert len(found) == len(by_loop) and {id(m) for m in found} == {id(m) for m in by_loop}
    assert len(found) >= 2


def test_an_installer_is_found_when_it_comes_goes_or_is_replaced(monkeypatch):
    find = _conftest()._loaded_installers

    def installer():
        module = types.ModuleType("zz_installer")
        module._rocm_torch_preferred = module._installed_torch_is_rocm = lambda: None
        return module

    first, second = installer(), installer()
    assert first not in find()
    monkeypatch.setitem(sys.modules, "zz_installer", first)
    assert first in find() and first in find()
    monkeypatch.setitem(sys.modules, "zz_installer", second)
    assert second in find() and first not in find()
    monkeypatch.delitem(sys.modules, "zz_installer")
    assert second not in find()


def test_a_stand_in_server_stops_at_once():
    wait = inspect.signature(socketserver.BaseServer.serve_forever).parameters["poll_interval"]
    assert wait.default <= 0.05
