# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""conftest's stub handling: the bitsandbytes reset skips unsloth_zoo's stub, and importorskip counts its stubs as not installed."""

import sys
import types

import pytest

_NAME = "bitsandbytes.optim.optimizer"


class _Noop:
    """Like unsloth_zoo's stub attributes: never None, falsy, and raises when called."""

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Noop()

    def __bool__(self):
        return False

    def __call__(self, *args, **kwargs):
        raise NotImplementedError("bitsandbytes is stubbed out")


class _Manager:
    resets = 0

    def initialize(self):
        self.resets += 1


# Module scope, so the module is in place before conftest's function-scoped reset runs.
@pytest.fixture(scope = "module", params = ["stub", "real"])
def optimizer_module(request):
    module = types.ModuleType(_NAME)
    if request.param == "stub":
        module.IS_UNSLOTH_STUB = True
        module.GlobalOptimManager = _Noop()
    else:
        module.GlobalOptimManager = types.SimpleNamespace(_instance = _Manager())
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, _NAME, module)
        yield module


def test_reset_skips_the_stub_and_resets_a_real_manager(optimizer_module):
    if getattr(optimizer_module, "IS_UNSLOTH_STUB", False):
        return  # reaching the test body means the reset did not call the stub
    assert optimizer_module.GlobalOptimManager._instance.resets == 1


def test_importorskip_takes_the_stub_for_a_missing_package(optimizer_module):
    if getattr(optimizer_module, "IS_UNSLOTH_STUB", False):
        with pytest.raises(pytest.skip.Exception, match = "stub"):
            pytest.importorskip(_NAME)
    else:
        assert pytest.importorskip(_NAME) is optimizer_module


@pytest.mark.parametrize("name", ["triton", "triton.language"])
def test_importorskip_takes_the_triton_stub_for_a_missing_package(monkeypatch, name):
    # The triton stub has no marker: only the package's own name tells it from a real install.
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("unsloth_zoo.stubs.triton_stub"))
    monkeypatch.setitem(sys.modules, "triton.language", types.ModuleType("triton.language"))
    with pytest.raises(pytest.skip.Exception, match = "stub"):
        pytest.importorskip(name)
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    assert pytest.importorskip(name) is sys.modules[name]
