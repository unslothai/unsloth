# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Test files that switch PyTorch's compiler off and pretend a GPU while they are loaded (tests/version_compat,
tests/vllm_compat): what they changed is put back after loading and applied again only while their own tests run, so
files of other folders in the same pytest run are not affected. The conftest.py of such a folder imports the hook and
the fixture."""

import os
import sys
import types

import pytest

_GONE = object()
_CHANGES = {}  # path of a test file: [(index into _places(), name, value inside)]


def _places():
    """(name, dict to read, function(key, value or _GONE)) of everything _zoo_aggressive_cuda_spoof.apply() and the
    files themselves touch."""

    def attributes(owner):
        def put(key, value):
            if value is _GONE:
                if key in vars(owner):
                    delattr(owner, key)
            else:
                setattr(owner, key, value)

        return put

    def item(module, name):
        def put(key, value):
            mapping = getattr(module, name)  # importing unsloth replaces os.environ
            if value is _GONE:
                mapping.pop(key, None)
            else:
                mapping[key] = value

        return put

    yield dict(os.environ), item(os, "environ")
    torch = sys.modules.get("torch")
    if torch is None:
        return
    yield {k: v for k, v in vars(torch).items() if callable(v)}, attributes(torch)
    for owner in (torch.cuda, sys.modules.get("torch.cuda.memory"), torch.Tensor):
        if owner is not None:
            yield dict(vars(owner)), attributes(owner)
    yield (
        {k: v for k, v in vars(torch._C).items() if k == "_cuda_getCurrentRawStream"},
        attributes(torch._C),
    )
    yield (
        {k: v for k, v in sys.modules.items() if k in ("torch.cuda.nvtx", "torch.cuda.amp")},
        item(sys, "modules"),
    )


def _compiler_as_outside(known):
    """torch._dynamo.config reads TORCH_COMPILE_DISABLE when it is first imported: imported by one of these files, it would
    stay off for the rest of the run."""
    config = sys.modules.get("torch._dynamo.config")
    if config is not None and not known:
        config.disable = os.environ.get("TORCH_COMPILE_DISABLE", "0") == "1"


def _ask_again():
    """Transformers keeps the first answer of its device checks, for example whether the GPU has bf16: it has to ask again
    once the pretended GPU came or went."""
    checks = sys.modules.get("transformers.utils.import_utils")
    for name, check in list(vars(checks).items()) if checks is not None else ():
        if name.startswith("is_torch_") and hasattr(check, "cache_clear"):
            check.cache_clear()


def _of_a_library(value):
    """A submodule that got imported, or a patch by torch or unsloth: applied once per process, so it has to stay."""
    if isinstance(value, types.ModuleType):
        return value.__spec__ is not None
    module = getattr(value, "__module__", None) or ""
    return module.split(".")[0] in ("torch", "unsloth", "unsloth_zoo")


def _difference(before, after):
    changes = []
    for index, ((old, _), (new, _)) in enumerate(zip(before, after)):
        for key in old.keys() | new.keys():
            was, now = old.get(key, _GONE), new.get(key, _GONE)
            if was is now or (isinstance(now, str) and was == now) or _of_a_library(now):
                continue
            changes.append((index, key, now))
    return changes


def _put_back(changes, outside):
    for index, key, _ in changes:
        values, put = outside[index]
        put(key, values.get(key, _GONE))
    if changes:
        _ask_again()


@pytest.hookimpl(hookwrapper = True)
def pytest_make_collect_report(collector):
    if not isinstance(collector, pytest.Module):
        yield
        return
    try:
        import torch  # noqa: F401  (loaded by the file itself, there would be nothing to compare with)
    except Exception:
        pass
    before, known = list(_places()), "torch._dynamo.config" in sys.modules
    yield
    changes = _CHANGES[str(collector.path)] = _difference(before, list(_places()))
    _put_back(changes, before)
    _compiler_as_outside(known)


@pytest.fixture(scope = "module", autouse = True)
def _what_the_file_changed_while_loading(request):
    changes = _CHANGES.get(str(request.path), ())
    known = "torch._dynamo.config" in sys.modules
    outside = list(_places()) if changes else ()
    for index, key, inside in changes:
        outside[index][1](key, inside)
    if changes:
        _ask_again()
    yield
    _put_back(changes, outside)
    _compiler_as_outside(known)
