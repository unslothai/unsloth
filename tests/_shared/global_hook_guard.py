# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Before torch 2.11, Dynamo imports a hook's module by name; orphaned global hooks break torch.compile."""

from __future__ import annotations

import functools
import importlib.util
import sys
import types

_REGISTRIES = (
    ("torch.optim.optimizer", "_global_optimizer_pre_hooks"),
    ("torch.optim.optimizer", "_global_optimizer_post_hooks"),
    ("torch.nn.modules.module", "_global_forward_pre_hooks"),
    ("torch.nn.modules.module", "_global_forward_hooks"),
    ("torch.nn.modules.module", "_global_backward_pre_hooks"),
    ("torch.nn.modules.module", "_global_backward_hooks"),
    ("torch.nn.modules.module", "_global_module_registration_hooks"),
    ("torch.nn.modules.module", "_global_parameter_registration_hooks"),
    ("torch.nn.modules.module", "_global_buffer_registration_hooks"),
)


def _function_of(hook):
    for _ in range(8):
        if isinstance(hook, types.FunctionType):
            return hook
        if isinstance(hook, types.MethodType):
            hook = hook.__func__
        elif isinstance(hook, functools.partial):
            hook = hook.func
        else:
            call = getattr(type(hook), "__call__", None)
            return call if isinstance(call, types.FunctionType) else None
    return None


_MISSING = object()


def _importable(name: str) -> bool:
    module = sys.modules.get(name, _MISSING)
    if module is not _MISSING:
        return module is not None
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _orphan_module(hook) -> str | None:
    fn = _function_of(hook)
    if fn is None:
        return None
    name = fn.__globals__.get("__name__")
    if not isinstance(name, str) or name.startswith("namedtuple_"):
        return None
    return None if _importable(name) else name


def _drop_companion_state(module_name: str, attr: str, key, registry) -> None:
    module = sys.modules.get(module_name)
    if attr == "_global_forward_hooks":
        for companion in (
            "_global_forward_hooks_always_called",
            "_global_forward_hooks_with_kwargs",
        ):
            extra = getattr(module, companion, None)
            if isinstance(extra, dict):
                extra.pop(key, None)
    elif (
        attr == "_global_backward_hooks"
        and not registry
        and hasattr(module, "_global_is_full_backward_hook")
    ):
        module._global_is_full_backward_hook = None


def remove_orphan_hooks() -> list[str]:
    found = []
    for module_name, attr in _REGISTRIES:
        registry = getattr(sys.modules.get(module_name), attr, None)
        if not isinstance(registry, dict):
            continue
        for key, hook in list(registry.items()):
            orphan = _orphan_module(hook)
            if orphan is None:
                continue
            fn = _function_of(hook)
            where = f"{fn.__code__.co_filename}:{fn.__code__.co_firstlineno}"
            found.append(f"{attr}: {fn.__qualname__} from module {orphan!r} ({where})")
            registry.pop(key, None)
            _drop_companion_state(module_name, attr, key, registry)
    return found
