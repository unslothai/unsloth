# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""model.modules() as a loop rather than nested generators, which are slow in every GRPO step. Nothing is cached."""

import torch

_Module = torch.nn.Module


def walk_modules(model):
    if not isinstance(model, _Module):
        return list(model.modules())
    seen, modules, stack = set(), [], [model]
    while stack:
        module = stack.pop()
        if module is None or module in seen:
            continue
        seen.add(module)
        modules.append(module)
        children = module._modules
        if children:
            stack.extend(reversed(children.values()))
    for cls in set(map(type, modules)):
        if cls.modules is not _Module.modules or cls.named_modules is not _Module.named_modules:
            return list(model.modules())  # a class lists its own modules: defer to model.modules()
    return modules


def walk_parameters(modules):
    """The parameters of model.parameters(), in its order, from walk_modules(model)."""
    root = modules[0]
    for cls in set(map(type, modules)):
        if (
            cls.parameters is not _Module.parameters
            or cls.named_parameters is not _Module.named_parameters
            or cls._named_members is not _Module._named_members
        ):
            return list(root.parameters())
    seen, parameters = set(), []
    for module in modules:
        for parameter in module._parameters.values():
            if parameter is not None and parameter not in seen:
                seen.add(parameter)
                parameters.append(parameter)
    return parameters


def modules_with(
    modules,
    names,
    ask = True,
):
    """The modules for which hasattr(module, name) holds for one of names. A failing hasattr on a torch module builds
    and raises an error, so modules whose class and own dicts hold none of the names are skipped without asking.
    ask = False keeps the rest without asking: `weight` of a packed layer is a property that decodes the whole weight."""
    plain, found = {}, []
    for module in modules:
        cls = type(module)
        skip = plain.get(cls)
        if skip is None:
            skip = plain[cls] = (
                cls.__getattr__ is _Module.__getattr__
                and cls.__getattribute__ is _Module.__getattribute__
                and not any(hasattr(cls, name) for name in names)
            )
        if skip:
            own = module.__dict__
            for name in names:
                if (
                    name in own
                    or name in own["_parameters"]
                    or name in own["_buffers"]
                    or name in own["_modules"]
                ):
                    found.append(module)
                    break
        elif not ask or any(hasattr(module, name) for name in names):
            found.append(module)
    return found
