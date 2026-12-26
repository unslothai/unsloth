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
