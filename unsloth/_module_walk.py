# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""list(model.modules()) in a loop instead of nested generators, for code that runs in every step.

torch passes each module up through one generator per level of the tree. A GRPO step switches the model between
generation and training several times and asks all modules a few questions each time: on a small model that was 5% of
the step (Qwen3-0.6B on an RTX 3090). Nothing is remembered between two calls."""

import torch

_Module = torch.nn.Module


def walk_modules(model):
    """The modules of `model` in the order of model.modules(), each once."""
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
            return list(model.modules())  # a class that lists its modules in its own way
    return modules
