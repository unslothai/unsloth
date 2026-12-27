# SPDX-License-Identifier: AGPL-3.0-only
"""torch 2.16's opt-in C++ fake tensors (CPP_FAKETENSOR=1) evade isinstance and the dispatch stack."""

import torch

__all__ = ["cpp_is_fake", "dispatch_modes_active", "is_cpp_fake_tensor"]

cpp_is_fake = torch._C._is_fake_tensor if hasattr(torch._C, "_CppFakeTensorMode") else None
_stack = getattr(torch._C, "_len_torch_dispatch_stack", lambda: 0)


def is_cpp_fake_tensor(x):
    return cpp_is_fake is not None and isinstance(x, torch.Tensor) and cpp_is_fake(x)


if cpp_is_fake is None:
    dispatch_modes_active = _stack
else:
    _get_mode = torch._C._get_dispatch_mode
    _FAKE = torch._C._TorchDispatchModeKey.FAKE

    def dispatch_modes_active():
        return _stack() or int(_get_mode(_FAKE) is not None)
