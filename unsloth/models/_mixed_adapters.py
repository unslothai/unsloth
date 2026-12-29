# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A batch whose rows use different LoRA adapters: model(..., adapter_names = ["__base__", "default"]) or generate().

PEFT routes the rows with a forward pre-hook on each LoRA layer. Compiled blocks and recorded graphs do not look at
hooks added later, so such a call runs without them. The fused LoRA kernels step aside in _has_multiple_active_adapters.
"""

import contextlib
import functools

__all__ = ["patch_peft_mixed_batches"]


def _uncompiled():
    # unsloth_zoo's forwards set the torch.compile stance themselves, so they need their own switch.
    try:
        from unsloth_zoo.temporary_patches import utils
    except ImportError:
        return contextlib.nullcontext()
    scope = getattr(utils, "uncompiled_in_this_thread", None) or getattr(
        utils, "unsloth_eager_decode", contextlib.nullcontext
    )
    return scope()


def _check_rows(module, args, kwargs):
    module._check_forward_args(*args, **kwargs)


@contextlib.contextmanager
def _mixed_batch(model, hooks):
    from peft.tuners.lora import LoraLayer

    from ._block_compile import graphs_quiet
    from ._decode_graphs import eager_scope

    checks = []
    hooks.__enter__()
    try:
        # unsloth_zoo takes PEFT's check out of the LoRA forwards: too few names would give the other rows no adapter.
        for module in model.modules():
            if isinstance(module, LoraLayer):
                checks.append(module.register_forward_pre_hook(_check_rows, with_kwargs = True))
        with eager_scope(), graphs_quiet(stock = True), _uncompiled():
            yield
    finally:
        for check in checks:
            check.remove()
        # PEFT removes its hooks only when this resumes: after an error they would route every later batch.
        hooks.__exit__(None, None, None)


def patch_peft_mixed_batches():
    from peft.tuners.lora import LoraModel

    original = getattr(LoraModel, "_enable_peft_forward_hooks", None)
    if original is None or getattr(original, "_unsloth_mixed_batches", False):
        return

    @functools.wraps(original)
    def enable_hooks(self, *args, **kwargs):
        hooks = original(self, *args, **kwargs)
        return hooks if kwargs.get("adapter_names") is None else _mixed_batch(self, hooks)

    enable_hooks._unsloth_mixed_batches = True
    LoraModel._enable_peft_forward_hooks = enable_hooks
