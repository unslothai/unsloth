# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao's 8-bit Adam / AdamW: a positive second moment never encodes to zero.

A value far below the largest of its 256-element block rounds to code 0 while its first moment does not. Once its
gradient is 0 (a token absent from the batch), the update is m / eps and throws the weight far off. A checkpoint
written before this has such zeros stored, so they are lifted once before the first step after a load.
"""

import sys

import torch

__all__ = ["floor_torchao_8bit_state"]

_MARK = "_unsloth_v_floor"


def _lift_stored_zeros(optimizer, cls):
    for state in optimizer.state.values():
        m, v = (
            getattr(state.get(k), "_local_tensor", state.get(k)) for k in ("exp_avg", "exp_avg_sq")
        )
        for second in (
            v,
            getattr(state.get("max_exp_avg_sq"), "_local_tensor", state.get("max_exp_avg_sq")),
        ):
            if (
                not isinstance(m, cls)
                or not isinstance(second, cls)
                or m.codes.shape != second.codes.shape
            ):
                continue
            codes = second.codes
            moving = m.qmap.to(codes.device)[m.codes.to(codes.device).long()] != 0
            codes.copy_(torch.where((codes == 0) & moving, 1, codes))


def _lift_after_load(optimizer, cls):
    if optimizer.__dict__.get(_MARK) is not None:
        return
    optimizer.__dict__[_MARK] = False

    def before_step(opt, args, kwargs):
        if not opt.__dict__.get(_MARK):
            opt.__dict__[_MARK] = True
            with torch.no_grad():
                _lift_stored_zeros(opt, cls)

    optimizer.register_step_pre_hook(before_step)
    optimizer.register_load_state_dict_post_hook(lambda opt: opt.__dict__.update({_MARK: False}))


def floor_torchao_8bit_state(optimizer = None):
    """Patch torchao's OptimState8bit, if torchao's optimizers are loaded, and lift the zeros `optimizer` loads from
    an older checkpoint. True when patched. Never imports torchao."""
    module = sys.modules.get("torchao.optim.subclass_8bit")
    cls = getattr(module, "OptimState8bit", None)
    table = getattr(cls, "_ATEN_OP_TABLE", None)
    table = table.get(cls) if isinstance(table, dict) else None
    old = table.get(torch.ops.aten.copy_.default) if isinstance(table, dict) else None
    if old is None:
        return False
    if optimizer is not None and type(optimizer).__name__ in ("Adam8bit", "AdamW8bit"):
        if type(optimizer).__module__.startswith("torchao."):
            _lift_after_load(optimizer, cls)
    if getattr(old, _MARK, False):
        return True

    def copy_(func, types, args, kwargs):
        out = old(func, types, args, kwargs)
        dst, src = args[0], args[1]
        if isinstance(dst, cls) and not dst.signed and not isinstance(src, cls):
            codes = dst.codes
            codes.copy_(torch.where((codes == 0) & (src > 0), 1, codes))
        return out

    setattr(copy_, _MARK, True)
    table[torch.ops.aten.copy_.default] = copy_
    if not hasattr(cls, "_stable_hash_for_caching"):
        # torch reuses compiled steps from its disk cache: one compiled before this patch must not run.
        def _stable_hash_for_caching(self):
            parts = [
                (tuple(t.shape), str(t.dtype), str(t.device)) for t in (self.codes, self.scale)
            ]
            return f"{cls.__qualname__}|v_floor|{self.signed}|{self.dtype}|{parts}"

        cls._stable_hash_for_caching = _stable_hash_for_caching
    return True
