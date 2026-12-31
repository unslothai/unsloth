# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Radeon gfx110x / gfx115x: a v_dual_* pair can read a stale register, so Triton kernels crash or return wrong numbers.

Unsafe: both halves read different vector registers of one parity in the same operand slot. Newer LLVM does not form
such pairs; here each becomes two instructions. UNSLOTH_TRITON_DUAL_ISSUE_FIX=0 turns this off."""

import functools
import importlib.util
import inspect
import operator
import os
import re
import runpy
import sys

__all__ = ["affected_arch", "enabled", "install", "install_in_torch_compile", "split_unsafe_pairs"]

_PAIR = re.compile(r"^(\s*)v_dual_(\w+)\s+([^:;]*?)\s*::\s*v_dual_(\w+)\s+([^:;]*?)\s*(;.*)?$")
_VGPR = re.compile(r"^v(\d+)$")
# Full wait for all vector register writes; used when a pair cannot be split.
_WAIT = "s_waitcnt_depctr 0xfff"
_E32 = {
    "mov_b32",
    "cndmask_b32",
    "add_f32",
    "sub_f32",
    "subrev_f32",
    "mul_f32",
    "mul_dx9_zero_f32",
    "max_f32",
    "min_f32",
    "fmac_f32",
    "dot2acc_f32_f16",
    "add_nc_u32",
    "lshlrev_b32",
    "and_b32",
}
_LITERAL = {"fmaak_f32", "fmamk_f32"}
_READS_RESULT = {"fmac_f32", "dot2acc_f32_f16"}


def enabled():
    value = os.environ.get("UNSLOTH_TRITON_DUAL_ISSUE_FIX", "1")
    return value.strip().lower() not in ("0", "false", "off", "no")


def affected_arch(arch):
    return str(arch or "").split(":", 1)[0].strip().lower().startswith(("gfx110", "gfx115"))


def _half(name, text):
    ops = [op.strip() for op in text.split(",")]
    if name == "fmamk_f32":  # dst, src0, literal, vsrc1
        slots = (ops[1], ops[3] if len(ops) > 3 else None)
    else:
        slots = (ops[1] if len(ops) > 1 else None, ops[2] if len(ops) > 2 else None)
    return ops, slots


def _register(op):
    match = _VGPR.match(op or "")
    return int(match.group(1)) if match else None


def _unsafe(slots_x, slots_y):
    for x, y in zip(slots_x, slots_y):
        x, y = _register(x), _register(y)
        if x is not None and y is not None and x != y and (x - y) % 2 == 0:
            return True
    return False


def _single(name, text):
    if name in _LITERAL:
        return f"v_{name} {text}"
    if name not in _E32:
        return None
    return f"v_{name}_e32 {text}" + (", vcc_lo" if name == "cndmask_b32" else "")


def split_unsafe_pairs(asm):
    if "v_dual_" not in asm:
        return asm, 0, 0
    lines, split, waits = asm.split("\n"), 0, 0
    for i, line in enumerate(lines):
        match = _PAIR.match(line) if "v_dual_" in line else None
        if match is None:
            continue
        indent, name_x, text_x, name_y, text_y, _ = match.groups()
        (ops_x, slots_x), (ops_y, slots_y) = _half(name_x, text_x), _half(name_y, text_y)
        if not _unsafe(slots_x, slots_y):
            continue
        x, y = _single(name_x, text_x), _single(name_y, text_y)
        reads_x = set(ops_x[1:]) | ({ops_x[0]} if name_x in _READS_RESULT else set())
        reads_y = set(ops_y[1:]) | ({ops_y[0]} if name_y in _READS_RESULT else set())
        if x is None or y is None or (ops_x[0] in reads_y and ops_y[0] in reads_x):
            lines[i] = f"{indent}{_WAIT}\n{line}"
            waits += 1
        else:
            # Both halves read old values: the one whose result the other reads goes last.
            first, last = (y, x) if ops_x[0] in reads_y else (x, y)
            lines[i] = f"{indent}{first}\n{indent}{last}"
            split += 1
    return "\n".join(lines), split, waits


def _names(code):
    inner = (c for c in code.co_consts if inspect.iscode(c))
    return set(code.co_names).union(*map(_names, inner))


def _say_not_repaired(why):
    try:
        import torch
        cards = range(torch.cuda.device_count())
        archs = [
            getattr(torch.cuda.get_device_properties(i), "gcnArchName", "gfx110") for i in cards
        ]
    except Exception:
        archs = ["gfx110"]
    if any(map(affected_arch, archs)):
        print(
            f"Unsloth: Triton kernels are not protected against a fault of this Radeon card ({why}): "
            "they may crash or return wrong numbers. Please update Unsloth or install Triton 3.6."
        )


def install(backend = None):
    """On affected chips the cache key changes too, so kernels compiled before are not reused."""
    if not enabled():
        return False
    try:
        if backend is None:
            from triton.backends import backends
            backend = backends["amd"].compiler
        make, key = backend.make_amdgcn, backend.hash
        if getattr(make, "_unsloth_dual_issue", False):
            return True
        known = list(inspect.signature(make).parameters)[:3] == [
            "src",
            "metadata",
            "options",
        ] and "make_amdgcn" in _names(backend.add_stages.__code__)
    except Exception:
        known = False
    if not known:
        _say_not_repaired("this Triton version builds its machine code in a new way")
        return False

    @functools.wraps(make)
    def make_amdgcn(src, metadata, options, *args, **kwargs):
        asm = make(src, metadata, options, *args, **kwargs)
        if affected_arch(getattr(options, "arch", None)):
            if isinstance(asm, str):
                return split_unsafe_pairs(asm)[0]
            if not said:
                said.append(True)
                _say_not_repaired("this Triton version returns its machine code in a new form")
        return asm

    @functools.wraps(key)
    def hash(self):
        value = key(self)
        return (
            f"{value}-dual-issue-1" if affected_arch(getattr(self.target, "arch", None)) else value
        )

    said = []
    make_amdgcn._unsloth_dual_issue = True
    backend.make_amdgcn = staticmethod(make_amdgcn)
    backend.hash = hash
    return True


class _Later:
    """Unpickles as function(*args)."""

    def __init__(self, function, *args):
        self.call = function, args

    def __reduce__(self):
        return self.call


class _RepairedTask:
    """torch.compile's worker processes never import Unsloth, so the pickled task brings this file's path."""

    def __init__(self, task):
        self.task = task
        functools.update_wrapper(self, task)

    def __call__(self, *args, **kwargs):
        return self.task(*args, **kwargs)

    def __reduce__(self):
        names = _Later(runpy.run_path, os.path.abspath(__file__))
        return functools.partial, (_Later(operator.getitem, names, "_run_repaired"), self.task)


def _run_repaired(task, *args, **kwargs):
    install()
    return task(*args, **kwargs)


def _cache_tagger():
    if "unsloth_zoo" in sys.modules:
        from unsloth_zoo.torch_config import tag_inductor_cache
        return tag_inductor_cache
    # Studio's pictures run without Unsloth: importing unsloth_zoo would change PyTorch for them.
    folder = importlib.util.find_spec("unsloth_zoo").submodule_search_locations[0]
    return runpy.run_path(os.path.join(folder, "torch_config.py"))["tag_inductor_cache"]


def install_in_torch_compile(archs):
    if not enabled() or not any(map(affected_arch, archs)):
        return False
    try:
        from torch._inductor import async_compile

        task = async_compile._worker_compile_triton
        if isinstance(task, _RepairedTask):
            return True
        # torch keeps finished kernels in its own cache, whose key does not see the repair.
        _cache_tagger()("unsloth/dual-issue-1")
    except Exception:
        _say_not_repaired("this PyTorch version compiles its kernels in a new way")
        return False
    async_compile._worker_compile_triton = _RepairedTask(task)
    return True
