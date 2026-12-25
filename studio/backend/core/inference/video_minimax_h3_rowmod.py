# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-row AdaLN modulation and gated residual for MiniMax-H3 blocks via Triton, reading AdaLN rows through
``idx`` instead of ``index_select`` gathers. Bit-identical to eager: each op is fp32 rounded to the activation dtype
with explicit-rounding PTX (no FMA contraction); on ROCm plain fp32 ops built with ``enable_fp_fusion=False`` (every
product is rounded to the activation dtype before its add, so there is nothing to contract either way). Engages per (device, dtype, hidden) only after a bit-exact check and
a timed win; otherwise (and on a first call during CUDA graph capture) the stock math runs."""

from __future__ import annotations

import contextlib
import inspect
import os
import threading
import types
from functools import lru_cache
from typing import Any, Optional

from .rocm_bf16 import is_rocm_torch
from .triton_closure_globals import publishes_closure_globals
from .diffusion_compiling import is_compiling as _thread_compiling
from .diffusion_probe_cache import (
    TRITON_KERNEL_ENVS,
    CardStore,
    RaceRecheck,
    race_clear,
    race_recheck_enabled,
)

ROW_MOD_ENV = "UNSLOTH_H3_ROW_MOD"
ROW_MOD_ROCM_ENV = "UNSLOTH_H3_ROW_MOD_ROCM"
# "0": streamed (offloaded, uncompiled) denoisers keep the stock row ops instead of the fused ones under the hooks.
ROW_MOD_STREAMED_ENV = "UNSLOTH_H3_ROW_MOD_STREAMED"
_FORWARD_MARK = "_unsloth_h3_row_mod"
_HOOK_TARGET_ATTR = "_unsloth_h3_row_mod_hook"
_BLOCK = 1024
_LOCK = threading.Lock()
_VERDICTS: dict = {}
STATS = {"fused": 0, "stock": 0}
# Bump when the check changes in a way the source digest does not see.
_PERSIST_VERSION = 1
PERSIST_SOURCES = ("video_minimax_h3_rowmod.py", "rocm_bf16.py", "triton_closure_globals.py")
_CHECK_ERRORS = [0]  # launch / JIT failure in _check: the verdict is never stored
_ERRORED: set = set()  # keys whose cold probe raised: stock until the next install() probes again
_RECHECK = RaceRecheck()


def row_mod_enabled() -> bool:
    return (os.environ.get(ROW_MOD_ENV) or "1").strip().lower() not in ("0", "off", "false", "no")


def _env_on(name: str) -> bool:
    return (os.environ.get(name) or "1").strip().lower() not in ("0", "off", "false", "no")


def rocm_refused(torch: Any) -> bool:
    """ROCm build with the ROCm form switched off (``UNSLOTH_H3_ROW_MOD_ROCM=0``)."""
    return is_rocm_torch(torch) and not _env_on(ROW_MOD_ROCM_ENV)


def row_mod_streamed_enabled() -> bool:
    return _env_on(ROW_MOD_STREAMED_ENV)


def _launch_opts() -> dict:
    """ROCm launches: the PTX-free form, no FP fusion. CUDA launches are unchanged (inline PTX pins the rounding)."""
    import torch
    return {"HIP": True, "enable_fp_fusion": False} if is_rocm_torch(torch) else {}


def reference_modulate(x: Any, scale: Any, shift: Any, idx: Any) -> Any:
    return x * (1.0 + scale.index_select(0, idx)) + shift.index_select(0, idx)


def reference_gated_residual(residual: Any, gate: Any, out: Any, idx: Any) -> Any:
    return residual + gate.index_select(0, idx) * out


@lru_cache(maxsize = None)
@publishes_closure_globals
def _kernels() -> Any:
    import triton
    import triton.language as tl

    # HIP (constexpr, ROCm launches only): no PTX on AMD, so plain IEEE fp32 ops (round to nearest even) built with
    # enable_fp_fusion=False; the PTX branch is never compiled there. CUDA launches leave HIP at False.
    @triton.jit
    def _mul_rn(a, b, HIP: tl.constexpr):
        if HIP:
            return a * b
        else:
            return tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype = tl.float32, is_pure = True, pack = 1
            )

    @triton.jit
    def _add_rn(a, b, HIP: tl.constexpr):
        if HIP:
            return a + b
        else:
            return tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype = tl.float32, is_pure = True, pack = 1
            )

    @triton.jit(do_not_specialize = ["n_cols", "x_stride", "t_stride"])
    def _modulate_kernel(
        x_ptr,
        scale_ptr,
        shift_ptr,
        idx_ptr,
        y_ptr,
        n_cols,
        x_stride,
        t_stride,
        BLOCK: tl.constexpr,
        HIP: tl.constexpr = False,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n_cols
        t = tl.load(idx_ptr + row).to(tl.int64)
        dt = y_ptr.dtype.element_ty
        x = tl.load(x_ptr + row * x_stride + cols, mask = mask, other = 0.0).to(tl.float32)
        s = tl.load(scale_ptr + t * t_stride + cols, mask = mask, other = 0.0).to(tl.float32)
        sh = tl.load(shift_ptr + t * t_stride + cols, mask = mask, other = 0.0).to(tl.float32)
        one = tl.full([BLOCK], 1.0, tl.float32)
        s1 = _add_rn(s, one, HIP).to(dt).to(tl.float32)
        p = _mul_rn(x, s1, HIP).to(dt).to(tl.float32)
        tl.store(y_ptr + row * n_cols + cols, _add_rn(p, sh, HIP).to(dt), mask = mask)

    @triton.jit(do_not_specialize = ["n_cols", "r_stride", "o_stride", "t_stride"])
    def _gated_residual_kernel(
        r_ptr,
        gate_ptr,
        o_ptr,
        idx_ptr,
        y_ptr,
        n_cols,
        r_stride,
        o_stride,
        t_stride,
        BLOCK: tl.constexpr,
        HIP: tl.constexpr = False,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n_cols
        t = tl.load(idx_ptr + row).to(tl.int64)
        dt = y_ptr.dtype.element_ty
        r = tl.load(r_ptr + row * r_stride + cols, mask = mask, other = 0.0).to(tl.float32)
        g = tl.load(gate_ptr + t * t_stride + cols, mask = mask, other = 0.0).to(tl.float32)
        o = tl.load(o_ptr + row * o_stride + cols, mask = mask, other = 0.0).to(tl.float32)
        p = _mul_rn(g, o, HIP).to(dt).to(tl.float32)
        tl.store(y_ptr + row * n_cols + cols, _add_rn(r, p, HIP).to(dt), mask = mask)

    return _modulate_kernel, _gated_residual_kernel


def _rows(t: Any) -> Optional[tuple]:
    if t.dim() == 3:
        if t.shape[0] != 1:
            return None
        if t.stride(-1) != 1:
            return None
        return int(t.shape[1]), int(t.stride(1))
    if t.dim() == 2 and t.stride(-1) == 1:
        return int(t.shape[0]), int(t.stride(0))
    return None


def _table_ok(table: Any, x: Any) -> bool:
    return (
        table.dim() == 2
        and table.dtype == x.dtype
        and table.device == x.device
        and table.stride(-1) == 1
        and table.shape[-1] == x.shape[-1]
    )


def _eligible(x: Any, idx: Any, *tables: Any) -> bool:
    try:
        import torch
    except Exception:  # noqa: BLE001
        return False
    if type(x) is not torch.Tensor:  # FakeTensor and other subclasses
        return False
    if not (getattr(x, "is_cuda", False) and x.dtype in (torch.bfloat16, torch.float16)):
        return False
    if rocm_refused(torch) or _rows(x) is None:
        return False
    # ROCm: bf16 only (what H3 runs there; fp16 was not proven bit-exact on gfx1151)
    if x.dtype != torch.bfloat16 and is_rocm_torch(torch):
        return False
    if not (idx.dim() == 1 and idx.device == x.device and idx.dtype in (torch.int32, torch.int64)):
        return False
    if idx.shape[0] != _rows(x)[0]:
        return False
    # the kernels read idx[row] at idx_ptr + row and every table at one row stride
    if idx.shape[0] > 1 and idx.stride(0) != 1:
        return False
    if not all(_table_ok(t, x) for t in tables) or len({t.stride(0) for t in tables}) > 1:
        return False
    # no autograd graph for the raw launch: grad-enabled inputs keep the differentiable stock ops
    return not (torch.is_grad_enabled() and any(t.requires_grad for t in (x, *tables)))


def _on_card(t: Any) -> Any:
    """Triton launches on the current device and stream: switch to the operand's card when another one is current
    (a pooled or unpinned render thread on a multi-GPU host). Same card: no switch."""
    import torch

    index = t.device.index
    if index is None or index == torch.cuda.current_device():
        return contextlib.nullcontext()
    return torch.cuda.device(index)


def _launch_modulate(x: Any, scale: Any, shift: Any, idx: Any) -> Any:
    import torch
    import triton

    n_rows, stride = _rows(x)
    n_cols = int(x.shape[-1])
    y = torch.empty(x.shape, dtype = x.dtype, device = x.device)
    if n_rows:
        with _on_card(x):
            _kernels()[0][(n_rows, triton.cdiv(n_cols, _BLOCK))](
                x,
                scale,
                shift,
                idx,
                y,
                n_cols,
                stride,
                scale.stride(0),
                BLOCK = _BLOCK,
                num_warps = 4,
                **_launch_opts(),
            )
    return y


def _launch_gated(residual: Any, gate: Any, out: Any, idx: Any) -> Any:
    import torch
    import triton

    n_rows, r_stride = _rows(residual)
    _, o_stride = _rows(out)
    n_cols = int(residual.shape[-1])
    y = torch.empty(residual.shape, dtype = residual.dtype, device = residual.device)
    if n_rows:
        with _on_card(residual):
            _kernels()[1][(n_rows, triton.cdiv(n_cols, _BLOCK))](
                residual,
                gate,
                out,
                idx,
                y,
                n_cols,
                r_stride,
                o_stride,
                gate.stride(0),
                BLOCK = _BLOCK,
                num_warps = 4,
                **_launch_opts(),
            )
    return y


def _probe(
    device: Any,
    dtype: Any,
    dim: int,
    seed: int,
    rows: int = 389,
    table_rows: int = 6,
) -> tuple:
    import torch

    g = torch.Generator(device = "cpu").manual_seed(seed)
    x = torch.randn(1, rows, dim, generator = g) * torch.exp(torch.randn(1, rows, 1, generator = g) * 3)
    x[0, :3] = 0.0
    x[0, 3] = -0.0
    x[0, 4] *= 1e-30
    full = torch.randn(table_rows, 6 * dim, generator = g) * torch.exp(
        torch.randn(table_rows, 1, generator = g) * 2
    )
    full[0, :dim] = -1.0  # 1 + scale == 0
    idx = torch.randint(0, table_rows, (rows,), generator = g)
    out = torch.randn(1, rows, dim, generator = g) * 4
    x, full, out = (t.to(dtype).to(device) for t in (x, full, out))
    chunks = full.chunk(6, dim = -1)
    return x, chunks, idx.to(device), out


def _race_ms(fn: Any, reps: int = 7) -> float:
    import torch

    for _ in range(2):
        fn()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return sorted(times)[len(times) // 2]


def _check(device: Any, dtype: Any, dim: int) -> dict:
    """Bit-exact check, then the timed race. Optional: any failure in either (an OOM from the probe's own tensors
    on a tightly placed card, a JIT / launch / timing error) keeps the stock math and is never stored."""
    import torch

    exact = True
    ms: dict = {}
    try:
        for seed in (21, 22, 23):
            x, (s0, s1, s2, s3, s4, s5), idx, out = _probe(device, dtype, dim, seed)
            if not torch.equal(
                _launch_modulate(x, s1, s0, idx), reference_modulate(x, s1, s0, idx)
            ):
                exact = False
            if not torch.equal(
                _launch_gated(x, s2, out, idx), reference_gated_residual(x, s2, out, idx)
            ):
                exact = False
            if not exact:
                break
        if exact:
            x, (s0, s1, s2, *_rest), idx, out = _probe(
                device, dtype, dim, 29, rows = 4096, table_rows = 3
            )
            ms["stock"] = _race_ms(
                lambda: (
                    reference_modulate(x, s1, s0, idx),
                    reference_gated_residual(x, s2, out, idx),
                )
            )
            ms["fused"] = _race_ms(
                lambda: (_launch_modulate(x, s1, s0, idx), _launch_gated(x, s2, out, idx))
            )
    except Exception:  # noqa: BLE001 - incl. OutOfMemoryError: the render keeps the stock math, as without the probe
        exact = False
        ms = {}
        _CHECK_ERRORS[0] += 1
    use = bool(exact and ms.get("fused", float("inf")) < 0.98 * ms.get("stock", 0.0))
    return {"exact": exact, "use": use, "ms": {k: round(v, 5) for k, v in ms.items()}}


def _persist_extra() -> dict:
    return {
        "version": _PERSIST_VERSION,
        "env": {k: os.environ.get(k) for k in (ROW_MOD_ENV, ROW_MOD_ROCM_ENV, *TRITON_KERNEL_ENVS)},
    }


_STORE = CardStore("h3_rowmod", PERSIST_SOURCES, extra = _persist_extra)


def _stored(index: int, slot: str) -> Optional[dict]:
    got = _STORE.get(index, slot)
    if not isinstance(got, dict):
        return None
    exact, use, ms = got.get("exact"), got.get("use"), got.get("ms")
    if not (isinstance(exact, bool) and isinstance(use, bool) and isinstance(ms, dict)):
        return None
    if exact and not race_clear(ms.get("fused"), ms.get("stock")):
        return None
    if use != bool(exact and ms["fused"] < 0.98 * ms["stock"]):
        return None
    return {"exact": exact, "use": use, "ms": dict(ms)}


def _storable(found: Any) -> bool:
    if not isinstance(found, dict) or not isinstance(found.get("exact"), bool):
        return False
    ms = found.get("ms") or {}
    return not found["exact"] or race_clear(ms.get("fused"), ms.get("stock"))


def _persisted_check(index: int, device: Any, dtype: Any, dim: int) -> dict:
    slot = f"{dtype}|{int(dim)}"
    try:
        found = _stored(index, slot)
    except Exception:  # noqa: BLE001 - a malformed stored entry is a miss
        found = None
    if found is None:
        errors = _CHECK_ERRORS[0]
        found = _check(device, dtype, dim)
        if _CHECK_ERRORS[0] == errors:
            if _lost_exact(found) and race_recheck_enabled():
                return {**found, "use": True, "recheck": True}
            if _storable(found):
                _STORE.put(index, slot, found)
    return found


def _lost_exact(found: Any) -> bool:
    return bool(isinstance(found, dict) and found.get("exact") is True and not found.get("use"))


def _recheck(key: tuple, x: Any, found: dict) -> dict:
    import torch
    if not _RECHECK.due(key):
        return found
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return found
        with _LOCK:
            found = _VERDICTS.get(key, found)
            if not (found.get("recheck") and _RECHECK.due(key)):
                return found
            errors = _CHECK_ERRORS[0]
            again = _check(x.device, x.dtype, int(x.shape[-1]))
            if _CHECK_ERRORS[0] != errors:
                _RECHECK.clear(key)
                _ERRORED.add(key)
                _VERDICTS[key] = again
                return again
            if _lost_exact(again) and _RECHECK.lost_again(key):
                again = {**again, "use": True, "recheck": True}
            else:
                _RECHECK.clear(key)
                if _storable(again):
                    _STORE.put(key[0], f"{key[1]}|{key[2]}", again)
            _VERDICTS[key] = again
            return again


def verdict(x: Any) -> Optional[dict]:
    """``_check`` cached per (device, dtype, hidden size); None while capturing a CUDA graph before it ran."""
    import torch

    index = x.device.index if x.device.index is not None else torch.cuda.current_device()
    key = (index, x.dtype, int(x.shape[-1]))
    found = _VERDICTS.get(key)
    if found is not None:
        if _RECHECK and found.get("recheck"):
            return _recheck(key, x, found)
        return found
    # capture query reads the current device: ask on the operand's card
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        with _LOCK:
            found = _VERDICTS.get(key)
            if found is None:
                errors = _CHECK_ERRORS[0]
                found = _persisted_check(index, x.device, x.dtype, int(x.shape[-1]))
                if found.get("recheck") and not _RECHECK.arm(key):
                    found = {k: v for k, v in found.items() if k != "recheck"}
                    found["use"] = False
                _VERDICTS[key] = found
                if _CHECK_ERRORS[0] != errors:
                    _ERRORED.add(key)
    return found


def _launch_failed(x: Any, exc: BaseException) -> None:
    """A fused launch raised (e.g. a JIT on a cold Triton cache behind a stored winner): stock for this key until
    the next install(). OOM propagates as from the stock math."""
    import torch

    if isinstance(exc, torch.OutOfMemoryError):
        raise exc
    index = x.device.index if x.device.index is not None else torch.cuda.current_device()
    with _LOCK:
        key = (index, x.dtype, int(x.shape[-1]))
        _VERDICTS[key] = {"exact": False, "use": False, "ms": {}}
        _ERRORED.add(key)


def _raw_launch_blind() -> bool:
    try:
        from .diffusion_native_w8a8_cuda import eager_traced
        return eager_traced()
    except Exception:  # noqa: BLE001
        return True


def _use(x: Any, idx: Any, *tables: Any) -> bool:
    if not row_mod_enabled() or _raw_launch_blind():
        return False
    if not _eligible(x, idx, *tables):
        return False
    v = verdict(x)
    return bool(v and v["use"])


def _tracing() -> bool:
    """Under torch.compile the stock math is traced as is: no ``STATS`` counters (a changing Python int is a
    recompile guard) and no cold ``verdict`` probe (its lock and timing cannot be traced)."""
    try:
        return _thread_compiling()
    except Exception:  # noqa: BLE001
        return False


def modulate(x: Any, scale: Any, shift: Any, idx: Any) -> Any:
    if _tracing():
        return reference_modulate(x, scale, shift, idx)
    if _use(x, idx, scale, shift):
        try:
            y = _launch_modulate(x, scale, shift, idx)
        except Exception as exc:  # noqa: BLE001
            _launch_failed(x, exc)
        else:
            STATS["fused"] += 1
            return y
    STATS["stock"] += 1
    return reference_modulate(x, scale, shift, idx)


def _grad_on() -> bool:
    import torch
    return torch.is_grad_enabled()


def gated_residual(residual: Any, gate: Any, out: Any, idx: Any) -> Any:
    if _tracing():
        return reference_gated_residual(residual, gate, out, idx)
    if (
        out.dtype == residual.dtype
        and out.shape == residual.shape
        and _rows(out) is not None
        and not (out.requires_grad and _grad_on())
        and _use(residual, idx, gate)
    ):
        try:
            y = _launch_gated(residual, gate, out, idx)
        except Exception as exc:  # noqa: BLE001
            _launch_failed(residual, exc)
        else:
            STATS["fused"] += 1
            return y
    STATS["stock"] += 1
    return reference_gated_residual(residual, gate, out, idx)


def _row_mod_block_forward(
    self: Any,
    hidden_states: Any,
    temb: Any,
    adaln_indices: Any,
    rotary_emb: Any,
    attention_mask: Any = None,
) -> Any:
    """The stock MiniMax-H3 block forward with the two row ops routed through ``modulate`` / ``gated_residual``."""
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)

    residual = hidden_states
    norm_hidden_states = modulate(self.norm1(hidden_states), scale_msa, shift_msa, adaln_indices)
    attn_output = self.attn(norm_hidden_states, rotary_emb, attention_mask)
    del norm_hidden_states
    hidden_states = gated_residual(residual, gate_msa, attn_output, adaln_indices)
    del attn_output

    residual = hidden_states
    norm_hidden_states = modulate(self.norm2(hidden_states), scale_mlp, shift_mlp, adaln_indices)
    ff_output = self.ff(norm_hidden_states)
    del norm_hidden_states
    hidden_states = gated_residual(residual, gate_mlp, ff_output, adaln_indices)

    return hidden_states


# The stock block forward this replaces, op for op (whitespace-normalised source of its body).
_STOCK_BODY = (
    "shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)",
    "residual = hidden_states",
    "norm_hidden_states = self.norm1(hidden_states)",
    "norm_hidden_states = norm_hidden_states * ( 1.0 + scale_msa.index_select(0, adaln_indices) ) + "
    "shift_msa.index_select(0, adaln_indices)",
    "attn_output = self.attn(norm_hidden_states, rotary_emb, attention_mask)",
    "hidden_states = residual + gate_msa.index_select(0, adaln_indices) * attn_output",
    "residual = hidden_states",
    "norm_hidden_states = self.norm2(hidden_states)",
    "norm_hidden_states = norm_hidden_states * ( 1.0 + scale_mlp.index_select(0, adaln_indices) ) + "
    "shift_mlp.index_select(0, adaln_indices)",
    "ff_output = self.ff(norm_hidden_states)",
    "hidden_states = residual + gate_mlp.index_select(0, adaln_indices) * ff_output",
    "return hidden_states",
)


def _body_statements(fn: Any) -> Optional[tuple]:
    import ast
    import textwrap

    try:
        src = textwrap.dedent(inspect.getsource(fn))
        node = ast.parse(src).body[0]
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(node, ast.FunctionDef):
        return None
    params = [a.arg for a in node.args.args]
    if params != ["self", "hidden_states", "temb", "adaln_indices", "rotary_emb", "attention_mask"]:
        return None
    out = []
    lines = src.splitlines()
    for stmt in node.body:
        if isinstance(stmt, ast.Expr) and isinstance(getattr(stmt, "value", None), ast.Constant):
            continue
        text = " ".join(" ".join(lines[stmt.lineno - 1 : stmt.end_lineno]).split())
        out.append(text)
    return tuple(out)


def _norm(s: str) -> str:
    return " ".join(s.replace("(", " ( ").replace(")", " ) ").split())


def matches_stock_block(block: Any) -> bool:
    """True when the block's class forward is the stock MiniMax-H3 block forward, statement for statement."""
    for name in ("adaln_proj", "norm1", "norm2", "attn", "ff"):
        if not hasattr(block, name):
            return False
    body = _body_statements(type(block).forward)
    if body is None:
        return False
    return tuple(_norm(s) for s in body) == tuple(_norm(s) for s in _STOCK_BODY)


def _is_stock_bound_forward(fn: Any, block: Any) -> bool:
    return (
        getattr(fn, "__func__", None) is type(block).forward
        and getattr(fn, "__self__", None) is block
    )


def _hook_forward_target(block: Any) -> Optional[Any]:
    import functools

    registry = getattr(block, "_diffusers_hook", None)
    fn_refs = list(getattr(registry, "_fn_refs", None) or ())
    if not fn_refs:
        return None
    fwd = block.__dict__.get("forward")
    if not isinstance(fwd, functools.partial):
        return None
    closure = getattr(getattr(fwd, "func", None), "__closure__", None) or ()
    if not any(cell.cell_contents is fn_refs[-1] for cell in closure):
        return None
    if any(getattr(ref, "original_forward", None) is not None for ref in fn_refs):
        return None
    return next(
        (ref for ref in fn_refs if _is_stock_bound_forward(getattr(ref, "forward", None), block)),
        None,
    )


def install(transformer: Any, logger: Any = None) -> int:
    with _LOCK:
        for key in _ERRORED:
            _VERDICTS.pop(key, None)
        _ERRORED.clear()
    if not row_mod_enabled():
        return 0
    try:
        import torch
        if rocm_refused(torch) or not torch.cuda.is_available():
            return 0
        import triton
    except Exception:  # noqa: BLE001
        return 0
    # a ``triton`` stub without ``jit`` (e.g. some Windows ROCm installs) is not Triton
    if not callable(getattr(triton, "jit", None)):
        return 0
    streamed_ok = row_mod_streamed_enabled()
    n = 0
    hooked = 0
    for block in getattr(transformer, "transformer_blocks", ()) or ():
        if block.__dict__.get(_FORWARD_MARK):
            continue
        if "forward" in block.__dict__:
            if not streamed_ok:
                continue
            target = _hook_forward_target(block)
            if target is None or not matches_stock_block(block):
                continue
            original = target.forward
            target.forward = types.MethodType(_row_mod_block_forward, block)
            block.__dict__[_HOOK_TARGET_ATTR] = (target, original)
            block.__dict__[_FORWARD_MARK] = True
            n += 1
            hooked += 1
            continue
        if not matches_stock_block(block):
            continue
        block.forward = types.MethodType(_row_mod_block_forward, block)
        block.__dict__[_FORWARD_MARK] = True
        n += 1
    if n and logger is not None:
        suffix = f" ({hooked} below offload hooks)" if hooked else ""
        logger.info(
            "video.h3_rowmod: per-row AdaLN modulation + gated residual without gathers on %d blocks%s",
            n,
            suffix,
        )
    return n


def uninstall(transformer: Any) -> int:
    n = 0
    for block in getattr(transformer, "transformer_blocks", ()) or ():
        if block.__dict__.pop(_FORWARD_MARK, None):
            saved = block.__dict__.pop(_HOOK_TARGET_ATTR, None)
            if saved is not None:
                target, original = saved
                if (
                    getattr(getattr(target, "forward", None), "__func__", None)
                    is _row_mod_block_forward
                ):
                    target.forward = original
                # a removed offload hook hands its forward (the row-op form) back to the block itself
                if (
                    getattr(block.__dict__.get("forward"), "__func__", None)
                    is _row_mod_block_forward
                ):
                    block.__dict__.pop("forward", None)
            else:
                block.__dict__.pop("forward", None)
            n += 1
    return n
