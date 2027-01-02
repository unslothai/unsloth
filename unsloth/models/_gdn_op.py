# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""fla chunk_gated_delta_rule as opaque op (training backward) so DeltaNet compiles as one graph."""

import functools
import inspect
import os
import sys
import types
from typing import Optional

import torch
import torch.nn.functional as F
from torch.autograd.graph import saved_tensors_hooks

try:
    from ..out_of_memory import out_of_memory_errors
except ImportError:  # loaded by its path, without the package

    def out_of_memory_errors():
        return torch.cuda.OutOfMemoryError


try:
    from ..kernels import dequant_cache as _dequant_cache
except ImportError:
    _dequant_cache = types.SimpleNamespace(KEEPING = [False])


def _causal_depthwise_conv(
    x,
    weight,
    dilation = 1,
    seq_idx = None,
):
    """Un-cast accumulator (fp32 or wider); not conv1d: Inductor's conv backward recompiles per sequence length."""
    seq_len, padding = x.shape[-1], (weight.shape[-1] - 1) * dilation
    acc = torch.promote_types(torch.promote_types(x.dtype, weight.dtype), torch.float32)
    xp = F.pad(x, (padding, 0)).to(acc)
    w = weight.to(acc)
    if seq_idx is None:
        out = xp[:, :, 0:seq_len] * w[:, 0, None]
        for j in range(1, weight.shape[-1]):
            out = out + xp[:, :, j * dilation : j * dilation + seq_len] * w[:, j, None]
        return out
    sp = F.pad(seq_idx.to(torch.int64), (padding, 0), value = -1)
    cur = sp[:, padding:]
    out = torch.zeros_like(xp[:, :, :seq_len])
    for j in range(weight.shape[-1]):
        o = j * dilation
        same = (sp[:, o : o + seq_len] == cur).unsqueeze(1)
        out = out + xp[:, :, o : o + seq_len] * w[:, j, None] * same
    return out


# Zoo's Triton conv as an opaque op: traced F.conv1d is ~1.8x slower.
_CONV_OK = {}
_ZOO_CONV = [None]


def _zoo_conv():
    try:
        from unsloth_zoo.temporary_patches import gdn_causal_conv1d as zoo_conv
    except Exception:
        return None
    if not all(hasattr(zoo_conv, name) for name in ("_launch_fwd", "_launch_bwd", "_eligible")):
        return None
    return zoo_conv


try:
    # Channel-last (B, T, D) I/O: (B, D, T) made Inductor copy transposes around the op.
    @torch.library.custom_op("unsloth::gdn_causal_conv1d", mutates_args = ())
    def _conv(x: torch.Tensor, weight: torch.Tensor, silu: bool) -> torch.Tensor:
        with torch.cuda.device(x.device):
            return _zoo_conv()._launch_fwd(x, weight, None, "silu" if silu else None)

    @_conv.register_fake
    def _conv_fake(x, weight, silu):
        return x.new_empty(x.shape)

    @torch.library.custom_op("unsloth::gdn_causal_conv1d_bwd", mutates_args = ())
    def _conv_bwd(
        x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, silu: bool, need_dw: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.cuda.device(x.device):
            dx, dw, _ = _zoo_conv()._launch_bwd(
                x, weight, None, dy, "silu" if silu else None, True, need_dw, False
            )
        return dx, dw if need_dw else weight.new_empty(0)

    @_conv_bwd.register_fake
    def _conv_bwd_fake(x, weight, dy, silu, need_dw):
        return x.new_empty(x.shape), torch.empty_like(weight) if need_dw else weight.new_empty(0)

    def _conv_setup(ctx, inputs, output):
        x, weight, silu = inputs
        ctx.save_for_backward(x, weight)
        ctx.silu = silu

    def _conv_backward(ctx, dy):
        x, weight = ctx.saved_tensors
        need_dw = ctx.needs_input_grad[1]
        dx, dw = _conv_bwd(x, weight, dy.contiguous(), ctx.silu, need_dw)
        return dx, dw if need_dw else None, None

    _conv.register_autograd(_conv_backward, setup_context = _conv_setup)
except Exception:
    _conv = None


try:

    @torch.library.custom_op("unsloth::gdn_causal_conv1d_seq_idx", mutates_args = ())
    def _conv_seq_idx(
        x: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor, silu: bool
    ) -> torch.Tensor:
        with torch.cuda.device(x.device):
            return _zoo_conv()._launch_fwd(x, weight, None, "silu" if silu else None, seq_idx)

    @_conv_seq_idx.register_fake
    def _conv_seq_idx_fake(x, weight, seq_idx, silu):
        return x.new_empty(x.shape)

    @torch.library.custom_op("unsloth::gdn_causal_conv1d_seq_idx_bwd", mutates_args = ())
    def _conv_seq_idx_bwd(
        x: torch.Tensor,
        weight: torch.Tensor,
        seq_idx: torch.Tensor,
        dy: torch.Tensor,
        silu: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.cuda.device(x.device):
            dx, dw, _ = _zoo_conv()._launch_bwd(
                x,
                weight,
                None,
                dy,
                "silu" if silu else None,
                True,
                need_dw,
                False,
                seq_idx = seq_idx,
            )
        return dx, dw if need_dw else weight.new_empty(0)

    @_conv_seq_idx_bwd.register_fake
    def _conv_seq_idx_bwd_fake(x, weight, seq_idx, dy, silu, need_dw):
        return (
            x.new_empty(x.shape),
            torch.empty_like(weight) if need_dw else weight.new_empty(0),
        )

    def _conv_seq_idx_setup(ctx, inputs, output):
        x, weight, seq_idx, silu = inputs
        ctx.save_for_backward(x, weight, seq_idx)
        ctx.silu = silu

    def _conv_seq_idx_backward(ctx, dy):
        x, weight, seq_idx = ctx.saved_tensors
        need_dw = ctx.needs_input_grad[1]
        dx, dw = _conv_seq_idx_bwd(x, weight, seq_idx, dy.contiguous(), ctx.silu, need_dw)
        return dx, dw if need_dw else None, None, None

    _conv_seq_idx.register_autograd(_conv_seq_idx_backward, setup_context = _conv_seq_idx_setup)
except Exception:
    _conv_seq_idx = None


def _conv_self_check(device, dtype):
    zoo_conv = _zoo_conv()
    if _conv is None or zoo_conv is None or not hasattr(zoo_conv, "triton_causal_conv1d"):
        return False
    if os.environ.get("UNSLOTH_BLOCK_GDN_CONV", "triton").strip().lower() == "torch":
        return False
    try:
        if zoo_conv._disabled() or getattr(zoo_conv, "_broken", False):
            return False
    except Exception:
        return False
    _ZOO_CONV[0] = zoo_conv
    gen = torch.Generator(device = device).manual_seed(0)
    x = torch.randn(2, 96, 80, device = device, dtype = dtype, generator = gen)
    w = torch.randn(96, 4, device = device, dtype = dtype, generator = gen)
    dy = torch.randn(2, 96, 80, device = device, dtype = dtype, generator = gen)
    ok = True
    for silu, train_w in ((True, True), (False, True), (True, False)):
        ins = [x.clone().requires_grad_(), w.clone().requires_grad_(train_w)]
        ref = zoo_conv.triton_causal_conv1d(*ins, None, "silu" if silu else None)
        ref_g = torch.autograd.grad(ref, ins[: 1 + train_w], dy)
        ins2 = [x.transpose(1, 2).contiguous().requires_grad_(), w.clone().requires_grad_(train_w)]
        out = _conv(*ins2, silu)
        got_g = torch.autograd.grad(out, ins2[: 1 + train_w], dy.transpose(1, 2).contiguous())
        ok = (
            ok
            and torch.equal(out, ref.transpose(1, 2))
            and torch.equal(got_g[0], ref_g[0].transpose(1, 2))
            # Weight grads: allclose only; tile reduction order follows x's layout.
            and (not train_w or torch.allclose(got_g[1], ref_g[1], rtol = 1e-5, atol = 1e-5))
        )
    if ok and _conv_seq_idx is not None:
        seq_idx = torch.tensor(
            [[0] * 31 + [1] * 29 + [2] * 20, [0] * 17 + [1] * 63],
            device = device,
            dtype = torch.int32,
        )
        for silu, train_w in ((True, True), (False, False)):
            ins = [x.clone().requires_grad_(), w.clone().requires_grad_(train_w)]
            ref = zoo_conv.triton_causal_conv1d(*ins, None, "silu" if silu else None, seq_idx)
            ref_g = torch.autograd.grad(ref, ins[: 1 + train_w], dy)
            ins2 = [
                x.transpose(1, 2).contiguous().requires_grad_(),
                w.clone().requires_grad_(train_w),
            ]
            out = _conv_seq_idx(*ins2, seq_idx, silu)
            got_g = torch.autograd.grad(out, ins2[: 1 + train_w], dy.transpose(1, 2).contiguous())
            ok = (
                ok
                and torch.equal(out, ref.transpose(1, 2))
                and torch.equal(got_g[0], ref_g[0].transpose(1, 2))
                and (not train_w or torch.allclose(got_g[1], ref_g[1], rtol = 1e-5, atol = 1e-5))
            )
    return ok


def conv_self_check(device, dtype):
    key = (torch.device(device), dtype)
    if key not in _CONV_OK:
        _CONV_OK[key] = False
        try:
            # Own hooks: a non-reentrant checkpoint's would pack the check's tensors.
            with (
                torch.inference_mode(False),
                torch.enable_grad(),
                saved_tensors_hooks(lambda t: t.detach(), lambda t: t),
            ):
                _CONV_OK[key] = bool(_conv_self_check(device, dtype))
        except out_of_memory_errors():
            _CONV_OK.pop(key, None)
            raise
        except Exception:
            _CONV_OK[key] = False
    return _CONV_OK[key]


def valid_seq_idx(x, seq_idx):
    return (
        isinstance(seq_idx, torch.Tensor)
        and isinstance(x, torch.Tensor)
        and x.dim() == 3
        and seq_idx.dim() == 2
        and tuple(seq_idx.shape) == (x.shape[0], x.shape[-1])
        and not seq_idx.dtype.is_floating_point
        and not seq_idx.dtype.is_complex
        and seq_idx.dtype is not torch.bool
    )


def conv_op_ready(
    x,
    weight,
    bias,
    activation,
    seq_idx = None,
):
    """x is (B, D, T). The op calls zoo's launcher directly, so zoo's _eligible must also pass."""
    zoo_conv = _ZOO_CONV[0]
    if seq_idx is not None and (_conv_seq_idx is None or not valid_seq_idx(x, seq_idx)):
        return False
    return bool(
        zoo_conv is not None
        and bias is None
        and _CONV_OK.get((x.device, x.dtype), False)
        and (
            zoo_conv._eligible(x, weight, None, activation)
            if seq_idx is None
            else zoo_conv._eligible(x, weight, None, activation, seq_idx)
        )
    )


_FLA = None


def _check_context():
    # saved_tensors_hooks may pack the check's tensors; detach so a failed check leaves no cycle.
    return saved_tensors_hooks(lambda t: t.detach(), lambda t: t)


def _check_inputs(make_inputs):
    with torch.inference_mode(False), torch.no_grad():
        return [t.detach().clone() for t in make_inputs()]


def _fla_ops(make_inputs, packed = False):
    """Runs fla's Function first on real shapes, so fla pins the autotune configs the stock path would pick."""
    global _FLA
    if _FLA is None:
        _FLA = False
        try:
            import fla.ops.gated_delta_rule.chunk as C

            fns = (
                C.chunk_gated_delta_rule_fwd,
                C.chunk_gated_delta_rule_bwd,
                C.l2norm_fwd,
                C.l2norm_bwd,
            )
            inputs = _check_inputs(make_inputs)
            with torch.inference_mode(False), torch.enable_grad(), _check_context():
                _FLA = fns
                if packed:
                    _VARLEN[0] = bool(_self_check_varlen(*inputs))
                    # A failed packed check says nothing about dense, so check it too.
                    if not _VARLEN[0]:
                        _DENSE[0] = bool(_self_check(*inputs))
                    _FLA = fns if (_VARLEN[0] or _DENSE[0]) else False
                else:
                    _DENSE[0] = bool(_self_check(*inputs))
                    _FLA = fns if _DENSE[0] else False
                    # Packed (padding-free) batches: B = 1 plus cu_seqlens.
                    _VARLEN[0] = bool(_FLA) and _self_check_varlen(*inputs)
        except out_of_memory_errors():
            # Transient: check again on the next call instead of keeping the slow path.
            _FLA, _VARLEN[0], _DENSE[0] = None, False, None
            raise
        except Exception:
            _FLA = False
            _VARLEN[0] = False
            _DENSE[0] = False
    return _FLA


_DENSE = [None]


def dense_pending() -> bool:
    return bool(_FLA) and _DENSE[0] is None


def dense_ok(make_inputs = None) -> bool:
    if make_inputs is not None and dense_pending():
        _DENSE[0] = False
        try:
            inputs = _check_inputs(make_inputs)
            with torch.inference_mode(False), torch.enable_grad(), _check_context():
                _DENSE[0] = bool(_self_check(*inputs))
        except out_of_memory_errors():
            _DENSE[0] = None
            raise
        except Exception:
            _DENSE[0] = False
    return bool(_FLA) and bool(_DENSE[0])


_VARLEN = [False]


def varlen_ok() -> bool:
    return _VARLEN[0]


# inspect.signature is slow and would run on every packed fwd / bwd / recompute call.
@functools.lru_cache(maxsize = None)
def _takes_chunk_indices(fn):
    return "chunk_indices" in inspect.signature(fn).parameters


def _varlen_kwargs(fn, cu_seqlens):
    """cu_seqlens (+ the chunk_indices fla's Function derives from it) for fla's fwd / bwd."""
    if cu_seqlens is None:
        return {}
    kwargs = {"cu_seqlens": cu_seqlens}
    if _takes_chunk_indices(fn):
        from fla.ops.utils.index import prepare_chunk_indices
        kwargs["chunk_indices"] = prepare_chunk_indices(cu_seqlens, 64)
    return kwargs


def _chunk_meta(q, k, v, g):
    # (qn, q_rstd, kn, k_rstd, g_cumsum, A), as fla 0.5 allocates them; A is per value head [B, T, HV, 64].
    return (
        (q.shape, q.dtype),
        (q.shape[:-1], torch.float32),
        (k.shape, k.dtype),
        (k.shape[:-1], torch.float32),
        (g.shape, torch.float32),
        ((*v.shape[:-1], 64), k.dtype),
    )


# Inductor/AOTAutograd disk caches key on the op name: rename the op on every fake meta change.
try:

    @torch.library.custom_op("unsloth::qwen3_5_gdn_chunk_v2", mutates_args = ())
    def _gdn_chunk(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        kept = (
            None
            if not _dequant_cache.KEEPING[0]
            else _dequant_cache._KEPT.take(
                "linear_attention",
                [tuple(v.shape)] + [tuple(shape) for shape, _ in _chunk_meta(q, k, v, g)],
                q.dtype,
            )
        )
        if kept is not None:
            return tuple(t.read() for t in kept)
        fwd, _, l2_fwd, _ = _FLA
        q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
        with torch.cuda.device(q.device):
            qn, q_rstd = l2_fwd(q)
            kn, k_rstd = l2_fwd(k)
            # (g, o, A, final_state, initial_state, g_input), plus intermediate states h on fla main (#1731).
            res = fwd(
                q = qn,
                k = kn,
                v = v,
                g = g,
                beta = beta,
                scale = scale,
                initial_state = None,
                output_final_state = False,
                **_varlen_kwargs(fwd, cu_seqlens),
            )
            g_cum, o, A = res[0], res[1], res[2]
        # Fake metas are contiguous; keep the real outputs the same.
        out = tuple(t.contiguous() for t in (o.to(q.dtype), qn, q_rstd, kn, k_rstd, g_cum, A))
        if _dequant_cache.KEEPING[0]:
            _dequant_cache._KEPT.keep("linear_attention", out)
        return out

    @_gdn_chunk.register_fake
    def _gdn_chunk_fake(
        q,
        k,
        v,
        g,
        beta,
        scale,
        cu_seqlens = None,
    ):
        o = v.new_empty(v.shape, dtype = q.dtype)
        return (o,) + tuple(
            q.new_empty(shape, dtype = dtype) for shape, dtype in _chunk_meta(q, k, v, g)
        )

    @torch.library.custom_op("unsloth::qwen3_5_gdn_chunk_bwd", mutates_args = ())
    def _gdn_chunk_bwd(
        qn: torch.Tensor,
        q_rstd: torch.Tensor,
        kn: torch.Tensor,
        k_rstd: torch.Tensor,
        v: torch.Tensor,
        g_cum: torch.Tensor,
        beta: torch.Tensor,
        A: torch.Tensor,
        do: torch.Tensor,
        scale: float,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, bwd, _, l2_bwd = _FLA
        v, beta, do = v.contiguous(), beta.contiguous(), do.contiguous()
        with torch.cuda.device(qn.device):
            # (dq, dk, dv, db, dg, dh0, dA_log, ddt_bias): positional, so a longer return keeps working.
            res = bwd(
                q = qn,
                k = kn,
                v = v,
                g = g_cum,
                beta = beta,
                A = A,
                scale = scale,
                initial_state = None,
                do = do,
                dht = None,
                **_varlen_kwargs(bwd, cu_seqlens),
            )
            dq, dk, dv, db, dg = res[:5]
            dq = l2_bwd(qn, q_rstd, dq)
            dk = l2_bwd(kn, k_rstd, dk)
        out = (
            dq.to(qn.dtype),
            dk.to(kn.dtype),
            dv.to(v.dtype),
            dg.to(g_cum.dtype),
            db.to(beta.dtype),
        )
        return tuple(t.contiguous() for t in out)

    @_gdn_chunk_bwd.register_fake
    def _gdn_chunk_bwd_fake(
        qn,
        q_rstd,
        kn,
        k_rstd,
        v,
        g_cum,
        beta,
        A,
        do,
        scale,
        cu_seqlens = None,
    ):
        return tuple(qn.new_empty(t.shape, dtype = t.dtype) for t in (qn, kn, v, g_cum, beta))

    def _gdn_chunk_setup(ctx, inputs, output):
        q, k, v, g, beta, scale = inputs[:6]
        cu_seqlens = inputs[6] if len(inputs) > 6 else None
        _, qn, q_rstd, kn, k_rstd, g_cum, A = output
        ctx.save_for_backward(qn, q_rstd, kn, k_rstd, v, g_cum, beta, A, cu_seqlens)
        ctx.scale = scale
        ctx.dtypes = (q.dtype, k.dtype, g.dtype)

    def _gdn_chunk_backward(ctx, do, *_):
        *saved, cu_seqlens = ctx.saved_tensors
        saved = [t.contiguous() for t in saved]
        dq, dk, dv, dg, db = _gdn_chunk_bwd(*saved, do.contiguous(), ctx.scale, cu_seqlens)
        q_dtype, k_dtype, g_dtype = ctx.dtypes
        return dq.to(q_dtype), dk.to(k_dtype), dv, dg.to(g_dtype), db, None, None

    _gdn_chunk.register_autograd(_gdn_chunk_backward, setup_context = _gdn_chunk_setup)
except Exception:
    _gdn_chunk = None


# fla's float32 kernels fault on ROCm gfx11, so zoo's pure-torch path runs inside an opaque op.
_FP32_FNS = sys.modules.setdefault(
    "unsloth._gdn_fp32_registry", types.ModuleType("unsloth._gdn_fp32_registry")
).__dict__.setdefault("fns", [])


def fp32_fn_id(fn):
    for index, known in enumerate(_FP32_FNS):
        if known is fn:
            return index
    _FP32_FNS.append(fn)
    return len(_FP32_FNS) - 1


def _fp32_scan(fn_id, q, k, v, g, beta, cu_seqlens):
    kwargs = {"use_qk_l2norm_in_kernel": True}
    if cu_seqlens is not None:
        kwargs["cu_seqlens"] = cu_seqlens
    return _FP32_FNS[fn_id](q, k, v, g, beta, **kwargs)[0]


# Backward calls that had to run the torch path again (the forward's autograd graph was not kept).
_FP32_RECOMPUTES = [0]


@functools.lru_cache(maxsize = 1)
def _edge_outputs():
    # torch.autograd.grad takes a GradientEdge as an output from torch 2.5.
    try:
        with _autograd_inside_op():
            x = torch.ones(2, requires_grad = True)
            edge = torch.autograd.graph.get_gradient_edge((x * 2.0).clone())
            (grad,) = torch.autograd.grad(edge, x, torch.ones(2))
        return bool(torch.equal(grad, torch.full((2,), 2.0)))
    except Exception:
        return False


def _autograd_inside_op():
    # A custom op's body excludes the autograd keys; recording a graph needs an eager dispatch state back.
    import contextlib

    C = torch._C
    exclude = C._dispatch_tls_local_exclude_set()
    keep = C.DispatchKeySet(C.DispatchKey.Undefined)
    for name in dir(C.DispatchKey):
        key = getattr(C.DispatchKey, name)
        if name.startswith("Autocast") and isinstance(key, C.DispatchKey) and exclude.has(key):
            keep = keep | C.DispatchKeySet(key)
    stack = contextlib.ExitStack()
    stack.enter_context(C._ForceDispatchKeyGuard(C._dispatch_tls_local_include_set(), keep))
    stack.enter_context(torch.enable_grad())
    return stack


try:

    @torch.library.custom_op("unsloth::qwen3_5_gdn_fp32_torch", mutates_args = ())
    def _gdn_fp32(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        fn_id: int,
        keep: int,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not keep:
            with torch.no_grad():
                return _fp32_scan(fn_id, q, k, v, g, beta, cu_seqlens).contiguous()
        # Record the autograd graph once and hang it on the output, so backward needs no second forward.
        ins = [t.detach().requires_grad_() for t in (q, k, v, g, beta)]
        with _autograd_inside_op():
            ref = _fp32_scan(fn_id, *ins, cu_seqlens)
        # Backward may get a new tensor object over the same storage, so the graph hangs on the storage.
        if _edge_outputs() and ref._base is None and ref.is_contiguous():
            out = ref.detach()
            handle = torch.autograd.graph.get_gradient_edge(ref)
        else:
            out = ref.detach().clone(memory_format = torch.contiguous_format)
            handle = ref
        del ref
        out.untyped_storage()._unsloth_fp32_graph = (handle, ins)
        return out

    @_gdn_fp32.register_fake
    def _gdn_fp32_fake(
        q,
        k,
        v,
        g,
        beta,
        fn_id,
        keep,
        cu_seqlens = None,
    ):
        return v.new_empty(v.shape, dtype = q.dtype)

    @torch.library.custom_op("unsloth::qwen3_5_gdn_fp32_torch_bwd", mutates_args = ())
    def _gdn_fp32_bwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        o: torch.Tensor,
        do: torch.Tensor,
        fn_id: int,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        graph = o.untyped_storage().__dict__.pop("_unsloth_fp32_graph", None)
        if graph is not None:
            out, ins = graph
        else:
            _FP32_RECOMPUTES[0] += 1
            ins = [t.detach().requires_grad_() for t in (q, k, v, g, beta)]
            with _autograd_inside_op():
                out = _fp32_scan(fn_id, *ins, cu_seqlens)
        graph = None
        with _autograd_inside_op():
            grads = list(torch.autograd.grad(out, ins, do, allow_unused = True))
        del out
        # Drop each gradient once converted: at most one layout copy and its source are alive together.
        for i, t in enumerate(ins):
            grad, grads[i] = grads[i], None
            grads[i] = (torch.zeros_like(t) if grad is None else grad.to(t.dtype)).contiguous()
            del grad
        return tuple(grads)

    @_gdn_fp32_bwd.register_fake
    def _gdn_fp32_bwd_fake(
        q,
        k,
        v,
        g,
        beta,
        o,
        do,
        fn_id,
        cu_seqlens = None,
    ):
        return tuple(t.new_empty(t.shape) for t in (q, k, v, g, beta))

    def _gdn_fp32_setup(ctx, inputs, output):
        q, k, v, g, beta, fn_id = inputs[:6]
        cu_seqlens = inputs[7] if len(inputs) > 7 else None
        ctx.save_for_backward(q, k, v, g, beta, output, cu_seqlens)
        ctx.fn_id = fn_id

    def _gdn_fp32_backward(ctx, do):
        q, k, v, g, beta, o, cu_seqlens = ctx.saved_tensors
        grads = _gdn_fp32_bwd(q, k, v, g, beta, o, do.contiguous(), ctx.fn_id, cu_seqlens)
        return (*grads, None, None, None)

    _gdn_fp32.register_autograd(_gdn_fp32_backward, setup_context = _gdn_fp32_setup)
except Exception:
    # Re-imported module: the op from the first import still runs, on the shared registry.
    try:
        _gdn_fp32 = getattr(torch.ops.unsloth, "qwen3_5_gdn_fp32_torch", None)
    except Exception:
        _gdn_fp32 = None


def _self_check(q, k, v, g, beta):
    """Opaque op vs fla's own autograd.Function: outputs, fake metas and grads bit-equal."""
    if _gdn_chunk is None or not q.is_cuda:
        return False
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    # Private generator: the default one feeds LoRA dropout, which checkpoint recompute replays.
    gen = torch.Generator(device = v.device).manual_seed(0)
    do = torch.randn(v.shape, dtype = v.dtype, device = v.device, generator = gen)
    ins = [t.contiguous().requires_grad_() for t in (q, k, v, g, beta)]
    ref, _ = chunk_gated_delta_rule(*ins, use_qk_l2norm_in_kernel = True)
    ref_g = torch.autograd.grad(ref, ins, do)
    ins2 = [t.detach().clone().requires_grad_() for t in ins]
    out = _gdn_chunk(*ins2, q.shape[-1] ** -0.5)
    got_g = torch.autograd.grad(out[0], ins2, do)
    metas = [(o.shape, o.dtype) for o in out[1:]]
    want = [(torch.Size(s), d) for s, d in _chunk_meta(q, k, v, g)]
    return (
        metas == want
        and torch.equal(out[0], ref)
        and all(torch.equal(a, b) for a, b in zip(got_g, ref_g))
    )


def _self_check_varlen(q, k, v, g, beta):
    """Packed batch: bit-equal to fla's Function; False if fla's fwd / bwd lack cu_seqlens."""
    if _gdn_chunk is None or not q.is_cuda:
        return False
    fwd, bwd, _, _ = _FLA
    for fn in (fwd, bwd):
        if "cu_seqlens" not in inspect.signature(fn).parameters:
            return False
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    B, T = q.shape[0], q.shape[1]
    flat = [t.reshape(1, B * T, *t.shape[2:]) for t in (q, k, v, g, beta)]
    total = B * T
    # Uneven documents, one shorter than a chunk and one crossing a chunk edge.
    cuts = sorted({0, min(17, total), min(total // 2 + 5, total), total})
    cu_seqlens = torch.tensor(cuts, device = q.device, dtype = torch.int32)
    gen = torch.Generator(device = v.device).manual_seed(1)
    do = torch.randn(flat[2].shape, dtype = v.dtype, device = v.device, generator = gen)
    ins = [t.contiguous().requires_grad_() for t in flat]
    ref, _ = chunk_gated_delta_rule(*ins, use_qk_l2norm_in_kernel = True, cu_seqlens = cu_seqlens)
    ref_g = torch.autograd.grad(ref, ins, do)
    ins2 = [t.detach().clone().requires_grad_() for t in ins]
    out = _gdn_chunk(*ins2, flat[0].shape[-1] ** -0.5, cu_seqlens)
    got_g = torch.autograd.grad(out[0], ins2, do)
    metas = [(o.shape, o.dtype) for o in out[1:]]
    want = [(torch.Size(s), d) for s, d in _chunk_meta(*flat[:4])]
    return (
        metas == want
        and torch.equal(out[0], ref)
        and all(torch.equal(a, b) for a, b in zip(got_g, ref_g))
    )
