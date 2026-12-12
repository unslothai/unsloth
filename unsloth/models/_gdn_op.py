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


def _causal_depthwise_conv(
    x,
    weight,
    dilation = 1,
):
    """Un-cast accumulator (fp32 or wider); not conv1d: Inductor's conv backward recompiles per sequence length."""
    seq_len, padding = x.shape[-1], (weight.shape[-1] - 1) * dilation
    acc = torch.promote_types(torch.promote_types(x.dtype, weight.dtype), torch.float32)
    xp = F.pad(x, (padding, 0)).to(acc)
    w = weight.to(acc)
    out = xp[:, :, 0:seq_len] * w[:, 0, None]
    for j in range(1, weight.shape[-1]):
        out = out + xp[:, :, j * dilation : j * dilation + seq_len] * w[:, j, None]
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
    return ok


def conv_self_check(device, dtype):
    key = (torch.device(device), dtype)
    if key not in _CONV_OK:
        _CONV_OK[key] = False
        try:
            # Own hooks: a non-reentrant checkpoint's would pack the check's tensors (see _fla_ops).
            with (
                torch.inference_mode(False),
                torch.enable_grad(),
                saved_tensors_hooks(lambda t: t.detach(), lambda t: t),
            ):
                _CONV_OK[key] = bool(_conv_self_check(device, dtype))
        except torch.OutOfMemoryError:
            _CONV_OK.pop(key, None)
            raise
        except Exception:
            _CONV_OK[key] = False
    return _CONV_OK[key]


def conv_op_ready(x, weight, bias, activation):
    """x is (B, D, T). The op calls zoo's launcher directly, so zoo's _eligible must also pass."""
    zoo_conv = _ZOO_CONV[0]
    return bool(
        zoo_conv is not None
        and bias is None
        and _CONV_OK.get((x.device, x.dtype), False)
        and zoo_conv._eligible(x, weight, None, activation)
    )


_FLA = None


def _check_context():
    # saved_tensors_hooks may pack the check's tensors; detach so a failed check leaves no cycle.
    return saved_tensors_hooks(lambda t: t.detach(), lambda t: t)


def _check_inputs(make_inputs):
    with torch.inference_mode(False), torch.no_grad():
        return [t.detach().clone() for t in make_inputs()]


def _fla_ops(make_inputs, packed = False):
    """fla's (fwd, bwd, l2norm_fwd, l2norm_bwd) once the opaque op matched fla's own Function on
    the first real layer's inputs, else False. Checked on real shapes and run through fla's
    Function first, so its pinned autotune configs are the ones the stock path would pick.

    fla autotunes the first layout checked, so packed goes first; dense waits."""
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
                    # Packed (padding-free) batches: B = 1 plus cu_seqlens, checked the same way.
                    _VARLEN[0] = bool(_FLA) and _self_check_varlen(*inputs)
        except torch.OutOfMemoryError:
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
        except torch.OutOfMemoryError:
            _DENSE[0] = None
            raise
        except Exception:
            _DENSE[0] = False
    return bool(_FLA) and bool(_DENSE[0])


_VARLEN = [False]


def varlen_ok() -> bool:
    return _VARLEN[0]


# inspect.signature costs ~12 us, otherwise paid on every packed fwd / bwd / recompute call.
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


# Inductor/AOTAutograd disk caches key on the op name, not its fake: rename on every fake meta change (_v2: A per value head).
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
        return tuple(t.contiguous() for t in (o.to(q.dtype), qn, q_rstd, kn, k_rstd, g_cum, A))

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


# float32 on ROCm gfx11, where fla's float32 kernels fault: the callable the block adapter wrapped (zoo's
# pure-torch path, behind torch.compiler.disable) runs inside an opaque op, so a compiled block keeps one
# graph (fullgraph=True works) and packed rows' Python document loop never meets the tracer.
# The op is registered once per process; a re-imported module must share its callables.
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


class _EdgeAnchor(torch.autograd.Function):
    # An alias of x whose autograd node references only a scalar anchor: a gradient edge on it captures
    # x's gradient without the recorded graph keeping x's storage alive.
    @staticmethod
    def forward(ctx, x, anchor):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return None, None


@functools.lru_cache(maxsize = 1)
def _edge_outputs():
    # torch.autograd.grad takes GradientEdge outputs and inputs from torch 2.5.
    try:
        with _autograd_inside_op():
            x = _EdgeAnchor.apply(torch.ones(2), torch.zeros((), requires_grad = True))
            edge_in = torch.autograd.graph.get_gradient_edge(x)
            edge_out = torch.autograd.graph.get_gradient_edge((x * 2.0).clone())
            del x
            (grad,) = torch.autograd.grad(edge_out, [edge_in], torch.ones(2))
        return bool(torch.equal(grad, torch.full((2,), 2.0)))
    except Exception:
        return False


def _autograd_inside_op():
    # A custom op's body runs with the autograd keys (and, in a compiled graph's runtime, several more)
    # excluded; recording a graph needs an eager dispatch state back. Autocast stays as it was.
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
        # Training: record the torch path's autograd graph once and hang it on the output, which the
        # backward receives; it then costs what the eager call did, with no second forward.
        edges = _edge_outputs()
        with _autograd_inside_op():
            if edges:
                anchor = q.new_zeros((), requires_grad = True)
                ins = [_EdgeAnchor.apply(t.detach(), anchor) for t in (q, k, v, g, beta)]
            else:
                ins = [t.detach().requires_grad_() for t in (q, k, v, g, beta)]
            ref = _fp32_scan(fn_id, *ins, cu_seqlens)
        # The backward's saved output may be a new tensor object over the same storage, so the graph
        # hangs on the storage. With gradient edges it keeps no tensor: ref's own buffer is returned
        # (no copy, no reference cycle) and an input the scan does not save (v) is freed as in eager.
        # Without edges (torch < 2.5) a copy breaks the cycle and the leaves keep the inputs.
        if edges:
            out = ref.detach()
            if ref._base is not None or not ref.is_contiguous():
                out = out.clone(memory_format = torch.contiguous_format)
            graph = (
                torch.autograd.graph.get_gradient_edge(ref),
                [torch.autograd.graph.get_gradient_edge(t) for t in ins],
            )
        else:
            out = ref.detach().clone(memory_format = torch.contiguous_format)
            graph = (ref, ins)
        del ref, ins
        out.untyped_storage()._unsloth_fp32_graph = graph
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
        keep: int,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # keep: q..beta are shape-only stand-ins and the forward's graph is the only way back.
        graph = o.untyped_storage().__dict__.pop("_unsloth_fp32_graph", None)
        if graph is not None:
            out, ins = graph
        elif keep:
            raise RuntimeError(
                "Unsloth: the float32 gated delta backward ran twice for one forward (retain_graph); "
                "use bfloat16 / float16, or run the forward again."
            )
        else:
            _FP32_RECOMPUTES[0] += 1
            ins = [t.detach().requires_grad_() for t in (q, k, v, g, beta)]
            with _autograd_inside_op():
                out = _fp32_scan(fn_id, *ins, cu_seqlens)
        graph = None
        with _autograd_inside_op():
            grads = list(torch.autograd.grad(out, ins, do, allow_unused = True))
        del out, ins
        # Drop each gradient once converted: at most one layout copy and its source are alive together.
        for i, t in enumerate((q, k, v, g, beta)):
            grad, grads[i] = grads[i], None
            grads[i] = (
                torch.zeros(t.shape, dtype = t.dtype, device = t.device)
                if grad is None
                else grad.to(t.dtype)
            ).contiguous()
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
        keep,
        cu_seqlens = None,
    ):
        return tuple(t.new_empty(t.shape) for t in (q, k, v, g, beta))

    def _gdn_fp32_setup(ctx, inputs, output):
        q, k, v, g, beta, fn_id, keep = inputs[:7]
        cu_seqlens = inputs[7] if len(inputs) > 7 else None
        if keep:
            # The forward's graph holds what the backward reads; save one-element stand-ins for the
            # shapes, so no input outlives the forward unless the scan itself saved it.
            q, k, v, g, beta = (t.new_zeros(()).expand(t.shape) for t in (q, k, v, g, beta))
        ctx.save_for_backward(q, k, v, g, beta, output, cu_seqlens)
        ctx.fn_id, ctx.keep = fn_id, keep

    def _gdn_fp32_backward(ctx, do):
        q, k, v, g, beta, o, cu_seqlens = ctx.saved_tensors
        grads = _gdn_fp32_bwd(q, k, v, g, beta, o, do.contiguous(), ctx.fn_id, ctx.keep, cu_seqlens)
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
