# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 gradient reduce-scatter that moves 16-bit gradients as 16-bit and adds them in float32.

With 16-bit compute (bf16, or fp16 on T4) and the default float32 `reduce_dtype`, FSDP2 upcasts each fresh
gradient into a float32 buffer and reduce-scatters 4 bytes per element. When every gradient packed into that
buffer is a 16-bit tensor, casting the buffer back is exact: exchanging the 16-bit copy with one all-to-all and
adding the received chunks in float32 gives the float32 reduce-scatter's sum (bitwise at 2 ranks, float32
summation order beyond) from half the bytes. AVG scales each contribution by 1 / world before adding, as NCCL
does for float32, so a sum of finite values cannot overflow where the stock average does not.

Every choice that changes which collective runs is agreed across the group's ranks:
- per reduce: whether this rank's packed gradients are all 16-bit (a gradient FSDP2 accumulated in float32 over
  micro-batches without a reduce, or a genuine float32 gradient, is not), voted over a CPU (gloo) group, so the
  vote never waits on the GPU. One rank that cannot carry its gradients sends every rank to the stock collective.

UNSLOTH_FSDP2_REDUCE_TRANSPORT:
- "auto" (default): only float16 gradients on exactly 2 ranks, where the result is bitwise FSDP2's own.
- "on": also bfloat16 gradients and 3+ ranks (float32 summation order differs from NCCL's).
- "off" / "0" (kill switch): FSDP2's own reduce-scatter everywhere.
UNSLOTH_FSDP2_REDUCE_SR (default off): also carry gradients FSDP2 accumulated in float32 over micro-batches
(GA "skip" / "defer"), rounded to the 16-bit dtype stochastically (unbiased: the expected value of each sent element
is its float32 value). Opt-in, not bitwise. float16 rows are first scaled by a power of two (sent alongside) so
a sum above 65504 stays finite.
UNSLOTH_FSDP2_REDUCE_TRANSPORT_MIB (default 32): 16-bit send buffer per all-to-all; a larger unit goes in pieces,
so the scratch stays at most twice this however large the unit (the embedding / LM head root unit).
"""

import contextlib
import math
import os

import torch
import torch.distributed as dist

__all__ = [
    "install_half_transport_reduce",
    "half_transport_enabled",
    "half_transport_mode",
    "stochastic_rounding_enabled",
]

_HALF = (torch.float16, torch.bfloat16)
_CODES = {None: 0, torch.float16: 1, torch.bfloat16: 2}
_DEFAULT_PIECE_BYTES = 32 * 2**20
# Modes, ordered so the minimum over ranks is the most conservative choice.
_OFF, _AUTO, _ON = 0, 1, 2
_MODE_NAMES = {_OFF: "off", _AUTO: "auto", _ON: "on"}
_AUTO_DTYPES = (torch.float16,)  # measured: 2x T4 fp16 full fine-tune; bf16 hardware untimed
_AUTO_WORLD = 2

try:
    from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
        DefaultReduceScatter as _DefaultReduceScatter,
    )
except ImportError:  # torch without custom reduce-scatter comms: nothing is installed
    _DefaultReduceScatter = None
try:
    from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
        ProcessGroupAllocReduceScatter as _ProcessGroupAllocReduceScatter,
    )
except ImportError:
    _ProcessGroupAllocReduceScatter = None

# Allocator-setter comms differ only in staging buffers, so the collective matches stock FSDP2.
_ALLOCATION_ONLY = tuple(
    c for c in (_DefaultReduceScatter, _ProcessGroupAllocReduceScatter) if c is not None
)


def _mode_code(value):
    if isinstance(value, bool):
        return _ON if value else _OFF
    if isinstance(value, int) and value in _MODE_NAMES:
        return value
    value = str(value).strip().lower()
    if value in ("", "auto", "default"):
        return _AUTO
    if value in ("1", "on", "true", "yes", "force", "always"):
        return _ON
    return _OFF


def half_transport_mode():
    return _MODE_NAMES[_mode_code(os.environ.get("UNSLOTH_FSDP2_REDUCE_TRANSPORT", "auto"))]


def half_transport_enabled():
    return half_transport_mode() != "off"


def stochastic_rounding_enabled():
    return os.environ.get("UNSLOTH_FSDP2_REDUCE_SR", "0").strip().lower() in (
        "1",
        "on",
        "true",
        "yes",
    )


_SR_CHUNK = 1 << 22  # elements per torch fallback pass: bounds its float32 temporaries
_sr_kernel = None


def _sr_grid(dtype):
    # (mantissa bits, smallest grid exponent): float16 down to its subnormal step 2^-24; bfloat16 on a 2^-126
    # grid below its normal range (still representable, still unbiased).
    return (10, -24) if dtype == torch.float16 else (7, -126)


def _sr_torch(
    src,
    dst,
    generator,
    scale = None,
):
    """dst <- src (* scale) rounded to dst.dtype stochastically: to the neighbour above |x| on the 16-bit grid
    with probability (|x| - lo) / ulp, so the expected value is x. Non-finite values round to nearest."""
    mant, min_exp = _sr_grid(dst.dtype)
    flat_src, flat_dst = src.reshape(-1), dst.view(-1)
    for start in range(0, flat_src.numel(), _SR_CHUNK):
        x = flat_src[start : start + _SR_CHUNK].float()
        if scale is not None:
            x = x * scale
        a = x.abs()
        exponent = torch.frexp(a).exponent - 1  # floor(log2 |x|)
        ulp = torch.ldexp(torch.ones_like(a), (exponent - mant).clamp_min(min_exp))
        finite = a.isfinite()
        q = torch.where(finite, a / ulp, torch.zeros_like(a))
        lo = q.floor()
        u = torch.rand(x.shape, generator = generator, device = "cpu").to(x.device)
        r = ((lo + (u < q - lo).to(lo.dtype)) * ulp).copysign(x)
        flat_dst[start : start + x.numel()] = torch.where(finite, r, x).to(dst.dtype)


def _get_sr_kernel():
    global _sr_kernel
    if _sr_kernel is None:
        try:
            import triton
            import triton.language as tl
        except Exception:
            _sr_kernel = False
            return False

        # A fresh random seed every step, and per-row scale / offset: unspecialised, so no step recompiles.
        @triton.jit(do_not_specialize = ["scale_ptr", "seed", "offset"])
        def _kernel(
            src, dst, scale_ptr, n, seed, offset,
            BLOCK: tl.constexpr,  # elements per program
            MANT: tl.constexpr,  # mantissa bits kept by the target dtype
            MIN_EXP: tl.constexpr,  # target dtype's smallest ulp exponent (subnormal floor)
            HAS_SCALE: tl.constexpr,  # multiply by *scale_ptr before rounding
        ):  # fmt: skip
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            x = tl.load(src + offs, mask = mask, other = 0.0).to(tl.float32)
            if HAS_SCALE:
                x = x * tl.load(scale_ptr)
            a = tl.abs(x)
            k = ((a.to(tl.int32, bitcast = True) >> 23) & 0xFF) - 127  # floor(log2 |x|)
            e = tl.maximum(k - MANT, MIN_EXP)
            ulp = ((e + 127) << 23).to(tl.float32, bitcast = True)
            inv = ((127 - e) << 23).to(tl.float32, bitcast = True)  # 1 / ulp, exact
            finite = a < float("inf")
            q = tl.where(finite, a * inv, 0.0)
            lo = q.to(tl.int32).to(tl.float32)
            u = tl.rand(seed, offs + offset)
            r = (lo + tl.where(u < q - lo, 1.0, 0.0)) * ulp
            r = tl.where(x < 0, -r, r)
            r = tl.where(finite, r, x)
            tl.store(dst + offs, r.to(dst.dtype.element_ty), mask = mask)

        _sr_kernel = (triton, _kernel)
    return _sr_kernel


def _stochastic_round_(
    dst,
    src,
    generator,
    scales = None,
):
    """Writes src (float32 rows, row i times scales[i]) into dst (16-bit, same shape), stochastically rounded."""
    global _sr_kernel
    kernel = _get_sr_kernel() if src.is_cuda else False
    if kernel:
        triton, fn = kernel
        mant, min_exp = _sr_grid(dst.dtype)
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator = generator))
        n = src.shape[1]
        grid = (triton.cdiv(n, 1024),)
        try:
            with _on_device(src):
                for i in range(src.shape[0]):
                    scale = src if scales is None else scales[i : i + 1]
                    fn[grid](
                        src[i], dst[i], scale, n, seed, i * n,
                        BLOCK = 1024, MANT = mant, MIN_EXP = min_exp, HAS_SCALE = scales is not None,
                    )  # fmt: skip
            return
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:
            _sr_kernel = False  # failed launch: torch fallback from now on
    with _on_device(src):
        for i in range(src.shape[0]):
            _sr_torch(src[i], dst[i], generator, None if scales is None else scales[i])


def _on_device(t):
    # torch.ldexp and Triton launch on the current device, not the operand's (illegal access on another GPU).
    return torch.cuda.device(t.device) if t.is_cuda else contextlib.nullcontext()


def _row_scales(rows):
    """Power-of-two scale per row bringing its largest |value| under 2^15 (exact): a float32 sum of float16
    gradients over micro-batches can exceed 65504, which a plain cast would send as inf."""
    with _on_device(rows):
        # The infinity norm reduces |value| without a float32 copy of the piece (the same values as
        # abs().amax, NaN and inf included).
        amax = torch.linalg.vector_norm(rows, ord = math.inf, dim = 1)
        exponent = torch.frexp(amax).exponent
        scale = torch.ldexp(torch.ones_like(amax), (15 - exponent).clamp(-120, 120))
        return torch.where(amax.isfinite() & (amax > 0), scale, torch.ones_like(amax))


def _piece_bytes():
    # Bytes of 16-bit send buffer per all-to-all (the receive buffer is the same size).
    try:
        mib = float(os.environ.get("UNSLOTH_FSDP2_REDUCE_TRANSPORT_MIB", "32"))
        size = int(mib * 2**20) if math.isfinite(mib) else 0
    except (ValueError, OverflowError):
        return _DEFAULT_PIECE_BYTES
    return size if 0 < size < 2**62 else _DEFAULT_PIECE_BYTES


def _op_name(op):
    op_type = getattr(op, "op", op)
    name = getattr(op_type, "name", None)
    return name if name is not None else str(op_type).rsplit(".", 1)[-1]


def _cpu_group(pg):
    """pg if its backend has gloo, else a gloo group over the same ranks (built collectively)."""
    try:
        config = str(dist.get_backend_config(pg))
    except Exception:
        config = str(dist.get_backend(pg))
    if "gloo" in config.lower():
        return pg
    return dist.new_group(
        ranks = dist.get_process_group_ranks(pg),
        backend = "gloo",
        use_local_synchronization = True,
    )


def _min_over(values, group):
    t = torch.tensor(values, dtype = torch.int64, device = "cpu")
    dist.all_reduce(t, op = dist.ReduceOp.MIN, group = group)
    return t.tolist()


_Base = _DefaultReduceScatter if _DefaultReduceScatter is not None else object


class _HalfTransportReduceScatter(_Base):
    """Wraps one param group's default reduce-scatter comm. A subclass of DefaultReduceScatter, so FSDP2's public
    setters (set_allocate_memory_from_process_group, set_symm_mem) accept it and replace it. The setter may run on
    some ranks only (stock FSDP2 runs the same collective either way), so a replacement is not acted on locally:
    an allocator comm is adopted as `inner` and the next vote sends every rank to the stock collective for good,
    after which the group holds the setter's comm again."""

    def __init__(
        self,
        inner,
        group,
        piece_bytes,
        vote_group,
        mode = _ON,
    ):
        self.inner = inner
        self.mode = mode
        self.group = group
        self.piece_bytes = piece_bytes  # agreed across the group's ranks at install
        self.vote_group = vote_group
        self.dtype = None  # resolved on first use: FSDP2 sets the dtypes at lazy init
        self.resolved = False
        self.inert = False  # every rank agreed the group has no 16-bit gradients: no further votes
        self.replaced = (
            False  # a public setter replaced this comm on this rank: `inner` is the setter's comm
        )
        self.fresh = (
            False  # this rank's packed gradients are all `dtype` (set by the group's hooks)
        )
        self.accumulated = (
            False  # ... or float32 sums of `dtype` gradients (needs stochastic rounding)
        )
        self.sr = stochastic_rounding_enabled()
        self.generator = torch.Generator().manual_seed(
            0x5EED + 1000003 * (dist.get_rank() if dist.is_initialized() else 0)
        )
        self.sr_calls = 0
        self.calls = 0
        self.fallbacks = 0
        self.votes = 0

    def resolve(self):
        if not self.resolved:
            self.dtype, self.resolved = _group_grad_dtype(self.group), True
        return self.dtype

    def allocate(self, size, *, dtype, device):
        return self.inner.allocate(size, dtype = dtype, device = device)

    def _stock(self, output_tensor, input_tensor, group, op, async_op):
        self.fallbacks += 1
        return self.inner(
            output_tensor = output_tensor,
            input_tensor = input_tensor,
            group = group,
            op = op,
            async_op = async_op,
        )

    def __call__(
        self,
        output_tensor,
        input_tensor,
        group,
        op,
        async_op = False,
    ):
        fresh, self.fresh = self.fresh, False
        accumulated, self.accumulated = self.accumulated, False
        rounded = accumulated and not fresh and self.sr
        dtype = self.resolve()
        if self.inert or async_op:
            return self._stock(output_tensor, input_tensor, group, op, async_op)
        keep = not self.replaced
        name = _op_name(op)
        world = dist.get_world_size(group)
        width = output_tensor.numel()
        local_ok = (
            keep
            and (fresh or rounded)
            and _eligible(self.mode, dtype, world)
            and name in ("SUM", "AVG")
            and world > 1
            and not getattr(self.group, "reduce_scatter_unused_params", False)
            and input_tensor.dtype == torch.float32
            and output_tensor.dtype == torch.float32
            and input_tensor.is_contiguous()
            and output_tensor.is_contiguous()
            and input_tensor.device == output_tensor.device
            and input_tensor.numel() == world * width
        )
        code = _CODES.get(dtype, 0)
        # One CPU vote per reduce: [all ranks can carry, min dtype code, -max dtype code, no rank replaced,
        # -(any rank rounds), every rank has SR on].
        ok, lo, neg_hi, kept, neg_rounded, all_sr = _min_over(
            [int(local_ok), code, -code, int(keep), -int(rounded), int(self.sr)], self.vote_group
        )
        # A rank whose group saw no earlier micro-batch gradient (fresh) next to one with float32 sums: all ranks
        # must run the same protocol (float16 row scales add a collective), so all round, or all go stock.
        rounded = neg_rounded < 0
        if rounded and not all_sr:
            ok = 0
        self.votes += 1
        agreed = _DTYPES_BY_CODE.get(lo) if lo == -neg_hi else None
        if (
            (lo == -neg_hi == 0)
            or not kept
            or (lo == -neg_hi and not _eligible(self.mode, agreed, world))
        ):
            # inert for good: nothing in this group is carried under this mode, or a setter replaced a comm on some rank
            self.inert = True
            if self.replaced and self.group._reduce_scatter_comm is self:
                self.group._reduce_scatter_comm = (
                    self.inner
                )  # hand the group back the setter's comm
        if not ok or lo != -neg_hi:
            return self._stock(output_tensor, input_tensor, group, op, async_op)
        rows = input_tensor.view(world, width)  # row r: this rank's contribution to rank r's shard
        out_flat = output_tensor.view(-1)
        # Pieces bound 16-bit scratch: a whole-unit copy grew peak memory by embedding size.
        piece = max(1, min(width, self.piece_bytes // (2 * world)))
        send_buffer = torch.empty(world * piece, dtype = dtype, device = input_tensor.device)
        recv_buffer = torch.empty_like(send_buffer)
        scale = 1.0 / world if name == "AVG" else None
        for start in range(0, width, piece):
            count = min(width, start + piece) - start
            send = send_buffer[: world * count].view(world, count)
            recv = recv_buffer[: world * count].view(world, count)
            src = rows[:, start : start + count]
            factors = None
            if rounded:  # float32 sums: unbiased stochastic rounding to `dtype`
                scales = _row_scales(src) if dtype == torch.float16 else None
                _stochastic_round_(send, src, self.generator, scales)
                if scales is not None:
                    peer_scales = torch.empty_like(scales)
                    dist.all_to_all_single(peer_scales, scales, group = group)
                    factors = peer_scales.reciprocal()  # powers of two: undoing the scale is exact
                    if scale is not None:
                        factors.mul_(scale)
            else:
                send.copy_(src)  # exact: every packed gradient is `dtype`
            dist.all_to_all_single(recv, send, group = group)
            out = out_flat[start : start + count]
            if factors is not None:
                out.copy_(recv[0]).mul_(factors[0])
                for i in range(1, world):
                    out.addcmul_(recv[i], factors[i])
                continue
            out.copy_(recv[0])
            if scale is None:
                for i in range(1, world):
                    out.add_(recv[i])
            else:
                # Scale each contribution before adding (NCCL's float32 AVG): no overflow of finite sums.
                out.mul_(scale)
                for i in range(1, world):
                    out.add_(recv[i], alpha = scale)
        self.calls += 1
        self.sr_calls += int(rounded)
        return None


_DTYPES_BY_CODE = {code: dtype for dtype, code in _CODES.items()}


def _eligible(mode, dtype, world):
    if dtype not in _HALF or world < 2:
        return False
    return mode == _ON or (mode == _AUTO and dtype in _AUTO_DTYPES and world == _AUTO_WORLD)


def _static_grad_dtype(group):
    # torch 2.15 keeps the MixedPrecisionPolicy on each FSDPParam only (no FSDPParamGroup.mp_policy).
    group_mp = getattr(group, "mp_policy", None)
    dtypes = set()
    for p in getattr(group, "fsdp_params", None) or []:
        sharded = getattr(p, "sharded_param", None)
        if not getattr(sharded, "requires_grad", False):
            continue
        mp = getattr(p, "mp_policy", None) or group_mp
        if getattr(mp, "reduce_dtype", None) is not torch.float32:
            return None
        dtypes.add(getattr(mp, "param_dtype", None) or sharded.dtype)
    if len(dtypes) != 1:
        return None
    dtype = dtypes.pop()
    return dtype if dtype in _HALF else None


def _group_grad_dtype(group):
    """Returns the 16-bit grad dtype of trainable params (frozen ignored) or None; a param reduced
    outside DP (TP, DTensor, spmd) or with an explicit grad dtype makes the group stock."""
    params = [
        p
        for p in (getattr(group, "fsdp_params", None) or [])
        if getattr(getattr(p, "sharded_param", None), "requires_grad", False)
    ]
    if not params:
        return None
    grad_dtypes, reduce_dtypes = set(), set()
    for p in params:
        if (
            getattr(p, "is_dtensor", False)
            or getattr(p, "is_spmd_types", False)
            or getattr(p, "may_reduce_grad_outside_dp", False)
            or getattr(p, "_has_sharded_grad_dtype_override", False)
        ):
            return None
        grad_dtypes.add(getattr(p, "param_dtype", None) or getattr(p, "orig_dtype", None))
        reduce_dtypes.add(getattr(p, "reduce_dtype", None))
    if len(grad_dtypes) != 1 or reduce_dtypes != {torch.float32}:
        return None
    dtype = grad_dtypes.pop()
    return dtype if dtype in _HALF else None


def _all_have_dtype(grads, dtype):
    return bool(grads) and dtype in _HALF and all(getattr(g, "dtype", None) == dtype for g in grads)


def _accumulated_of(grads, dtype):
    # float32 sums of `dtype` gradients (FSDP2 accumulated over micro-batches without a reduce), maybe next to
    # fresh `dtype` ones. Only meaningful once the group's trainable params all compute in `dtype`.
    kinds = {getattr(g, "dtype", None) for g in grads}
    return (
        bool(grads)
        and dtype in _HALF
        and torch.float32 in kinds
        and kinds <= {dtype, torch.float32}
    )


def _legacy_state(group, dtype):
    # torch <= 2.14: unreduced float32 grads live in unsharded_accumulated_grad, rest in .grad.
    # Returns (fresh, accumulated).
    grads, accumulated = [], False
    for p in group.fsdp_params:
        acc = getattr(p, "unsharded_accumulated_grad", None)
        if acc is not None:
            accumulated = True
            grads.append(acc)
            continue
        param = getattr(p, "_unsharded_param", None)
        grad = getattr(param, "grad", None) if param is not None else None
        if grad is not None:
            grads.append(grad)
    if accumulated:
        return False, _accumulated_of(grads, dtype)
    return _all_have_dtype(grads, dtype), False


def _wrap_group(group, comm):
    original = group.post_backward
    take = getattr(group, "_take_unsharded_grads_to_reduce", None)

    if take is not None:
        # torch 2.15+: classify exactly the gradients FSDP2 packs into the reduce-scatter input.
        def take_grads(*args, **kwargs):
            params, grads = take(*args, **kwargs)
            if group._reduce_scatter_comm is comm:
                dtype = comm.resolve()
                comm.fresh = _all_have_dtype(grads, dtype)
                comm.accumulated = not comm.fresh and _accumulated_of(grads, dtype)
            return params, grads

        group._take_unsharded_grads_to_reduce = take_grads

    def post_backward(*args, **kwargs):
        current = group._reduce_scatter_comm
        if current is not comm:  # a public setter replaced the comm, possibly on this rank only
            if comm.inert or type(current) not in _ALLOCATION_ONLY:
                # Inert (all ranks stock, no vote); other comms also change it, so defer.
                return original(*args, **kwargs)
            # Keep voting with the other ranks, which may still hold this comm: vote "replaced", reduce with the
            # setter's comm, and agree on the stock collective everywhere.
            comm.inner, comm.replaced = current, True
            group._reduce_scatter_comm = comm
        comm.fresh = comm.accumulated = False
        try:
            if take is None and group.reduce_grads:
                comm.fresh, comm.accumulated = _legacy_state(group, comm.resolve())
            return original(*args, **kwargs)
        finally:
            comm.fresh = comm.accumulated = False

    group.post_backward = post_backward


def _param_groups(modules):
    seen = set()
    for module in modules:
        get_state = getattr(module, "_get_fsdp_state", None)
        if get_state is None:
            continue
        try:
            state = get_state()
        except Exception:
            continue
        groups = getattr(state, "_fsdp_param_groups", None)
        if groups is None:
            group = getattr(state, "_fsdp_param_group", None)
            groups = [group] if group is not None else []
        for group in groups:
            if id(group) in seen or not hasattr(group, "_reduce_scatter_comm"):
                continue
            seen.add(id(group))
            mesh_info = getattr(group, "mesh_info", None)
            if type(mesh_info).__name__ != "FSDPMeshInfo":
                continue  # HSDP / replicate meshes keep the stock path
            if getattr(mesh_info, "shard_mesh_size", 1) < 2:
                continue  # one rank: FSDP2 skips the collective
            yield group


def _min_over_group(values, pg, device):
    try:
        config = str(dist.get_backend_config(pg)).lower()
    except Exception:
        config = str(dist.get_backend(pg)).lower()
    cpu = "gloo" in config or device is None
    t = torch.tensor(values, dtype = torch.int64, device = "cpu" if cpu else device)
    dist.all_reduce(t, op = dist.ReduceOp.MIN, group = pg)
    return t.tolist()


def install_half_transport_reduce(modules, enabled = None):
    """Installs the half-transport comms; all ranks call. `enabled`: agreed mode; None reads the environment."""
    mode = _mode_code(half_transport_mode() if enabled is None else enabled)
    if (enabled is not None and mode == _OFF) or _DefaultReduceScatter is None:
        return []  # agreed off by the caller (an environment "off" on one rank is agreed below)
    if not dist.is_available() or not dist.is_initialized():
        return []
    if not dist.is_gloo_available():
        return []  # the per-reduce vote needs a CPU (gloo) group
    installed, by_pg = [], {}
    for group in _param_groups(modules):
        existing = getattr(group, "_unsloth_half_transport", None)
        if existing is not None:
            if group._reduce_scatter_comm is existing:
                installed.append(existing)
            continue
        by_pg.setdefault(id(group._reduce_scatter_process_group), []).append(group)
    for groups in by_pg.values():
        pg = groups[0]._reduce_scatter_process_group
        world = dist.get_world_size(pg)
        can = any(_eligible(mode, _static_grad_dtype(g), world) for g in groups)
        agreed_mode, agreed_can, piece = _min_over_group(
            [mode, int(can), _piece_bytes()], pg, getattr(groups[0], "device", None)
        )
        if agreed_mode == _OFF or not agreed_can:
            continue
        vote_group = _cpu_group(pg)
        for group in groups:
            # Agreed per group: a setter may have replaced this comm on some ranks only.
            default, eligible = _min_over(
                [
                    int(type(group._reduce_scatter_comm) is _DefaultReduceScatter),
                    int(_eligible(agreed_mode, _static_grad_dtype(group), world)),
                ],
                vote_group,
            )
            if not (default and eligible):
                continue
            comm = _HalfTransportReduceScatter(
                group._reduce_scatter_comm, group, piece, vote_group, mode = agreed_mode
            )
            group._reduce_scatter_comm = comm
            group._unsloth_half_transport = comm
            _wrap_group(group, comm)
            installed.append(comm)
    return installed
