# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Float32 matrix products for float16 tensors on Turing chips without tensor cores (GTX 16, MX450, T600).

A GTX 1660 Ti multiplies float16 matrices about five times slower than float32 ones. The products are replaced
below autograd, so the saved tensors stay float16, the backward is covered as well, and so are the products and the
attention that a torch.compile graph calls. On every other card nothing is registered.
"""

from __future__ import annotations

import logging
import math
import os
import time

import torch

logger = logging.getLogger(__name__)
ENV = "UNSLOTH_SLOW_HALF_FLOAT32"
_TURING = (7, 5)
# TU116 has 24 processors at most and TU117 has 16; the smallest Turing chip with tensor cores comes with 30.
_MOST_PROCESSORS = 24
# Measured 4.7 on a GTX 1660 Ti.
_LEAD = 1.5
# No float32 copy of an operand or a result is larger.
PART_BYTES = 16 << 20
# A single row or column is quick in float16. Otherwise its time follows rows x inner x columns, where rows and columns
# count as at least 64 and inner as at least 32: 0.12 ms for 2**25, and 0.09 in float32 with the copies. On a GTX 1660
# Super this picks the quicker way for 87 of 88 shapes.
FEW_ROWS = 2
LEAST_WORK = 1 << 25
# A batch of products with fewer rows, the attention of a generated token, is quick in float16.
BATCH_ROWS = 16
# The attention kernel of older PyTorch versions takes no larger batch.
MOST_BATCHES = (1 << 16) - 1
HALF, FULL = torch.float16, torch.float32
CALLS = {"float32": 0, "stock": 0, "no_memory": 0, "attention": 0, "convolution": 0}
# Card indices whose float16 products are slow.
SLOW: set = set()
_LIBRARY = []


def _multiply(start, a, b, beta, alpha, out):
    """Stock product. PyTorch multiplies a batch of one on CUDA with the same cuBLAS call as `mm`, and never calls `mm`."""
    if out.dtype != a.dtype and a.dtype in (
        HALF,
        torch.bfloat16,
    ):  # out_dtype = torch.float32, from PyTorch 2.8 on
        return torch.ops.aten.baddbmm.dtype_out(
            start.to(out.dtype), a, b, out.dtype, beta = beta, alpha = alpha, out = out
        )
    return torch.baddbmm(start, a, b, beta = beta, alpha = alpha, out = out)


def _steps(sizes: list, limit: int) -> list:
    """Step per dimension (batch, rows, inner, columns), so that each float32 copy of a part fits the limit."""
    steps = list(sizes)
    while True:
        b, m, k, n = steps
        worst = max(((m * k, 1, 2), (k * n, 2, 3), (m * n, 1, 3)))
        if 4 * b * worst[0] <= limit:
            return steps
        if b > 1:
            steps[0] = (b + 1) // 2
            continue
        wide = max(worst[1:], key = lambda d: steps[d])
        if steps[wide] <= 64:
            return steps
        steps[wide] = max(64, -(-steps[wide] // 128) * 64)


def _slices(size: int, step: int) -> list:
    return [slice(start, min(start + step, size)) for start in range(0, size, max(1, step))]


def _product(out, start, a, b, beta, alpha):
    """out = beta * start + alpha * a @ b of 3D float16 tensors; out may be start, and float32."""
    batch, rows, inner = a.shape
    columns = b.shape[2]
    steps = _steps([batch, rows, inner, columns], PART_BYTES)
    inner_parts = _slices(inner, steps[2])
    for at in _slices(batch, steps[0]):
        for row in _slices(rows, steps[1]):
            for column in _slices(columns, steps[3]):
                target, first = out[at, row, column], start[at, row, column]
                total = left = right = None
                try:
                    if beta == 0:
                        whole = out.dtype == FULL
                        total = target if whole else target.new_empty(target.shape, dtype = FULL)
                        scale = 0
                    else:
                        total, scale = first.to(FULL, copy = True), beta
                    for part in inner_parts:
                        left, right = a[at, row, part].to(FULL), b[at, part, column].to(FULL)
                        _multiply(total, left, right, scale, alpha, total)
                        scale = 1
                        left = right = None  # before the next copies are made
                except torch.OutOfMemoryError:
                    total = left = right = None
                    CALLS["no_memory"] += 1
                    _multiply(first, a[at, row], b[at, :, column], beta, alpha, target)
                else:
                    if total is not target:
                        target.copy_(total)
    CALLS["float32"] += 1
    return out


def _wanted(out, start, a, b, out_dtype) -> bool:
    right = (HALF,) if out_dtype is None else (HALF, FULL)
    batch, rows, inner = a.shape
    few, many = sorted((rows, b.shape[-1]))
    return (
        a.dtype == b.dtype == HALF
        and out.dtype == (out_dtype or HALF)
        and out.dtype in right
        and start.dtype in right
        and a.device.index in SLOW
        and few >= (FEW_ROWS if batch == 1 else BATCH_ROWS)
        and batch * inner > 0
        and batch * max(few, 64) * max(inner, 32) * max(many, 64) >= LEAST_WORK
    )


def _any(out, start, a, b, beta, alpha, out_dtype):
    if _wanted(out, start, a, b, out_dtype):
        return _product(out, start, a, b, beta, alpha)
    CALLS["stock"] += 1
    return _multiply(start, a, b, beta, alpha, out)


def _checked(a, b, dims):
    """Shape of the product; the errors read like PyTorch's own."""
    left, right = tuple(a.shape), tuple(b.shape)
    if len(left) != dims or len(right) != dims:
        raise RuntimeError(f"expected {dims}D tensors, got {len(left)}D and {len(right)}D")
    if left[-1] != right[-2] or left[:-2] != right[:-2]:
        raise RuntimeError(
            "mat1 and mat2 shapes cannot be multiplied (%dx%d and %dx%d)" % (*left, *right)
            if dims == 2
            else "Expected size for first two dimensions of batch2 tensor to be: "
            f"[{left[0]}, {left[2]}] but got: [{right[0]}, {right[1]}]."
        )
    if a.dtype != b.dtype:
        raise RuntimeError(
            f"expected mat1 and mat2 to have the same dtype, but got: {a.dtype} != {b.dtype}"
        )
    return (*left[:-1], right[-1])


def _sized(out, shape, dtype):
    if out.dtype != dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {dtype}, but got {out.dtype} instead"
        )
    if out.shape != shape:
        out.resize_(shape)


def _mm_out(
    a,
    b,
    out_dtype = None,
    *,
    out,
):
    _sized(out, _checked(a, b, 2), out_dtype or a.dtype)
    whole = out[None]
    _any(whole, whole, a[None], b[None], 0, 1, out_dtype)
    return out


def _mm(
    a,
    b,
    out_dtype = None,
):
    if (
        out_dtype is None
        and b.dim() == 2
        and a.shape[0] == 1
        and a.dtype == b.dtype
        and a.shape[1:] == b.shape[:1]
    ):
        CALLS["stock"] += 1  # a generated token: hundreds of them, so the shortest way
        out = a.new_empty((1, 1, b.shape[1]))
        return _multiply(out, a[None], b[None], 0, 1, out)[0]
    out = a.new_empty((1, *_checked(a, b, 2)), dtype = out_dtype)
    return _any(out, out, a[None], b[None], 0, 1, out_dtype)[0]


def _bmm_out(
    a,
    b,
    out_dtype = None,
    *,
    out,
):
    if (
        out_dtype is None
        and a.dtype == b.dtype == out.dtype
        and a.shape[1] < BATCH_ROWS
        and a.shape[0] > 1
        and b.shape[:2] == (a.shape[0], a.shape[2])
        and out.shape == (a.shape[0], a.shape[1], b.shape[2])
    ):
        CALLS["stock"] += 1  # the attention of a generated token, once or twice a layer
        return _multiply(out, a, b, 0, 1, out)
    _sized(out, _checked(a, b, 3), out_dtype or a.dtype)
    _any(out, out, a, b, 0, 1, out_dtype)
    return out


def _bmm(
    a,
    b,
    out_dtype = None,
):
    out = a.new_empty(_checked(a, b, 3), dtype = out_dtype)
    return _any(out, out, a, b, 0, 1, out_dtype)


def _addmm_out(
    start,
    a,
    b,
    out_dtype = None,
    *,
    beta = 1,
    alpha = 1,
    out,
):
    shape = _checked(a, b, 2)
    first = start.expand(shape)
    _sized(out, shape, out_dtype or a.dtype)
    _any(out[None], first[None], a[None], b[None], beta, alpha, out_dtype)
    return out


def _addmm(
    start,
    a,
    b,
    out_dtype = None,
    *,
    beta = 1,
    alpha = 1,
):
    out = a.new_empty(_checked(a, b, 2), dtype = out_dtype)
    return _addmm_out(start, a, b, out_dtype, beta = beta, alpha = alpha, out = out)


def _addmm_(
    start,
    a,
    b,
    *,
    beta = 1,
    alpha = 1,
):
    if start.shape != _checked(a, b, 2):
        raise RuntimeError(f"addmm_: the output has shape {tuple(start.shape)}")
    return _addmm_out(start, a, b, beta = beta, alpha = alpha, out = start)


def _baddbmm_shape(start, a, b):
    shape = _checked(a, b, 3)
    return start if start.shape == shape else start.expand(shape)


def _baddbmm(
    start,
    a,
    b,
    out_dtype = None,
    *,
    beta = 1,
    alpha = 1,
):
    first = _baddbmm_shape(start, a, b)
    out = a.new_empty(first.shape, dtype = out_dtype)
    return _any(out, first, a, b, beta, alpha, out_dtype)


def _baddbmm_(
    start,
    a,
    b,
    *,
    beta = 1,
    alpha = 1,
):
    if start.shape != _checked(a, b, 3):
        raise RuntimeError(f"baddbmm_: the output has shape {tuple(start.shape)}")
    return _any(start, start, a, b, beta, alpha, None)


def _wide_mask(mask):
    """Float32 copy whose rows lie 16 apart, as the kernel demands; heads that share a mask share the copy."""
    if mask is None:
        return None
    columns = mask.shape[-1]
    once = mask[tuple(slice(0, 1) if step == 0 else slice(None) for step in mask.stride()[:-1])]
    wide = once.new_zeros((*once.shape[:-1], -(-columns // 16) * 16), dtype = FULL)
    wide[..., :columns] = once
    return wide[..., :columns].expand(mask.shape)


def _joined(pieces):
    return [None if t[0] is None else torch.cat(t) for t in zip(*pieces)]


def _float32_attention(query):
    return query.dtype == HALF and query.device.index in SLOW and query.shape[2] > 1


def _attention(
    query,
    key,
    value,
    attn_bias,
    compute_log_sumexp,
    dropout_p = 0.0,
    is_causal = False,
    *,
    scale = None,
):
    """PyTorch's own steps for this operator; eager calls come here in float32 already (_gtx10_attention.py)."""
    rest = compute_log_sumexp, dropout_p, is_causal
    tensors = query, key, value, attn_bias
    if query.shape[0] > MOST_BATCHES and not dropout_p:
        pieces = [
            _attention(*(None if t is None else t[at] for t in tensors), *rest, scale = scale)
            for at in _slices(query.shape[0], MOST_BATCHES)
        ]
        return *_joined([piece[:2] for piece in pieces]), *pieces[0][2:]

    def run(q, k, v, bias):
        out, log_sumexp, seed, offset, _, _ = torch.ops.aten._efficient_attention_forward(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            bias,
            None,
            None,
            None,
            None,
            dropout_p,
            int(is_causal),
            compute_log_sumexp,
            scale = scale,
        )
        return out.to(query.dtype).transpose(1, 2), log_sumexp, seed, offset

    if _float32_attention(query):
        try:
            found = run(query.to(FULL), key.to(FULL), value.to(FULL), _wide_mask(attn_bias))
            CALLS["attention"] += 1
            return found
        except torch.OutOfMemoryError:
            CALLS["no_memory"] += 1
    return run(*tensors)


def _attention_backward(
    grad_out,
    query,
    key,
    value,
    attn_bias,
    out,
    log_sumexp,
    philox_seed,
    philox_offset,
    dropout_p,
    grad_input_mask,
    is_causal = False,
    *,
    scale = None,
):
    if grad_out is None:
        return None, None, None, None
    tensors = grad_out, query, key, value, attn_bias, out, log_sumexp
    rest = philox_seed, philox_offset, dropout_p, grad_input_mask, is_causal
    if query.shape[0] > MOST_BATCHES and not dropout_p:
        pieces = [
            _attention_backward(
                *(None if t is None else t[at] for t in tensors), *rest, scale = scale
            )
            for at in _slices(query.shape[0], MOST_BATCHES)
        ]
        return tuple(_joined(pieces))

    def run(grad, q, k, v, bias, o):
        dq, dk, dv, dbias = torch.ops.aten._efficient_attention_backward(
            grad.transpose(1, 2),
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            bias,
            o.transpose(1, 2),
            None,
            None,
            query.shape[2],
            key.shape[2],
            log_sumexp,
            dropout_p,
            philox_seed,
            philox_offset,
            int(is_causal),
            grad_input_mask[3],
            scale = scale,
        )
        grads = [t.to(query.dtype).transpose(1, 2) for t in (dq, dk, dv)]
        return *grads, None if dbias is None else dbias.to(query.dtype)

    if _float32_attention(query):
        try:
            wide = (t.to(FULL) for t in (grad_out, query, key, value))
            found = run(*wide, _wide_mask(attn_bias), out.to(FULL))
            CALLS["attention"] += 1
            return found
        except torch.OutOfMemoryError:
            CALLS["no_memory"] += 1
    return run(*tensors[:6])


def _convolve(out, *arguments):
    return torch.ops.aten.cudnn_convolution.out(*arguments, out = out)


def _convolve_backward(*arguments):
    # The function that PyTorch registers for CUDA under this key too.
    key = torch._C.DispatchKey.CompositeExplicitAutograd
    return torch.ops.aten.convolution_backward.default._op_dk(key, *arguments)


def _format(tensors):
    """Channels last as soon as one tensor is, like PyTorch's own choice for cuDNN."""
    last = {4: torch.channels_last, 5: torch.channels_last_3d}.get(tensors[0].dim())
    plain = torch.contiguous_format
    if last is None:
        return plain
    for t in tensors:
        if t.is_contiguous(memory_format = last) and not t.is_contiguous():
            return last
    return plain


def _convolution(input, weight, padding, stride, dilation, *rest):
    # Depthwise: 0.06 ms in float16 against 0.20.
    half = input.dtype == weight.dtype == HALF and input.device.index in SLOW
    half = half and weight.shape[1] > 1
    sides = zip(input.shape[2:], weight.shape[2:], padding, stride, dilation)
    shape = [(n + 2 * p - d * (k - 1) - 1) // s + 1 for n, k, p, s, d in sides]
    shape, layout = (input.shape[0], weight.shape[0], *shape), _format((input, weight))

    def run(x, w):
        out = torch.empty(shape, dtype = x.dtype, device = x.device, memory_format = layout)
        _convolve(out, x, w, padding, stride, dilation, *rest)
        return out

    if half:
        try:
            out = run(input.to(FULL), weight.to(FULL)).to(HALF)
            CALLS["convolution"] += 1
            return out
        except torch.OutOfMemoryError:
            CALLS["no_memory"] += 1
    return run(input, weight)


def _convolution_backward(grad, input, weight, *rest):
    if grad.dtype == input.dtype == weight.dtype == HALF and input.device.index in SLOW:
        try:
            wide = _convolve_backward(grad.to(FULL), input.to(FULL), weight.to(FULL), *rest)
            CALLS["convolution"] += 1
            return tuple(None if t is None else t.to(HALF) for t in wide)
        except torch.OutOfMemoryError:
            CALLS["no_memory"] += 1
    return _convolve_backward(grad, input, weight, *rest)


_KERNELS = {
    "_scaled_dot_product_efficient_attention": _attention,
    "_scaled_dot_product_efficient_attention_backward": _attention_backward,
    "mm": _mm,
    "mm.out": _mm_out,
    "mm.dtype": _mm,
    "mm.dtype_out": _mm_out,
    "bmm": _bmm,
    "bmm.out": _bmm_out,
    "bmm.dtype": _bmm,
    "bmm.dtype_out": _bmm_out,
    "addmm": _addmm,
    "addmm.out": _addmm_out,
    "addmm.dtype": _addmm,
    "addmm.dtype_out": _addmm_out,
    "addmm_": _addmm_,
    # Not baddbmm.out and baddbmm.dtype_out: _multiply is made of them.
    "baddbmm": _baddbmm,
    "baddbmm.dtype": _baddbmm,
    "baddbmm_": _baddbmm_,
    "cudnn_convolution": _convolution,
    "convolution_backward": _convolution_backward,
}


def register(key: str = "CUDA") -> None:
    if _LIBRARY:
        return
    import warnings

    library = torch.library.Library("aten", "IMPL")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "Overriding a previously registered kernel"
        for name, kernel in _KERNELS.items():
            operator, _, overload = name.partition(".")
            if (overload or "default") in getattr(torch.ops.aten, operator).overloads():
                library.impl(name, kernel, key)
    _LIBRARY.append(library)


def _timed(index: int) -> float:
    """float16 seconds over float32 seconds of one product."""
    device, best = torch.device("cuda", index), {HALF: math.inf, FULL: math.inf}
    with torch.inference_mode():
        pairs = {
            d: [torch.ones(1, size, 2048, dtype = d, device = device) for size in (1024, 2048)]
            for d in best
        }
        for _ in range(
            4
        ):  # in turn, as the clock rises meanwhile; the first round loads the kernels
            for dtype, (a, b) in pairs.items():
                torch.cuda.synchronize(device)
                begin = time.perf_counter()
                torch.baddbmm(a, a, b, beta = 0, out = torch.empty_like(a))
                torch.cuda.synchronize(device)
                best[dtype] = min(best[dtype], time.perf_counter() - begin)
    return best[HALF] / best[FULL]


def without_tensor_cores(index: int) -> bool:
    return (
        tuple(torch.cuda.get_device_capability(index)[:2]) == _TURING
        and torch.cuda.get_device_properties(index).multi_processor_count <= _MOST_PROCESSORS
    )


def _slow(index: int) -> bool:
    return without_tensor_cores(index) and _timed(index) >= _LEAD


def _asked() -> str:
    return (os.environ.get(ENV) or "").strip().lower()


def float32_products_on_gtx16() -> bool:
    """True when a visible card got float32 products. UNSLOTH_SLOW_HALF_FLOAT32: 0 never, 1 on every NVIDIA card."""
    asked = _asked()
    try:
        if (
            asked in ("0", "off", "false", "no")
            or getattr(torch.version, "hip", None)
            or not torch.cuda.is_available()
        ):
            return False
        cards = range(torch.cuda.device_count())
        if asked in ("1", "on", "true", "yes"):
            SLOW.update(cards)
        elif _slow(0):
            # Python kernels answer for every visible card, so a quicker first card, where models load, goes without.
            SLOW.update(i for i in cards if i == 0 or _slow(i))
        if not SLOW:
            return False
        register()
    except Exception:  # noqa: BLE001 - only a speed-up
        logger.debug("the float16 speed of this card is not known", exc_info = True)
        SLOW.clear()
        return False
    from ._gtx10_attention import TIMED_SLOW

    TIMED_SLOW.update(SLOW)
    logger.info(
        "Float16 matrix products run in float32 on %s", torch.cuda.get_device_name(min(SLOW))
    )
    return True
