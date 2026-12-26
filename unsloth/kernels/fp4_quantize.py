# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""NVFP4 / MXFP4 weight quantizers; both formats decode as e2m1 * scale / global_scale."""

import os

import torch

__all__ = [
    "NVFP4_WEIGHT_QUANT_ENV",
    "MXFP4_WEIGHT_QUANT_ENV",
    "nvfp4_weight_quant_method",
    "mxfp4_weight_quant_method",
    "nvfp4_quantize_weight",
    "mxfp4_quantize_weight",
    "fp4_quantize_weight",
]

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MAX = 6.0
_E2M1_MIDS = torch.tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0))
_E4M3_MAX = 448.0
_E4M3_MAX_4OVER6 = 256.0  # largest max / 4 block scale (256 * 6 / 4 = 384) that still fits 448
NVFP4_GROUP = 16
MXFP4_GROUP = 32
# e4m3 holds 2^-9 (subnormal) .. 2^8 exactly, a span of 17 octaves.
_E4M3_POW2_SPAN = 17
_CHUNK_ELEMENTS = 1 << 23
# A larger global scale is inf in fp32, and 0 * inf decodes all-zero blocks to NaN.
_FP32_POW2_MAX = 2.0**127

NVFP4_WEIGHT_QUANT_ENV = (
    "UNSLOTH_NVFP4_WEIGHT_QUANT"  # same name and values as unsloth_zoo / Studio
)
_NVFP4_METHODS = {
    "max6": "max6",
    "max/6": "max6",
    "rtn": "max6",
    "torchao": "max6",
    "off": "max6",
    "0": "max6",
    "4over6": "4over6",
    "4/6": "4over6",
    "four_over_six": "4over6",
    "fouroversix": "4over6",
    "on": "4over6",
    "1": "4over6",
}
MXFP4_WEIGHT_QUANT_ENV = "UNSLOTH_MXFP4_WEIGHT_QUANT"  # same name and values as unsloth_zoo
_MXFP4_METHODS = {
    "rtn": "rtn",
    "ocp": "rtn",
    "off": "rtn",
    "0": "rtn",
    "mse": "mse",
    "search": "mse",
    "on": "mse",
    "1": "mse",
}
_MXFP4_DEFAULT_METHOD = "mse"


def nvfp4_weight_quant_method(method = None):
    """`4over6` picks the lower-error of max -> 6 and max -> 4 per block."""
    raw = method if method is not None else os.environ.get(NVFP4_WEIGHT_QUANT_ENV, "")
    value = str(raw).strip().lower().replace("-", "_").replace(" ", "")
    if value == "":
        return "4over6"
    if value not in _NVFP4_METHODS:
        raise ValueError(f"Unsloth: {NVFP4_WEIGHT_QUANT_ENV}={raw!r} is not one of max6, 4over6")
    return _NVFP4_METHODS[value]


def mxfp4_weight_quant_method(method = None):
    """`mse` picks per block the OCP exponent or the next one up by squared error."""
    raw = method if method is not None else os.environ.get(MXFP4_WEIGHT_QUANT_ENV, "")
    value = str(raw).strip().lower().replace("-", "_").replace(" ", "")
    if value == "":
        return _MXFP4_DEFAULT_METHOD
    if value not in _MXFP4_METHODS:
        raise ValueError(f"Unsloth: {MXFP4_WEIGHT_QUANT_ENV}={raw!r} is not one of rtn, mse")
    return _MXFP4_METHODS[value]


def _round_e2m1(y):
    """E2M1 code (0..15, bit 3 = sign), saturating at 6, ties to the even code."""
    a = y.abs()
    # Bucketize puts ties on the lower code; 0.75, 1.75 and 3.5 must step up to the even code.
    idx = torch.bucketize(a, _E2M1_MIDS.to(device = a.device, dtype = a.dtype), out_int32 = True)
    idx += (a == 0.75) | (a == 1.75) | (a == 3.5)
    del a
    idx.add_((y < 0) & (idx > 0), alpha = 8)
    return idx.to(torch.uint8)


def _e2m1_to_float(codes):
    lut = torch.tensor(_E2M1, dtype = torch.float32, device = codes.device)
    values = lut[(codes & 7).long()]
    return torch.where((codes & 8).bool(), -values, values)


def _pack_nibbles(codes):
    # Even element in the low nibble, as compressed-tensors' NVFP4PackedCompressor.
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()


def chunk_rows(cols):
    return max(1, _CHUNK_ELEMENTS // cols)


def _check_weight(weight, group):
    if weight.dim() != 2:
        raise ValueError(f"Unsloth: FP4 quantization needs a 2-D weight, got {tuple(weight.shape)}")
    if weight.shape[1] % group:
        raise ValueError(
            f"Unsloth: FP4 quantization needs in_features divisible by {group}, got {weight.shape[1]}"
        )


def _nvfp4_candidate(blocks, bmax, g, top):
    s = (bmax / top * g).clamp(max = _E4M3_MAX).to(torch.float8_e4m3fn)
    decode = s.to(torch.float32) / g
    y = torch.where(decode[..., None] > 0, blocks / decode[..., None], torch.zeros_like(blocks))
    return _round_e2m1(y), s, decode


def _e2m1_magnitude(a):
    """Nearest E2M1 magnitude of a >= 0; must equal `_e2m1_to_float(_round_e2m1(a))`."""
    a = a.clamp(max = _E2M1_MAX)
    step = torch.where(a < 2.0, 0.5, torch.where(a < 4.0, 1.0, 2.0)).to(a.dtype)
    return torch.round(a / step) * step


def _block_error(ax, decode):
    d = decode[..., None]
    y = torch.where(d > 0, ax / d, torch.zeros_like(ax))
    return ((_e2m1_magnitude(y) * d - ax) ** 2).sum(dim = -1)


def _codes_at(blocks, decode):
    d = decode[..., None]
    return _round_e2m1(torch.where(d > 0, blocks / d, torch.zeros_like(blocks)))


def _nvfp4_pick_scales(blocks, bmax, g, method):
    """Under `4over6`, ties keep max -> 6."""
    if method == "max6":
        q, s, _ = _nvfp4_candidate(blocks, bmax, g, _E2M1_MAX)
        return q, s
    codes6 = (bmax / _E2M1_MAX * g).clamp(max = _E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
    codes4 = (bmax / 4.0 * g).clamp(max = _E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
    ax = blocks.abs()
    err6 = _block_error(ax, codes6.view(torch.float8_e4m3fn).to(torch.float32) / g)
    err4 = _block_error(ax, codes4.view(torch.float8_e4m3fn).to(torch.float32) / g)
    s = torch.where(err4 < err6, codes4, codes6).view(torch.float8_e4m3fn)
    del ax, err6, err4
    return _codes_at(blocks, s.to(torch.float32) / g), s


def _raise_clipping_exponents_(w, bmax, e):
    """Only blocks that clip at e are tried: up to 6 * 2^e the e + 1 grid is a subset of the e grid."""
    idx = ((bmax > _E2M1_MAX * torch.exp2(e)) & (e < 127)).nonzero(as_tuple = True)
    if idx[0].numel() == 0:
        return
    ax, ec = w[idx].abs(), e[idx]
    better = _block_error(ax, torch.exp2(ec + 1)) < _block_error(ax, torch.exp2(ec))
    e[idx] = torch.where(better, ec + 1, ec)


@torch.no_grad()
def nvfp4_quantize_weight(weight, method = None):
    """Returns packed uint8 [N, K / 2], e4m3 scales [N, K / 16] and the fp32 global scale [1]."""
    _check_weight(weight, NVFP4_GROUP)
    method = nvfp4_weight_quant_method(method)
    top = _E4M3_MAX_4OVER6 if method == "4over6" else _E4M3_MAX
    N, K = weight.shape
    low, high = torch.aminmax(weight)  # abs() would copy the whole weight
    amax = torch.maximum(-low, high).to(torch.float32)
    g = torch.where(amax > 0, (top * _E2M1_MAX) / amax, torch.ones_like(amax))
    g = g.clamp(max = _FP32_POW2_MAX)
    packed = torch.empty((N, K // 2), dtype = torch.uint8, device = weight.device)
    scales = torch.empty((N, K // NVFP4_GROUP), dtype = torch.float8_e4m3fn, device = weight.device)
    step = chunk_rows(K)
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        blocks = weight[r0:r1].to(torch.float32).view(r1 - r0, K // NVFP4_GROUP, NVFP4_GROUP)
        bmax = blocks.abs().amax(dim = -1)
        q, s = _nvfp4_pick_scales(blocks, bmax, g, method)
        packed[r0:r1] = _pack_nibbles(q.reshape(r1 - r0, K))
        scales[r0:r1] = s
        del blocks, bmax, q, s
    return packed, scales, g.reshape(1)


@torch.no_grad()
def mxfp4_quantize_weight(weight, method = None):
    """OCP MXFP4 in the NVFP4 kernel layout: each 32-group scale is written to both of its 16-groups."""
    _check_weight(weight, MXFP4_GROUP)
    method = mxfp4_weight_quant_method(method)
    N, K = weight.shape
    G = K // MXFP4_GROUP
    packed = torch.empty((N, K // 2), dtype = torch.uint8, device = weight.device)
    exps = torch.empty((N, G), dtype = torch.int16, device = weight.device)
    nonzero = torch.empty((N, G), dtype = torch.bool, device = weight.device)
    step = chunk_rows(K)
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        w = weight[r0:r1].to(torch.float32).view(r1 - r0, G, MXFP4_GROUP)
        bmax = w.abs().amax(dim = -1)
        e = torch.floor(torch.log2(bmax.clamp(min = 2.0**-126))) - 2
        e = torch.where(bmax > 0, e, torch.full_like(e, -127.0)).clamp(-127, 127)
        if method == "mse":
            _raise_clipping_exponents_(w, bmax, e)
        q = _round_e2m1(w / torch.exp2(e)[..., None])
        packed[r0:r1] = _pack_nibbles(q.reshape(r1 - r0, K))
        exps[r0:r1] = e.to(torch.int16)
        nonzero[r0:r1] = bmax > 0
        del w, bmax, e, q
    live = exps[nonzero]
    e_max = int(live.max()) if live.numel() else 0
    e_min = int(live.min()) if live.numel() else 0
    # All-zero blocks take the top scale so they never widen the exponent span.
    exps = torch.where(nonzero, exps, torch.full_like(exps, e_max))
    shift = 8 - e_max
    # 2^shift must be a finite fp32 global scale.
    if e_max - e_min <= _E4M3_POW2_SPAN and shift <= 127:
        scale = torch.exp2((exps + shift).to(torch.float32)).to(torch.float8_e4m3fn)
        global_scale = torch.tensor([2.0**shift], dtype = torch.float32, device = weight.device)
    else:
        scale = torch.exp2(exps.to(torch.float32)).to(torch.bfloat16)
        global_scale = torch.ones(1, dtype = torch.float32, device = weight.device)
    return packed, scale.repeat_interleave(2, dim = 1).contiguous(), global_scale


def fp4_quantize_weight(
    weight,
    fmt,
    method = None,
):
    if fmt == "nvfp4":
        return nvfp4_quantize_weight(weight, method)
    if fmt == "mxfp4":
        # `method` names an NVFP4 rule, so it is not passed to MXFP4.
        return mxfp4_quantize_weight(weight)
    raise ValueError(f"Unsloth: unknown FP4 format {fmt!r}; use 'nvfp4' or 'mxfp4'")
