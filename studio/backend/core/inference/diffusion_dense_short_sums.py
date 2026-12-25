# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""16-bit matrix products of a denoiser with short fp16 sums on RTX 40 cards (``diffusion_dense_short_sums_cuda``).

cuBLAS adds bf16 products up in fp32, which an RTX 40 card does at half its fp16 rate. Here the weight rows are scaled
by powers of two and kept as fp16 IN PLACE (no second copy), the input rows are scaled per call, and only 64 products
at a time are added in fp16. A layer's weight dtype decides its path: fp16 = this kernel, bf16 = the stock product, so
weights that streaming brings back from their untouched host copies run as before.

Used with the speed tiers that compile (never with Speed off, whose pictures stay bit-identical), on a card that
passed ``verify``: bit-exact on integers, an error close to one bf16 rounding, and faster than cuBLAS as measured
there. The verdict is kept on disk. ``UNSLOTH_DIFFUSION_DENSE_SHORT_SUMS=0`` switches it off."""

from __future__ import annotations

import os
import re
import threading
import time
import weakref
from typing import Any, Callable, Iterable, Optional

from . import diffusion_dense_short_sums_cuda as source

ENV = "UNSLOTH_DIFFUSION_DENSE_SHORT_SUMS"
SPEED_OPTIM = "dense_short_sums"
_OFF_WORDS = ("0", "off", "false", "no", "none")
# The one architecture it was measured on.
_CAPS = frozenset({(8, 9)})
_DEVICE = "cuda"
_NAMES = ("transformer", "transformer_2", "unconditional_transformer")
# Layers that see one row per picture or are too small to matter.
_SKIP = re.compile(r"norm|modul|mod_|_mod|adaln|embed|time|lora_", re.IGNORECASE)
_MIN_ELEMS = 1 << 20
_CHUNK = 1 << 24
_COMPUTE_ATTR = "_unsloth_short_sums_dtype"
_SCALE_ATTR = "_unsloth_short_sums_scale"
_MARK = "_unsloth_short_sums"
_WRITES_ATTR = "_unsloth_short_sums_writes"
_OP_NAME = "unsloth_studio::bf16_short_sums_rt"

# verify(): the kernel's error over that of one clean bf16 rounding, and the least gain over cuBLAS.
_ERROR_RANDOM = 1.15
_ERROR_OUTLIERS = 1.5
_MIN_GAIN = 1.05
_CHECK_FREE_BYTES = 512 << 20
_AWAKE_S = 0.4
_ROUNDS = 4
_ROUND_S = 0.02
IDLE_S = 1.0

_LOCK = threading.RLock()
_CLASS: list = []
_KERNELS: dict = {}
_STORE: list = []
_STATE: dict = {
    "verdict": {},  # card -> {"ok": bool, ...}
    "failed": {},  # card -> why a launch failed: its layers take the bf16 product from then on
    "calls": 0,
    "op": None,
}


def enabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() not in _OFF_WORDS


def card_index(target: Any) -> Optional[int]:
    """The card of ``target`` if the kernel is meant for it: one visible RTX 40, bf16. Never raises."""
    try:
        import torch

        if (
            not enabled()
            or getattr(target, "device", None) != "cuda"
            or getattr(target, "dtype", None) is not torch.bfloat16
            or not torch.version.cuda
            or getattr(torch.version, "hip", None)
            # a second card may hold a replica or half of the blocks: not covered yet
            or torch.cuda.device_count() != 1
            or tuple(torch.cuda.get_device_capability(0)) not in _CAPS
        ):
            return None
        from .diffusion_int8_attention_cuda import nvrtc_arch_supported

        return 0 if nvrtc_arch_supported(torch.cuda.get_device_capability(0)) else None
    except Exception:  # noqa: BLE001 - unknown card: the stock product stays
        return None


# ------------------------------------------------------------------------------------------------ the product


def _kernels(index: int) -> dict:
    found = _KERNELS.get(index)
    if found is None:
        import torch

        from . import diffusion_int8_attention_cuda as cuda
        with _LOCK:
            found = cuda.load_module(
                index,
                tuple(torch.cuda.get_device_capability(index)),
                source.SOURCE,
                (source.GEMM, source.SCALE),
                {},
            )
            found[source.GEMM].allow_shared(source.SHARED_BYTES)
            _KERNELS[index] = found
    return found


def _is_oom(exc: BaseException) -> bool:
    from .diffusion_fp8_unit_scale import _is_oom as is_oom
    return bool(is_oom(exc))


def _aligned(t: Any) -> bool:
    return t.is_contiguous() and int(t.data_ptr()) % 16 == 0


def _launch(x: Any, w: Any, scale: Any, bias: Optional[Any]) -> Any:
    """``x`` [M, K] bf16 times the scaled fp16 ``w`` [N, K]: [M, N] bf16. Both launches go to the current stream."""
    import torch

    from .diffusion_int8_attention_cuda import int_bits

    index = x.device.index
    kernels = _kernels(index)
    if not _aligned(x):
        x = x.clone(memory_format = torch.contiguous_format)
    m, k = x.shape
    n = w.shape[0]
    out = torch.empty((m, n), device = x.device, dtype = torch.bfloat16)
    x16 = torch.empty((m, k), device = x.device, dtype = torch.float16)
    xs = torch.empty(m, device = x.device, dtype = torch.float32)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    kernels[source.SCALE].launch(
        (m, 1),
        source.THREADS,
        (x.data_ptr(), x16.data_ptr(), xs.data_ptr(), int_bits(k)),
        0,
        stream,
    )
    kernels[source.GEMM].launch(
        (-(-m // source.BLOCK_M) * (n // source.BLOCK_N), 1),
        source.THREADS,
        (
            x16.data_ptr(),
            w.data_ptr(),
            xs.data_ptr(),
            scale.data_ptr(),
            0 if bias is None else bias.data_ptr(),
            out.data_ptr(),
            int_bits(m),
            int_bits(n),
            int_bits(k),
        ),
        source.SHARED_BYTES,
        stream,
    )
    return out


def unpacked(w: Any, scale: Any) -> Any:
    """The bf16 weight a scaled fp16 one stands for (exact but for entries far below their row's largest)."""
    import torch

    out = torch.empty(w.shape, device = w.device, dtype = torch.bfloat16)
    for rows, part, up in zip(out.split(2048), w.split(2048), scale.split(2048)):
        rows.copy_(part.to(torch.float32).mul_(up[:, None]))
    return out


def _run(x: Any, w: Any, scale: Any, bias: Optional[Any]) -> Any:
    import torch
    import torch.nn.functional as F

    flat = x.reshape(-1, x.shape[-1])
    if x.is_cuda and flat.shape[0] and not _STATE["failed"].get(x.device.index):
        try:
            out = _launch(flat, w, scale, bias)
            _STATE["calls"] += 1
            return out.view(*x.shape[:-1], w.shape[0])
        except Exception as exc:  # noqa: BLE001 - this card keeps the bf16 product
            if _is_oom(exc):
                raise
            _STATE["failed"][x.device.index] = f"{type(exc).__name__}: {exc}"[:500]
    return F.linear(x, unpacked(w, scale), bias)


def _op() -> Any:
    """``_run`` as one opaque op, as the fp8 product: Inductor neither splits nor inlines it."""
    if _STATE["op"] is None:
        import torch
        with _LOCK:
            if _STATE["op"] is None:

                @torch.library.custom_op(
                    _OP_NAME,
                    mutates_args = (),
                    schema = "(Tensor x, Tensor w, Tensor scale, Tensor? bias) -> Tensor",
                )
                def _bf16_short_sums_rt(x, w, scale, bias):
                    return _run(x, w, scale, bias)

                @_bf16_short_sums_rt.register_fake
                def _(x, w, scale, bias):
                    return x.new_empty((*x.shape[:-1], w.shape[0]), dtype = torch.bfloat16)

                _STATE["op"] = torch.ops.unsloth_studio.bf16_short_sums_rt.default
    return _STATE["op"]


# ------------------------------------------------------------------------------------------------- the layers


def linear_class() -> Any:
    if not _CLASS:
        import torch
        import torch.nn.functional as F

        op = _op()

        class ShortSumLinear(torch.nn.Linear):
            """A Linear whose fp16 weight is scaled by row; with a bf16 weight it is a stock Linear."""

            def forward(self, x):
                weight = self.weight
                if weight.dtype is not torch.float16:
                    return F.linear(x, weight, self.bias)
                return op(
                    x if x.dtype is torch.bfloat16 else x.to(torch.bfloat16),
                    weight,
                    self._unsloth_short_sums_scale,
                    self.bias,
                )

            def _apply(
                self,
                fn,
                recurse = True,
            ):
                # a cast (.float(), .to(bf16)) must see the real weight, and the scales follow a move
                if self.weight.dtype is torch.float16:
                    probe = torch.empty(0, dtype = torch.float16, device = self.weight.device)
                    if fn(probe).dtype is not torch.float16:
                        restore_(self)
                setattr(self, _SCALE_ATTR, _moved(fn, getattr(self, _SCALE_ATTR)))
                return super()._apply(fn, recurse)

            def _save_to_state_dict(self, destination, prefix, keep_vars):
                super()._save_to_state_dict(destination, prefix, keep_vars)
                if self.weight.dtype is torch.float16:
                    destination[prefix + "weight"] = unpacked(
                        self.weight.detach(), getattr(self, _SCALE_ATTR)
                    )

        _CLASS.append(ShortSumLinear)
    return _CLASS[0]


def _moved(fn: Callable[[Any], Any], scale: Any) -> Any:
    """``scale`` where ``fn`` puts tensors, still fp32."""
    out = fn(scale)
    return out if out.dtype == scale.dtype else scale.to(out.device)


def is_short_sum_linear(module: Any) -> bool:
    return bool(_CLASS) and type(module) is _CLASS[0]


def _row_exponents(w: Any) -> Any:
    """Per row the power of two that brings its largest magnitude to [8, 16) when divided out, as int32."""
    import torch

    top = torch.cat([part.abs().amax(1) for part in w.split(max(1, _CHUNK // w.shape[1]))])
    top = top.to(torch.float32)
    exponents = torch.frexp(top).exponent - 4
    # inf / NaN marks the layer as one to leave alone
    return torch.where(torch.isfinite(top), exponents, torch.full_like(exponents, 1 << 20))


def _scale_in_place(w: Any, exponents: Any) -> tuple:
    """Turns the bf16 storage of ``w`` into scaled fp16; returns (that storage as fp16, the fp32 row scales)."""
    import torch

    one = torch.ones(exponents.shape, dtype = torch.float32, device = w.device)
    scale, down = torch.ldexp(one, exponents), torch.ldexp(one, -exponents)
    w16 = w.view(torch.float16)
    rows = max(1, _CHUNK // w.shape[1])
    # allocated before the first write: running out of memory half way would leave a weight half scaled
    wide = torch.empty((min(rows, w.shape[0]), w.shape[1]), dtype = torch.float32, device = w.device)
    for part, part16, factor in zip(w.split(rows), w16.split(rows), down.split(rows)):
        buffer = wide[: part.shape[0]]
        torch.mul(buffer.copy_(part), factor[:, None], out = buffer)
        part16.copy_(buffer)
    return w16, scale


def restore_(linear: Any) -> None:
    """Back to a stock bf16 weight, in storage of its own."""
    import torch
    if linear.weight.dtype is torch.float16:
        with torch.no_grad():
            linear.weight.data = unpacked(linear.weight.data, getattr(linear, _SCALE_ATTR))


def _plain(linear: Any) -> bool:
    import torch
    return (
        type(linear) is torch.nn.Linear
        and "forward" not in linear.__dict__
        and isinstance(linear.weight, torch.Tensor)
        and type(linear.weight.data) is torch.Tensor
    )


def _fits(linear: Any, index: int) -> bool:
    import torch
    w, bias = linear.weight.data, linear.bias
    return bool(
        w.dtype is torch.bfloat16
        and w.dim() == 2
        and w.device.type == _DEVICE
        and (w.device.index or 0) == index
        and w.shape[0] % source.BLOCK_N == 0
        and w.shape[1] % source.BLOCK_K == 0
        and w.numel() >= _MIN_ELEMS
        and _aligned(w)
        and (
            bias is None
            or (bias.dtype is torch.bfloat16 and bias.device == w.device and bias.is_contiguous())
        )
    )


def _span(t: Any) -> Optional[tuple]:
    try:
        if t.device.type != _DEVICE or not t.numel():
            return None
        start = int(t.data_ptr())
        last = sum((n - 1) * abs(s) for n, s in zip(t.shape, t.stride()))
        return (start, start + (last + 1) * t.element_size())
    except Exception:  # noqa: BLE001 - a subclass without plain storage overlaps nothing convertible
        return None


def _held(value: Any) -> Iterable[Any]:
    """``value`` and, for a record kept in a tuple, list or dict, what it holds."""
    yield value
    if isinstance(value, dict):
        yield from value.values()
    elif isinstance(value, (tuple, list)):
        yield from value


def _groups(root: Any, index: int) -> list:
    """[(linear, [(part, first row), ...])]: every layer of the blocks whose weight nothing else uses. ``parts`` are
    the to_q / to_k / to_v that a joined product (``_share_storage``) left as row views of its weight."""
    import torch

    from .diffusion_manual_cast import _first_float_owner

    first = _first_float_owner(root, ())
    inside: dict = {}  # linear -> its name, joined ones under the name of the module that keeps them
    uses: dict = {}  # id(tensor) -> [tensor, linears it is the weight of, other uses]

    def note(t: Any, linear: Any = None) -> None:
        entry = uses.setdefault(id(t), [t, [], 0])
        if linear is not None and all(linear is not other for other in entry[1]):
            entry[1].append(linear)
        elif linear is None:
            entry[2] += 1

    for name, module in root.named_modules():
        if isinstance(module, torch.nn.Linear):
            inside.setdefault(module, name)
        for key, param in module._parameters.items():
            if param is not None:
                note(param, module if key == "weight" and module in inside else None)
        for buffer in module._buffers.values():
            if buffer is not None:
                note(buffer)
        for key, value in list(module.__dict__.items()):
            if key in ("_parameters", "_buffers", "_modules"):
                continue
            for item in _held(value):
                if isinstance(item, torch.nn.Linear) and item not in inside:
                    inside[item] = f"{name}.{key}"
                    note(item.weight, item)
                    if item.bias is not None:
                        note(item.bias)
                elif isinstance(item, torch.Tensor):
                    note(item)

    spans = []
    for t, linears, others in uses.values():
        span = _span(t)
        if span is not None:
            spans.append((span[0], -span[1], span[1], t, linears, others))
    spans.sort(key = lambda s: s[:2])

    out = []
    i = 0
    while i < len(spans):
        end, j = spans[i][2], i + 1
        while j < len(spans) and spans[j][0] < end:
            end = max(end, spans[j][2])
            j += 1
        cluster, i = spans[i:j], j
        start, _, stop, _t, linears, others = cluster[0]
        if others or len(linears) != 1 or end != stop:
            continue
        whole = linears[0]
        name = inside.get(whole, "")
        if (
            not _plain(whole)
            or not _fits(whole, index)
            or name == first
            or re.search(r"(^|\.)\d+\.", name) is None
            or _SKIP.search(name.split(".", 1)[-1] if "." in name else name)
        ):
            continue
        row = whole.weight.shape[1] * 2
        parts = []
        for p_start, _, _p_stop, p, p_linears, p_others in cluster[1:]:
            if (
                p_others
                or len(p_linears) != 1
                or not _plain(p_linears[0])
                or p.dtype is not torch.bfloat16
                or p.dim() != 2
                or p.shape[1] * 2 != row
                or not p.is_contiguous()
                or (p_start - start) % row
            ):
                parts = None
                break
            parts.append((p_linears[0], (p_start - start) // row))
        if parts is not None:
            out.append((whole, parts))
    return out


def _resident(module: Any) -> bool:
    """No hook moves this denoiser, or every offload group of it is pinned on the card."""
    from .diffusion_memory import _offload_groups

    if any(getattr(sub, "_hf_hook", None) is not None for sub in module.modules()):
        return False
    groups = _offload_groups(module)
    if groups:
        return all(getattr(g, "_unsloth_resident", False) for g in groups)
    registry = getattr(module, "_diffusers_hook", None)
    return not any("offload" in str(key) for key in (getattr(registry, "hooks", None) or {}))


def _convert(groups: list) -> int:
    import torch

    if not groups:
        return 0
    cls = linear_class()
    from .diffusion_manual_cast import _patch_peft_adapter_dtype

    # PEFT would give new adapters the storage dtype
    _patch_peft_adapter_dtype()
    done = 0
    with torch.no_grad():
        exponents = [_row_exponents(whole.weight.data) for whole, _parts in groups]
        # one sync for the whole model
        usable = torch.stack([(e.abs() < 100).all() for e in exponents]).tolist()
        for (whole, parts), exponent, ok in zip(groups, exponents, usable):
            if not ok:
                continue
            w16, scale = _scale_in_place(whole.weight.data, exponent)
            for linear, first in ((whole, 0), *parts):
                n = linear.weight.shape[0]
                linear.weight.data = w16[first : first + n]
                setattr(linear, _SCALE_ATTR, scale[first : first + n])
                setattr(linear, _COMPUTE_ATTR, torch.bfloat16)
                linear.__class__ = cls
            done += 1
    return done


def denoisers(pipe: Any) -> list:
    import torch

    found = []
    for name in _NAMES:
        module = getattr(pipe, name, None)
        if isinstance(module, torch.nn.Module) and all(module is not m for m in found):
            found.append(module)
    return found


def _writer_busy(pipe: Any) -> bool:
    """A cache write of the freshly cast denoiser reads its live tensors: they must keep their values until it ends."""
    for attr in (_WRITES_ATTR, "_unsloth_cast_writes"):
        writes = getattr(pipe, attr, None)
        if writes is None or writes._finished.is_set():
            continue
        if any(c.component in _NAMES for c in writes._cands):
            return True
    return False


def engage(
    pipe: Any,
    target: Any,
    logger: Any = None,
    *,
    active: bool = True,
    measure: bool = False,
    writes: Any = None,
) -> int:
    """Move the denoiser's bf16 products to the kernel; returns how many. After placement and after every pass that
    joins or swaps layers, before the first trace or graph capture. ``active``: the load runs a speed tier now (False
    only remembers ``writes``, the pending cache write of its cast weights). ``measure``: check the card now if no
    verdict is known (else this load keeps the stock product and ``check_when_idle`` prepares the next). Never raises."""
    index = card_index(target)
    if index is None:
        return 0
    n = 0
    if writes is not None:
        try:
            setattr(pipe, _WRITES_ATTR, writes)
        except Exception:  # noqa: BLE001 - unknown later on: this load stays as it is
            return 0
    if not active:
        return 0
    try:
        from .diffusion_transformer_quant import transformer_is_quantised

        if verdict(index, measure = measure) is not True:
            return 0
        if _writer_busy(pipe):
            if logger is not None:
                logger.info(
                    "diffusion.dense_short_sums: this load keeps cuBLAS (its weights are being cached)"
                )
            return 0
        for module in denoisers(pipe):
            # dense denoisers only: a quantised one has kernels of its own and caches that read its live tensors
            if transformer_is_quantised(module) or not _resident(module):
                continue
            count = _convert(_groups(module, index))
            if count:
                setattr(module, _MARK, True)
            n += count
    except Exception as exc:  # noqa: BLE001 - a layer is either converted or untouched
        if logger is not None:
            logger.warning("diffusion.dense_short_sums: stopped after %d layer(s): %s", n, exc)
        return n
    if n and logger is not None:
        logger.info(
            "diffusion.dense_short_sums: %d 16-bit layer(s) multiply with short fp16 sums", n
        )
    return n


def repinned(module: Any, logger: Any = None) -> int:
    """Offload groups came back to the card from their bf16 host copies: scale the converted layers again."""
    if not getattr(module, _MARK, False):
        return 0
    import torch

    n = 0
    try:
        with torch.no_grad():
            for sub in module.modules():
                if (
                    is_short_sum_linear(sub)
                    and sub.weight.dtype is torch.bfloat16
                    and sub.weight.device.type == _DEVICE
                ):
                    exponent = _row_exponents(sub.weight.data)
                    w16, scale = _scale_in_place(sub.weight.data, exponent)
                    # in place: a compiled block or a recorded graph holds these addresses
                    getattr(sub, _SCALE_ATTR).copy_(scale)
                    sub.weight.data = w16
                    n += 1
    except Exception as exc:  # noqa: BLE001 - a layer still in bf16 runs the stock product
        if logger is not None:
            logger.warning("diffusion.dense_short_sums: %d layer(s) scaled again, then: %s", n, exc)
    return n


# --------------------------------------------------------------------------------------------- is it worth it


def _store() -> Any:
    if not _STORE:
        from .diffusion_probe_cache import Namespace
        _STORE.append(
            Namespace(
                "dense_short_sums",
                ("diffusion_dense_short_sums.py", "diffusion_dense_short_sums_cuda.py"),
                quant_sources = False,
            )
        )
    return _STORE[0]


def verdict(index: int, measure: bool = False) -> Optional[bool]:
    """Whether the kernel serves card ``index``; None = not checked yet."""
    if _STATE["failed"].get(index):
        return False
    known = _STATE["verdict"].get(index)
    if known is None:
        try:
            stored = _store().get(f"cuda:{index}", "verdict")
        except Exception:  # noqa: BLE001
            stored = None
        if isinstance(stored, dict) and isinstance(stored.get("ok"), bool):
            known = _STATE["verdict"][index] = dict(stored, stored = True)
        elif measure:
            known = verify(index)
    return None if known is None else bool(known["ok"])


def cache_fields(
    target: Any,
    *,
    dense: bool,
    measure: bool = False,
) -> dict:
    """What a compile-cache key gains when a dense load will run the kernel: its graphs are other graphs, and a bundle
    saved without them would be found, not fit, and never be replaced. Empty otherwise, so other keys hold."""
    index = card_index(target) if dense else None
    if index is None or verdict(index, measure = measure) is not True:
        return {}
    return {SPEED_OPTIM: True}


def _error(out: Any, exact: Any) -> float:
    return float((out.double() - exact).square().sum().sqrt() / exact.square().sum().sqrt())


def _operands(kind: str, device: str, m: int, k: int, n: int) -> tuple:
    """bf16 (x, w): token rows and weight rows of spread-out size; ``outliers``: a few input channels and weight
    entries far above the rest, and a mean, as real activations have."""
    import torch

    g = torch.Generator(device = device).manual_seed(11)

    def rand(*shape):
        return torch.randn(shape, generator = g, device = device)

    x, w = rand(m, k), rand(n, k).mul_(0.02)
    x.mul_(torch.exp(rand(m, 1)))
    w.mul_(torch.exp(rand(n, 1).mul_(0.5)))
    if kind == "outliers":
        x[:, :: max(1, k // 6)] *= 40.0
        x += 0.5 * x.abs().mean(1, keepdim = True)
        w[:, 7 :: max(1, k // 9)] *= 12.0
    return x.to(torch.bfloat16), w.to(torch.bfloat16)


def _scaled(w: Any) -> tuple:
    return _scale_in_place(w.clone(), _row_exponents(w))


def _exact_on_integers(device: str) -> bool:
    """Integer operands: every fp16 sum of 64 and the total are exact, so the kernel must match bit for bit. An odd
    row count, a last tile of 44 rows, with and without bias."""
    import torch

    g = torch.Generator(device = "cpu").manual_seed(5)
    m, k, n = 301, 832, 384

    def ints(top, *shape):
        return torch.randint(-top, top + 1, shape, generator = g).to(torch.float32)

    x = (ints(5, m, k) * 2.0 ** ints(3, m, 1)).to(device, torch.bfloat16)
    w = (ints(5, n, k) * 2.0 ** ints(3, n, 1)).to(device, torch.bfloat16)
    bias = (ints(64, n) / 4).to(device, torch.bfloat16)
    w16, scale = _scaled(w)
    exact = x.double() @ w.double().t()
    return all(
        torch.equal(
            _launch(x, w16, scale, b),
            (exact if b is None else exact + b.double()).to(torch.float32).to(torch.bfloat16),
        )
        for b in (None, bias)
    )


def _race(x: Any, w: Any, w16: Any, scale: Any) -> tuple:
    """(cuBLAS ms, kernel ms, every round's gain), mirrored, on a card that has worked for ``_AWAKE_S``."""
    import torch
    import torch.nn.functional as F

    def stock():
        return F.linear(x, w)

    def ours():
        return _launch(x, w16, scale, None)

    def timed(fn, reps):
        torch.cuda.synchronize(x.device)
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize(x.device)
        return (time.perf_counter() - t) / reps

    begin = time.perf_counter()
    while time.perf_counter() - begin < _AWAKE_S:
        each = max(timed(stock, 8), timed(ours, 8))
    reps = max(4, int(_ROUND_S / each) + 1)
    a, b = [], []
    for i in range(_ROUNDS):
        for fn, ms in ((stock, a), (ours, b)) if i % 2 == 0 else ((ours, b), (stock, a)):
            ms.append(timed(fn, reps) * 1e3)
    return min(a), min(b), [p / q for p, q in zip(a, b)]


def verify(index: int) -> Optional[dict]:
    """Checks and times the kernel on the card, about a second; keeps the verdict. None: no verdict (no memory now)."""
    import torch
    import torch.nn.functional as F

    with _LOCK:
        known = _STATE["verdict"].get(index)
        if known is not None:
            return known
        info: dict = {"ok": False}
        device = f"cuda:{index}"
        try:
            free = torch.cuda.mem_get_info(index)[0]
            free += torch.cuda.memory_reserved(index) - torch.cuda.memory_allocated(index)
            if free < _CHECK_FREE_BYTES:
                return None
            with torch.no_grad(), torch.cuda.device(index):
                info["exact"] = _exact_on_integers(device)
                info["error"] = {}
                for kind in ("random", "outliers"):
                    x, w = _operands(kind, device, 512, 3072, 1024)
                    exact = x.double() @ w.double().t()
                    clean = _error(exact.to(torch.float32).to(torch.bfloat16), exact)
                    info["error"][kind] = [
                        round(_error(out, exact) / clean, 3)
                        for out in (_launch(x, *_scaled(w), None), F.linear(x, w))
                    ]
                    del exact
                close = all(
                    ours <= max(limit, stock)
                    for (ours, stock), limit in zip(
                        info["error"].values(), (_ERROR_RANDOM, _ERROR_OUTLIERS)
                    )
                )
                if info["exact"] and close:
                    x, w = _operands("random", device, 4096, 3072, 3072)
                    stock_ms, ours_ms, gains = _race(x, w, *_scaled(w))
                    info["ms"] = [round(stock_ms, 4), round(ours_ms, 4)]
                    info["gain"] = round(sorted(gains)[len(gains) // 2], 3)
                    info["ok"] = info["gain"] >= _MIN_GAIN and min(gains) >= 1.0
                x = w = None
        except Exception as exc:  # noqa: BLE001 - no kernel on this card
            if _is_oom(exc):
                return None
            info["ok"], info["why"] = False, f"{type(exc).__name__}: {exc}"[:500]
        _STATE["verdict"][index] = info
        if "why" not in info:
            try:
                _store().put(f"cuda:{index}", "verdict", info)
            except Exception:  # noqa: BLE001 - measured again by the next process
                pass
        return info


def check_when_idle(
    pipe: Any,
    target: Any,
    lock: Any,
    renders: Callable[[], Optional[int]],
    logger: Any = None,
) -> Optional[threading.Thread]:
    """Checks the card on a thread once the first picture is out and nobody works, so no load or picture waits for it.
    ``renders``: pictures made with this load, None once it is gone."""
    index = card_index(target)
    if index is None or verdict(index) is not None:
        return None
    held = weakref.ref(pipe)
    del pipe

    def body() -> None:
        from .diffusion_cuda_graph import hold_device_off_capture, run_if_capture_idle
        from .diffusion_vae_fold_race import _last_request, _lower_thread_priority, studio_busy

        _lower_thread_priority()
        quiet = time.monotonic()
        while held() is not None and verdict(index) is None:
            time.sleep(0.25)
            made = renders()
            if made is None:
                return
            if made < 1 or studio_busy():
                quiet = time.monotonic()
                continue
            if time.monotonic() - max(quiet, _last_request()) < IDLE_S:
                continue
            if not lock.acquire(blocking = False):
                continue
            try:
                with hold_device_off_capture(index) as safe:
                    info = verify(index) if safe else None
                if info is not None:
                    import torch
                    run_if_capture_idle(torch.cuda.empty_cache)
                    if logger is not None:
                        logger.info("diffusion.dense_short_sums: card check %s", info)
            except Exception as exc:  # noqa: BLE001 - checked again by the next load
                if logger is not None:
                    logger.warning("diffusion.dense_short_sums: card check failed: %s", exc)
                return
            finally:
                lock.release()
            quiet = time.monotonic()

    thread = threading.Thread(target = body, name = "dense-short-sums-check", daemon = True)
    thread.start()
    return thread


def describe() -> dict:
    return {
        "enabled": enabled(),
        "verdict": {i: dict(v) for i, v in _STATE["verdict"].items()},
        "failed": dict(_STATE["failed"]),
        "calls": _STATE["calls"],
    }
