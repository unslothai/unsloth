# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""bf16 products as short fp16 sums on RTX 40 cards. Weights are rewritten in place; ``give_back`` restores the exact bf16 bits."""

from __future__ import annotations

import copy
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
WRITES_ATTR = "_unsloth_short_sums_writes"
_NAMES = ("transformer", "transformer_2", "unconditional_transformer")
_SKIP = re.compile(r"norm|modul|mod_|_mod|adaln|embed|time|lora_", re.IGNORECASE)
_MIN_ELEMS = 1 << 20
_CHUNK = 1 << 24
_MAX_KEPT_SHARE = 1e-3
_SCALE_ATTR = "_unsloth_short_sums_scale"
_FLAG_ATTR = "_unsloth_short_sums_flag"
_GROUP_ATTR = "_unsloth_short_sums_group"
_OP_NAME = "unsloth_studio::bf16_short_sums_rt"

_ERROR_RANDOM = 1.15
_ERROR_OUTLIERS = 1.5
_MIN_GAIN = 1.05
_CHECK_FREE_BYTES = 512 << 20
_AWAKE_S = 0.4
_ROUNDS = 4
_ROUND_S = 0.02
IDLE_S = 1.0
_POLL_S = 0.25

_LOCK = threading.RLock()
_CLASS: list = []
_KERNELS: dict = {}
_STORE: list = []
_STATE: dict = {
    "verdict": {},
    "failed": {},
    "calls": 0,
    "op": None,
}


def enabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() not in _OFF_WORDS


def card_index(target: Any) -> Optional[int]:
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch

        if (
            not enabled()
            or getattr(target, "device", None) != "cuda"
            or getattr(target, "dtype", None) is not torch.bfloat16
            or not torch.version.cuda
            or is_rocm_torch(torch)
            # a second card may hold a replica or half of the blocks: not covered yet
            or torch.cuda.device_count() != 1
            or tuple(torch.cuda.get_device_capability(0)) not in _CAPS
        ):
            return None
        from .diffusion_int8_attention_cuda import nvrtc_arch_supported

        return 0 if nvrtc_arch_supported(torch.cuda.get_device_capability(0)) else None
    except Exception:  # noqa: BLE001
        return None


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


def _run(x: Any, w: Any, bias: Optional[Any], scale: Any, flag: Any) -> Any:
    import torch.nn.functional as F

    if int(flag) == 0 or int(flag) != w.data_ptr():
        return F.linear(x, w, bias)
    flat = x.reshape(-1, x.shape[-1])
    if x.is_cuda and flat.shape[0] and not _STATE["failed"].get(x.device.index):
        try:
            out = _launch(flat, w, scale, bias)
            _STATE["calls"] += 1
            return out.view(*x.shape[:-1], w.shape[0])
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                raise
            _STATE["failed"][x.device.index] = f"{type(exc).__name__}: {exc}"[:500]
    return F.linear(x, unpacked(_as_fp16(w), scale), bias)


def _op() -> Any:
    """``_run`` as one opaque op, as the fp8 product: Inductor neither splits nor inlines it."""
    if _STATE["op"] is None:
        import torch
        with _LOCK:
            if _STATE["op"] is None:

                @torch.library.custom_op(
                    _OP_NAME,
                    mutates_args = (),
                    schema = "(Tensor x, Tensor w, Tensor? bias, Tensor scale, Tensor flag) -> Tensor",
                )
                def _bf16_short_sums_rt(x, w, bias, scale, flag):
                    return _run(x, w, bias, scale, flag)

                @_bf16_short_sums_rt.register_fake
                def _(x, w, bias, scale, flag):
                    return x.new_empty((*x.shape[:-1], w.shape[0]), dtype = torch.bfloat16)

                _STATE["op"] = torch.ops.unsloth_studio.bf16_short_sums_rt.default
    return _STATE["op"]


# ------------------------------------------------------------------------------------------------- the layers


def linear_class() -> Any:
    if not _CLASS:
        import torch

        op = _op()

        class ShortSumLinear(torch.nn.Linear):
            """A bf16 Linear behind the op; its weight keeps dtype and address, so compiled code stays valid."""

            def forward(self, x):
                if self.weight.dtype is not torch.bfloat16:
                    return super().forward(x)
                return op(
                    x if x.dtype is torch.bfloat16 else x.to(torch.bfloat16),
                    self.weight,
                    self.bias,
                    self._unsloth_short_sums_scale,
                    self._unsloth_short_sums_flag,
                )

            def _apply(
                self,
                fn,
                recurse = True,
            ):
                # moves and casts see the real weight; the scales follow, the flag stays on the host
                getattr(self, _GROUP_ATTR).give_back()
                super()._apply(fn, recurse)
                scale = getattr(self, _SCALE_ATTR)
                setattr(self, _SCALE_ATTR, scale.to(self.weight.device))
                return self

            def _save_to_state_dict(self, destination, prefix, keep_vars):
                super()._save_to_state_dict(destination, prefix, keep_vars)
                if _flipped(self):
                    destination[prefix + "weight"] = getattr(self, _GROUP_ATTR).exact(self)

            def __deepcopy__(self, memo):
                group = getattr(self, _GROUP_ATTR)
                plain = torch.nn.Linear.__new__(torch.nn.Linear)
                state = {
                    k: v
                    for k, v in self.__dict__.items()
                    if k not in (_SCALE_ATTR, _FLAG_ATTR, _GROUP_ATTR)
                }
                if _flipped(self):
                    weight = torch.nn.Parameter(
                        group.exact(self), requires_grad = self.weight.requires_grad
                    )
                    state["_parameters"] = {**state["_parameters"], "weight": weight}
                memo[id(self)] = plain
                plain.__dict__.update(copy.deepcopy(state, memo))
                return plain

        _CLASS.append(ShortSumLinear)
    return _CLASS[0]


def is_short_sum_linear(module: Any) -> bool:
    return bool(_CLASS) and type(module) is _CLASS[0]


def _flipped(linear: Any) -> bool:
    """Whether the weight holds scaled fp16; at another address it was replaced by a plain bf16 one."""
    flag = int(getattr(linear, _FLAG_ATTR))
    return flag != 0 and flag == linear.weight.data_ptr()


def _as_fp16(w: Any) -> Any:
    import torch
    return w if w.dtype is torch.float16 else w.view(torch.float16)


def _retry_smaller(rows: int, step: Callable[[int], Any]) -> Any:
    """``step(rows)`` with fewer rows at a time while the card has no room: weights must come back even then."""
    while True:
        try:
            return step(rows)
        except Exception as exc:  # noqa: BLE001 - only out of memory is tried again
            if rows <= 1 or not _is_oom(exc):
                raise
        rows = max(1, rows // 8)


class _Group:
    def __init__(self, whole: Any, parts: list) -> None:
        import torch

        weight = whole.weight.data
        self.members = [(weakref.ref(whole), 0)] + [(weakref.ref(m), row) for m, row in parts]
        self.kept: Optional[tuple] = None
        scale = torch.zeros(weight.shape[0], dtype = torch.float32, device = weight.device)
        cls = linear_class()
        for linear, first in ((whole, 0), *parts):
            setattr(linear, _SCALE_ATTR, scale[first : first + linear.weight.shape[0]])
            setattr(linear, _FLAG_ATTR, torch.zeros((), dtype = torch.int64, device = "cpu"))
            setattr(linear, _GROUP_ATTR, self)
            linear.__class__ = cls

    def linears(self) -> list:
        return [(ref(), first) for ref, first in self.members if ref() is not None]

    def ready(self) -> bool:
        """Whether ``flip`` may write. A move since ``arm`` may have given the parts storage of their own."""
        import torch

        whole = self.members[0][0]()
        if self.kept is not None or whole is None:
            return False
        w = whole.weight.data
        row = w.shape[1] * 2
        return (
            w.dtype is torch.bfloat16
            and w.device.type == _DEVICE
            and all(
                m.weight.data_ptr() == w.data_ptr() + first * row for m, first in self.linears()
            )
        )

    def flip(self, exponents: Any) -> bool:
        w = self.members[0][0]().weight.data
        kept = _lossy_entries(w, exponents)
        if kept[0].numel() > _MAX_KEPT_SHARE * w.numel():
            return False
        _w16, scale = _scale_in_place(w, exponents)
        self.kept = kept
        for linear, first in self.linears():
            getattr(linear, _SCALE_ATTR).copy_(scale[first : first + linear.weight.shape[0]])
            getattr(linear, _FLAG_ATTR).fill_(linear.weight.data_ptr())
        return True

    def give_back(self) -> bool:
        import torch
        with _LOCK:
            whole = self.members[0][0]()
            if self.kept is None:
                return False
            if whole is None or not _flipped(whole):
                with torch.inference_mode():
                    for linear, _first in self.linears():
                        if _flipped(linear):
                            linear.weight.data.copy_(self.exact(linear))
                        getattr(linear, _FLAG_ATTR).zero_()
                self.kept = None
                return True
            with torch.inference_mode():
                w = whole.weight.data
                scale = getattr(whole, _SCALE_ATTR)
                w16 = _as_fp16(w)

                def buffer(rows: int) -> Any:
                    return torch.empty(
                        (min(rows, w.shape[0]), w.shape[1]), dtype = torch.float32, device = w.device
                    )

                wide = _retry_smaller(max(1, _CHUNK // w.shape[1]), buffer)
                rows = wide.shape[0]
                for part, part16, up in zip(w.split(rows), w16.split(rows), scale.split(rows)):
                    part.copy_(
                        torch.mul(
                            wide[: part.shape[0]].copy_(part16),
                            up[:, None],
                            out = wide[: part.shape[0]],
                        )
                    )
                places, values = self.kept
                w.view(-1).index_copy_(0, places, values)
                for linear, _first in self.linears():
                    getattr(linear, _FLAG_ATTR).zero_()
            self.kept = None
            return True

    def exact(self, linear: Any) -> Any:
        first = next(row for m, row in self.linears() if m is linear)
        out = unpacked(_as_fp16(linear.weight.detach()), getattr(linear, _SCALE_ATTR))
        places, values = self.kept
        begin = first * out.shape[1]
        mine = (places >= begin) & (places < begin + out.numel())
        out.view(-1)[places[mine] - begin] = values[mine]
        return out


def _lossy_entries(w: Any, exponents: Any) -> tuple:
    import torch

    one = torch.ones(exponents.shape, dtype = torch.float32, device = w.device)
    up, down = torch.ldexp(one, exponents), torch.ldexp(one, -exponents)
    rows = max(1, _CHUNK // w.shape[1])
    places = []
    for i, (part, a, b) in enumerate(zip(w.split(rows), down.split(rows), up.split(rows))):
        wide = part.to(torch.float32).mul_(a[:, None])
        back = wide.copy_(wide.to(torch.float16)).mul_(b[:, None]).to(torch.bfloat16)
        lost = (back.view(torch.int16) != part.view(torch.int16)).view(-1).nonzero().view(-1)
        places.append(lost + i * rows * w.shape[1])
    where = torch.cat(places)
    return where, w.view(-1)[where].clone()


def _row_exponents(w: Any) -> Any:
    import torch

    top = torch.cat([part.abs().amax(1) for part in w.split(max(1, _CHUNK // w.shape[1]))])
    top = top.to(torch.float32)
    exponents = torch.frexp(top).exponent - 4
    # inf / NaN marks the layer as one to leave alone
    return torch.where(torch.isfinite(top), exponents, torch.full_like(exponents, 1 << 20))


def _scale_in_place(w: Any, exponents: Any) -> tuple:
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
    except Exception:  # noqa: BLE001
        return None


def _held(value: Any) -> Iterable[Any]:
    yield value
    if isinstance(value, dict):
        yield from value.values()
    elif isinstance(value, (tuple, list)):
        yield from value


def _groups(root: Any, index: int) -> list:
    import torch

    from .diffusion_manual_cast import _first_float_owner

    first = _first_float_owner(root, ())
    inside: dict = {}
    uses: dict = {}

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
    from .diffusion_memory import _offload_groups

    if any(getattr(sub, "_hf_hook", None) is not None for sub in module.modules()):
        return False
    registry = getattr(module, "_diffusers_hook", None)
    return not _offload_groups(module) and not any(
        "offload" in str(key) for key in (getattr(registry, "hooks", None) or {})
    )


def _has_adapters(pipe: Any, module: Any) -> bool:
    return bool(getattr(pipe, "_unsloth_loras", ())) or any(
        "lora_" in name for name, _child in module.named_modules()
    )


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
    writes = getattr(pipe, WRITES_ATTR, None)
    return (
        writes is not None
        and not writes._finished.is_set()
        and any(c.component in _NAMES for c in writes._cands)
    )


def arm(
    pipe: Any,
    target: Any,
    logger: Any = None,
) -> int:
    """Puts the op into the denoiser's large bf16 layers, weights untouched; returns how many. Never raises."""
    index = card_index(target)
    if index is None or verdict(index) is False:
        return 0
    n = 0
    try:
        from .diffusion_transformer_quant import transformer_is_quantised
        for module in denoisers(pipe):
            # quantised ones have kernels of their own; adapters fold into the weights
            if (
                transformer_is_quantised(module)
                or not _resident(module)
                or _has_adapters(pipe, module)
            ):
                continue
            for whole, parts in _groups(module, index):
                _Group(whole, parts)
                n += 1
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning("diffusion.dense_short_sums: stopped after %d layer(s): %s", n, exc)
    return n


def armed(pipe: Any) -> list:
    if not _CLASS:
        return []
    found = {}
    for module in denoisers(pipe):
        for sub in module.modules():
            for item in (sub, *(v for k, v in sub.__dict__.items() if k != "_modules")):
                for linear in _held(item):
                    if is_short_sum_linear(linear):
                        group = getattr(linear, _GROUP_ATTR)
                        found[id(group)] = group
    return list(found.values())


def flip(pipe: Any) -> int:
    """Rewrites the armed weights; returns how many layers. The caller holds the render lock and has dropped recorded CUDA graphs."""
    import torch

    n = 0
    with torch.inference_mode():
        groups = [g for g in armed(pipe) if g.ready()]
        if not groups:
            return 0
        exponents = [_row_exponents(g.members[0][0]().weight.data) for g in groups]
        usable = torch.stack([(e.abs() < 100).all() for e in exponents]).tolist()
        for group, exponent, ok in zip(groups, exponents, usable):
            n += bool(ok and group.flip(exponent))
    return n


def give_back(pipe: Any, disarm: bool = True) -> int:
    import torch

    groups = armed(pipe)
    n = sum(group.give_back() for group in groups)
    if disarm:
        for group in groups:
            for linear, _first in group.linears():
                for attr in (_SCALE_ATTR, _FLAG_ATTR, _GROUP_ATTR):
                    linear.__dict__.pop(attr, None)
                linear.__class__ = torch.nn.Linear
    return n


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


def verdict(index: int) -> Optional[bool]:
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
    return None if known is None else bool(known["ok"])


def cache_fields(target: Any, *, dense: bool) -> dict:
    """Extra key fields for a dense load with the op, so a bundle saved without its graphs is not reused. Empty otherwise."""
    index = card_index(target) if dense else None
    if index is None or verdict(index) is False:
        return {}
    return {SPEED_OPTIM: True}


def _error(out: Any, exact: Any) -> float:
    return float((out.double() - exact).square().sum().sqrt() / exact.square().sum().sqrt())


def _operands(kind: str, device: str, m: int, k: int, n: int) -> tuple:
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
    """Integer operands: every fp16 sum of 64 and the total are exact, so the kernel must match bit for bit."""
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
    """Checks and times the kernel on the card; keeps the verdict. None: no verdict (no memory now)."""
    import torch
    import torch.nn.functional as F

    with _LOCK:
        known = _STATE["verdict"].get(index)
        if known is not None:
            return known
        info: dict = {"ok": False}
        device = f"cuda:{index}"
        try:
            from .diffusion_memory import cuda_mem_get_info

            free = cuda_mem_get_info(index)[0]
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
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                return None
            info["ok"], info["why"] = False, f"{type(exc).__name__}: {exc}"[:500]
        _STATE["verdict"][index] = info
        if "why" not in info:
            try:
                _store().put(f"cuda:{index}", "verdict", info)
            except Exception:  # noqa: BLE001
                pass
        return info


def serve_when_idle(
    pipe: Any,
    target: Any,
    lock: Any,
    *,
    renders: Callable[[], Optional[int]],
    compiled: Callable[[], bool],
    before: Callable[[], None],
    engaged: Callable[[], None],
    logger: Any = None,
) -> Optional[threading.Thread]:
    """Thread that rewrites the weights only while nobody renders; ``renders`` gives None once the load is gone."""
    index = card_index(target)
    # SDXL's UNet has no layer for this, and the card check would hold up its next picture.
    if index is None or verdict(index) is False or not denoisers(pipe):
        return None
    held = weakref.ref(pipe)
    del pipe

    def step() -> bool:
        from .diffusion_cuda_graph import hold_device_off_capture
        with hold_device_off_capture(index) as safe:
            if not safe:
                return False
            if verdict(index) is None:
                info = verify(index)
                if info is not None:
                    import torch
                    torch.cuda.empty_cache()
                    if logger is not None:
                        logger.info("diffusion.dense_short_sums: card check %s", info)
                return verdict(index) is False
            pipe = held()
            if pipe is None or not armed(pipe):
                return True
            if _writer_busy(pipe):
                return False
            _kernels(index)
            before()
            n = flip(pipe)
            if n:
                engaged()
                if logger is not None:
                    logger.info(
                        "diffusion.dense_short_sums: %d 16-bit layer(s) multiply with short fp16 sums",
                        n,
                    )
            return True

    def body() -> None:
        from core.rag.conversation_archive import inference_holders

        from .diffusion_gguf_int8 import _training
        from .diffusion_vae_fold_race import _last_request, _lower_thread_priority, studio_busy

        _lower_thread_priority()
        quiet = time.monotonic()
        while held() is not None:
            time.sleep(_POLL_S)
            made = renders()
            if made is None:
                return
            if made < 1 or inference_holders() > 0 or studio_busy() or _training():
                quiet = time.monotonic()
                continue
            if time.monotonic() - max(quiet, _last_request()) < IDLE_S:
                continue
            if verdict(index) is not None and not compiled():
                continue
            if not lock.acquire(blocking = False):
                continue
            try:
                if (verdict(index) is None or compiled()) and step():
                    return
            except Exception as exc:  # noqa: BLE001
                if logger is not None:
                    logger.warning("diffusion.dense_short_sums: stopped: %s", exc)
                return
            finally:
                lock.release()
            quiet = time.monotonic()

    thread = threading.Thread(target = body, name = "dense-short-sums", daemon = True)
    thread.start()
    return thread


def describe() -> dict:
    return {
        "enabled": enabled(),
        "verdict": {i: dict(v) for i, v in _STATE["verdict"].items()},
        "failed": dict(_STATE["failed"]),
        "calls": _STATE["calls"],
    }
