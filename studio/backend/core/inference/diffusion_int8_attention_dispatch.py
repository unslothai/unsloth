# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""INT8 attention (``unsloth_int8``) for DiTs whose processors call diffusers' ``dispatch_attention_fn``.

The strided processors (FLUX.3, MiniMax-H3, MiniMax-H3-Image) call the kernel themselves. The rest pass ``[B, S, H, D]`` views to the
dispatch, the kernel's own layout, so ``install`` gives each such processor an ``Int8Route`` backend and the wrapped
dispatch sends the calls it can take to ``torch.ops.unsloth_studio.int8_attention_nhd`` (in eager, its body directly). These stay on the
incumbent backend:

* masked or causal calls, dropout, a non-default scale, GQA, LSE requests, extra kwargs, context parallel;
* gradient calls, a dtype / head dim the card check did not pass, another device;
* calls below the token floor the race found.

``Int8Route`` is a ``str`` equal to the incumbent's name, so code reading ``_attention_backend`` sees the incumbent.
The wrapper is plain Python and the kernel an opaque custom op, so compiled blocks trace with no graph break.

Switch (``UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL``, read by ``diffusion_int8_attention.mode``):

* ``0``: never; ``UNSLOTH_DIFFUSION_INT8_ATTENTION_DISPATCH=0`` turns off only this route.
* ``1`` or ``unsloth_int8`` by name: every dispatch DiT where the kernel passes its accuracy check (no race, except
  the Triton stand-in), from ``MIN_TOKENS``.
* unset: ``AUTO_DITS`` on NVIDIA (on ROCm the ``ROCM_AUTO_DITS`` of the card's gfx arch and the OS) where the kernel
  passes the check and beats the incumbent by ``RACE_MARGIN``. Won at
  both race sizes: floor ``MIN_TOKENS``; at 4096 only: a ``MID_RACE_TOKENS`` race sets it. Lost at both: a second race
  at ``LONG_RACE_TOKENS`` can still route video lengths, since int8 gains grow with length (A100: 0.96x at 4096
  tokens, 1.37x at 27k).
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Any, Optional

from . import diffusion_int8_attention as _I8
from . import diffusion_qwenimage21_attn as _Q21
from .diffusion_compiling import is_compiling as _thread_compiling

DISPATCH_ENV = "UNSLOTH_DIFFUSION_INT8_ATTENTION_DISPATCH"
_DIFFUSERS_DISPATCH = "diffusers.models.attention_dispatch"
_ROUTED_ATTR = "_unsloth_int8_dispatch"
# DiTs the unset switch races: kernel per-step error within their shipped INT8 weights' (rel L2 vs bf16; Z-Image-Turbo
# 0.022/0.048 vs 0.024/0.073). LTX-2 left out: audio stream 0.010 vs 0.008, no sink to fix. Qwen-Image left out: max
# 0.031 vs 0.013, 50-step images LPIPS 0.14 from native. HunyuanImage-2.1 masks every call (nothing to route). Krea-2
# block calls run mask-free over the valid key prefix (diffusion_krea2_prefix_kv); a masked call keeps the incumbent.
# FLUX.1 and FLUX.2 left out (route on request): 30 prompts vs fp32 attention, INT8 minus bf16 LPIPS CI above the
# bf16 kernel-swap floor on L4 and A100-40 (schnell +0.018 [0.010, 0.027] vs 0.006, klein 4B +0.012 vs 0.001).
AUTO_DITS = frozenset(
    {
        "Flux3Transformer2DModel",
        "Krea2Transformer2DModel",
        "MOSSImageTransformer",
        "HunyuanVideo15Transformer3DModel",
        "QwenImage21Transformer2DModel",
        "WanTransformer3DModel",
        "ZImageTransformer2DModel",
    }
)
# Quantized-only under Auto; measured vs INT8-ConvRot, so a bf16 load keeps its attention.
AUTO_QUANTIZED_ONLY = frozenset({"MOSSImageTransformer"})
# Float32 on an fp16-only card: Auto stays with float16 attention. T4, two cards, 24 prompts, LPIPS to float32: float16
# 0.101, INT8 0.116, and INT8 saves only 3 of 43 s.
FP16_CARD_NATIVE_DITS = frozenset({"Krea2Transformer2DModel"})
# Auto skips two-expert pipelines: Wan 2.2 A14B drifts to another clip; 5B keeps its race.
AUTO_SINGLE_EXPERT_ONLY = frozenset({"WanTransformer3DModel"})


def two_expert_pipeline(pipe: Any) -> bool:
    """Whether ``pipe`` denoises with a second expert (Wan 2.2 A14B's ``transformer_2``)."""
    return getattr(pipe, "transformer_2", None) is not None


# Also race with speed unset and no profile (e.g. offloaded INT8 DiT on T4): only the families measured that way.
SPEED_UNSET_DITS = frozenset(
    {
        "Flux3Transformer2DModel",
        "QwenImage21Transformer2DModel",
        "ZImageTransformer2DModel",
    }
)
# Accuracy measured on the CUDA kernel only: with the switch unset a Triton stand-in keeps the incumbent.
AUTO_CUDA_ONLY = frozenset(
    {
        "Flux3Transformer2DModel",
        "Krea2Transformer2DModel",
        "HunyuanVideo15Transformer3DModel",
        "ZImageTransformer2DModel",
    }
)
# ROCm runs the Triton kernel (16-bit P.V, so no attention-sink path is needed). With the switch unset it races only the
# DiTs of (gfx arch, sys.platform) measured there to be accurate (per-step error within the shipped INT8 weights') and
# more than 2% faster end to end. gfx1151 Linux, against flash attention: Qwen-Image-2.1-Turbo 10.5% and Wan2.2-TI2V-5B
# 6.7% faster; FLUX.3 Klein 2.3% slower and Z-Image-Turbo 1.8% faster stay off. gfx1151 Windows, against torch SDPA:
# Qwen-Image-2.1-Turbo 3.8 to 4.9% faster; FLUX.3 Klein 1.8 to 3.1% (raced 1.9%), Z-Image-Turbo 1.6% (raced) and
# Wan2.2-TI2V-5B 1.5% stay off. gfx1201 Linux (R9700), against AOTriton flash: Qwen-Image-2.1-Turbo 1024^2 attention
# 2.77 vs 5.81 ms per call; Wan2.2-TI2V-5B's 6.9% gain is inside its 9.6% A/A noise, so it stays off. gfx1200 /
# gfx1100 Linux: Qwen-Image-2.1 about 3x faster than AOTriton flash per call; FLUX.3 Klein on the RX 9060 XT (gfx1200)
# 15% faster per warm image (15.6 -> 13.2 s, LPIPS 0.002 against flash), first image no slower. Z-Image-Turbo stays off
# there (11% faster but LPIPS 0.025 mean, 0.057 max). UNSLOTH_DIFFUSION_INT8_ATTENTION_ROCM_CONSUMER_KLEIN=0 keeps Klein
# on flash on these two cards.
# gfx1151, MOSS-Image on its hosted int8 file, against torch SDPA: 15 to 18% faster on Linux, 2.7% on Windows.
# gfx1151 Linux, Krea-2-Turbo, against torch SDPA: 10% faster.
# LTX-2.5 has its own rule, ``LTX2_ROCM_CARDS``.
_ROCM_CONSUMER_ARCHS = frozenset({"gfx1100", "gfx1200"})
_ROCM_CONSUMER_KLEIN = "Flux3Transformer2DModel"
ROCM_CONSUMER_KLEIN_ENV = "UNSLOTH_DIFFUSION_INT8_ATTENTION_ROCM_CONSUMER_KLEIN"
ROCM_AUTO_DITS: dict = {
    ("gfx1100", "linux"): frozenset({"Flux3Transformer2DModel", "QwenImage21Transformer2DModel"}),
    ("gfx1200", "linux"): frozenset({"Flux3Transformer2DModel", "QwenImage21Transformer2DModel"}),
    ("gfx1151", "linux"): frozenset(
        {
            "Krea2Transformer2DModel",
            "MOSSImageTransformer",
            "QwenImage21Transformer2DModel",
            "WanTransformer3DModel",
        }
    ),
    ("gfx1151", "win32"): frozenset({"MOSSImageTransformer", "QwenImage21Transformer2DModel"}),
    ("gfx1201", "linux"): frozenset(
        {
            "Flux3Transformer2DModel",
            "Krea2Transformer2DModel",
            "QwenImage21Transformer2DModel",
            "ZImageTransformer2DModel",
        }
    ),
}
# LTX-2.5's three full-size steps take half to 60% of a clip. Its sound kept it out of ``AUTO_DITS``: the CUDA
# kernel rounds P and V to 8 bits, the ROCm kernel multiplies them in 16. Auto routes the video self-attention of an INT8
# denoiser from ``LTX2_MIN_TOKENS`` on: audio, text, one-stage loads and (up to 1920x1088, 121 frames) the half-size
# steps keep the incumbent.
LTX2_DIT = "LTX2VideoTransformer3DModel"
LTX2_ROCM_CARDS = frozenset({("gfx1151", "linux"), ("gfx1201", "linux")})
# Its GGUF, once every layer of the INT8 build multiplies in INT8 (``diffusion_gguf_w8a8``): the cards measured with it.
LTX2_GGUF_ROCM_CARDS = frozenset({("gfx1151", "linux"), ("gfx1200", "linux"), ("gfx1201", "linux")})
LTX2_ROCM_ENV = "UNSLOTH_LTX25_INT8_ATTENTION_ROCM"
LTX2_MIN_TOKENS = 8192
# (heads, head dim) of the DiTs whose first start builds the check's kernels while the weights are read
FIRST_START_ATTENTION: dict = {
    "Flux3Transformer2DModel": (24, 128),
    "Krea2Transformer2DModel": (48, 128),
    "MOSSImageTransformer": (24, 128),
    "QwenImage21Transformer2DModel": (32, 128),
}
# Cards where flash attention was timed next to native and never came near this share of native's time
FLASH_SETTLED_ARCHS = frozenset({"gfx1151"})
FLASH_SETTLED_RATIO = 0.6
# processors that already run the kernel themselves
_STRIDED_FLAG = "_unsloth_int8"
# Blocks kept native under Auto (forced or NATIVE_BLOCKS_ENV=0 routes them): Qwen-Image-2.1 block 0 INT8 rel L2 error
# is 0.06-0.14 vs <=0.0175 for blocks 1-31 (A100, L4) and drove most of the image drift.
NATIVE_BLOCKS: dict = {"QwenImage21Transformer2DModel": frozenset({0})}
NATIVE_BLOCKS_ENV = "UNSLOTH_DIFFUSION_INT8_ATTENTION_NATIVE_BLOCKS"
_BLOCK_LISTS = ("transformer_blocks",)


def native_blocks_enabled() -> bool:
    raw = (os.environ.get(NATIVE_BLOCKS_ENV) or "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def ltx2_rocm_enabled() -> bool:
    raw = (os.environ.get(LTX2_ROCM_ENV) or "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def block_index(name: str) -> Optional[int]:
    parts = str(name).split(".")
    for i, part in enumerate(parts[:-1]):
        if part in _BLOCK_LISTS and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def native_block_modules(dit: Any) -> set:
    blocks = NATIVE_BLOCKS.get(type(dit).__name__)
    named = getattr(dit, "named_modules", None)
    if not blocks or not native_blocks_enabled() or not callable(named):
        return set()
    from .diffusion_tp2 import shard_named_modules

    # a tensor-parallel denoiser's blocks live in its per-card shards, named as in the unsplit tree
    return {
        id(m) for name, m in (*named(), *shard_named_modules(dit)) if block_index(name) in blocks
    }


def video_self_attention_modules(dit: Any) -> set:
    """ids of LTX-2.5's video self-attentions (``attn1`` of each block)."""
    named = getattr(dit, "named_modules", None)
    if not callable(named):
        return set()
    from .diffusion_tp2 import shard_named_modules

    return {
        id(m)
        for name, m in (*named(), *shard_named_modules(dit))
        if name.rsplit(".", 1)[-1] == "attn1"
    }


# (large, small) token counts of the second race, for a card where the kernel loses at RACE_TOKENS
LONG_RACE_TOKENS = (16384, 8192)
# the card race wins at 4096 tokens but not 1024: one more point decides the floor between them
MID_RACE_TOKENS = 2048
# No route below this many query or key tokens, forced or not: short calls are quantiser-bound.
MIN_TOKENS = 1024
# eager decisions cached per (route, call signature)
_DECISION_CACHE_MAX = 512

_LOCK = threading.Lock()
_LONG_VERDICTS: dict = {}
_DECISIONS: dict = {}
_STATE: dict = {"original": None}
# eager calls by outcome ("int8" or why the incumbent ran); compiled calls are counted when they are traced
ROUTE_STATS: dict = {}


def enabled() -> bool:
    raw = (os.environ.get(DISPATCH_ENV) or "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _backend_name(backend: Any) -> str:
    if backend is None:
        return "native"
    return str(getattr(backend, "value", backend))


def _race_name(
    incumbent: Any,
    card: Optional[int] = None,
    dtype: Any = None,
) -> str:
    """Verdict-cache name; a strided cuDNN pin is cached apart, but only on a probed card and dtype
    where it takes the strided call; elsewhere it shares diffusers' verdict."""
    name = f"dispatch:{_backend_name(incumbent)}"
    if not isinstance(incumbent, _Q21.StridedCudnn):
        return name
    if card is not None and int(card) not in incumbent.cards:
        return name
    if dtype is not None and incumbent.dtype is not None and dtype != incumbent.dtype:
        return name
    return name + ":strided"


class Int8Route(str):
    """Routing backend equal to the incumbent's name. ``cards`` maps each passing CUDA index to its token floor (a
    layer split or CFG replica runs the processor on a second card); ``min_tokens`` is the lowest, ``index`` the
    load's card."""

    def __new__(
        cls,
        incumbent: Any,
        min_tokens: int,
        dtype: Any,
        index: int,
        head_dim: int,
        impl: Optional[str] = None,
        cards: Optional[dict] = None,
    ) -> "Int8Route":
        if isinstance(incumbent, Int8Route):
            incumbent = incumbent.incumbent
        route = str.__new__(cls, _backend_name(incumbent))
        route.incumbent = incumbent
        route.cards = (
            {int(k): int(v) for k, v in cards.items()} if cards else {int(index): int(min_tokens)}
        )
        route.min_tokens = min(route.cards.values())
        route.dtype = dtype
        route.index = int(index)
        route.head_dim = int(head_dim)
        route.impl = impl
        route.sinks = 0  # the kernel's mode (diffusion_int8_attention.sink_mode), set by _install
        return route

    @property
    def value(self) -> str:
        return str.__str__(self)

    @property
    def name(self) -> str:
        return str(getattr(self.incumbent, "name", None) or self.value).upper()

    def __reduce__(self) -> tuple:
        # the state dict carries what the constructor does not take: a CFG replica (deepcopy) keeps the sink mode
        return (
            Int8Route,
            (
                self.incumbent,
                self.min_tokens,
                self.dtype,
                self.index,
                self.head_dim,
                self.impl,
                self.cards,
            ),
            {"sinks": self.sinks},
        )

    def __repr__(self) -> str:
        return f"Int8Route({self.value!r}, cards={self.cards})"


def _arg(
    args: tuple,
    kwargs: dict,
    index: int,
    name: str,
    default: Any = None,
) -> Any:
    return args[index] if len(args) > index else kwargs.get(name, default)


def _reason(route: Int8Route, args: tuple, kwargs: dict) -> Optional[str]:
    """Why this dispatch call keeps the incumbent, or None when the kernel takes it."""
    import torch

    query = _arg(args, kwargs, 0, "query")
    key = _arg(args, kwargs, 1, "key")
    value = _arg(args, kwargs, 2, "value")
    if not (torch.is_tensor(query) and torch.is_tensor(key) and torch.is_tensor(value)):
        return "not tensors"
    if _arg(args, kwargs, 3, "attn_mask") is not None:
        return "mask"
    # cheapest decisive check next: an eager family below the token floor pays only these few lines per call
    if (
        query.dim() == 4
        and key.dim() == 4
        and (query.shape[1] < route.min_tokens or key.shape[1] < route.min_tokens)
    ):
        return "short"
    if _arg(args, kwargs, 5, "is_causal", False):
        return "causal"
    if _arg(args, kwargs, 4, "dropout_p", 0.0):
        return "dropout"
    if _arg(args, kwargs, 7, "enable_gqa", False):
        return "gqa"
    if _arg(args, kwargs, 8, "attention_kwargs"):
        return "attention kwargs"
    if kwargs.get("parallel_config") is not None:
        return "context parallel"
    if len(args) > 9 or any(name not in _KNOWN for name in kwargs):
        return "unknown arguments"
    if query.dim() != 4 or key.dim() != 4 or tuple(key.shape) != tuple(value.shape):
        return "not [B, S, H, D]"
    if (
        query.shape[0] != key.shape[0]
        or query.shape[2] != key.shape[2]
        or query.shape[3] != route.head_dim
        or key.shape[3] != route.head_dim
    ):
        return "shapes"
    scale = _arg(args, kwargs, 6, "scale")
    if scale is not None and abs(float(scale) * route.head_dim**0.5 - 1.0) > 1e-6:
        return "scale"
    if not (query.dtype == key.dtype == value.dtype == route.dtype):
        return "dtype"
    if not (_on_card(query, route) and _on_card(key, route) and _on_card(value, route)):
        return "device"
    if query.device != key.device or query.device != value.device:
        return "device"
    floor = route.cards.get(query.device.index, route.min_tokens)
    if query.shape[1] < floor or key.shape[1] < floor:
        return "short"
    if torch.is_grad_enabled() and (
        query.requires_grad or key.requires_grad or value.requires_grad
    ):
        # no backward in the kernel; autograd cannot see into the op
        return "needs gradients"
    return None


def _on_card(x: Any, route: Int8Route) -> bool:
    return bool(x.is_cuda) and x.device.index in route.cards


_KNOWN = frozenset(
    {
        "query",
        "key",
        "value",
        "attn_mask",
        "dropout_p",
        "is_causal",
        "scale",
        "enable_gqa",
        "attention_kwargs",
        "backend",
        "parallel_config",
    }
)


def _signature(route: Int8Route, args: tuple, kwargs: dict) -> Optional[tuple]:
    """What ``_reason`` reads from an eager call, or None for a call that is not plain tensors."""
    import torch

    tensors = [_arg(args, kwargs, i, n) for i, n in enumerate(("query", "key", "value"))]
    if not all(torch.is_tensor(t) for t in tensors):
        return None
    mask = _arg(args, kwargs, 3, "attn_mask")
    scale = _arg(args, kwargs, 6, "scale")
    return (
        id(route),
        tuple((tuple(t.shape), t.dtype, t.device, t.requires_grad) for t in tensors),
        mask is None,
        bool(_arg(args, kwargs, 5, "is_causal", False)),
        _arg(args, kwargs, 4, "dropout_p", 0.0),
        None if scale is None else float(scale),
        bool(_arg(args, kwargs, 7, "enable_gqa", False)),
        bool(_arg(args, kwargs, 8, "attention_kwargs")),
        kwargs.get("parallel_config") is None,
        len(args),
        tuple(sorted(kwargs)),
        torch.is_grad_enabled(),
    )


def _cached_reason(route: Int8Route, args: tuple, kwargs: dict) -> Optional[str]:
    """_reason memoised per route and signature (eager only); a rebuilt route starts over."""
    key = _signature(route, args, kwargs)
    if key is None:
        return _reason(route, args, kwargs)
    found = _DECISIONS.get(key, _MISSING)
    if found is _MISSING:
        if len(_DECISIONS) >= _DECISION_CACHE_MAX:
            _DECISIONS.clear()
        found = _DECISIONS[key] = (route, _reason(route, args, kwargs))
    return found[1]


_MISSING = object()


def _raise_route_floor(route: Int8Route, card: int):
    """For ``register_route``: a plan on ``card`` that decided torch's attention raises the route's floor there."""

    def raise_floor(tokens: int) -> None:
        route.cards[card] = max(route.cards.get(card, route.min_tokens), int(tokens))
        route.min_tokens = min(route.cards.values())
        _DECISIONS.clear()

    return raise_floor


def _note(outcome: str) -> None:
    ROUTE_STATS[outcome] = ROUTE_STATS.get(outcome, 0) + 1


def routed_dispatch_attention_fn(*args: Any, **kwargs: Any) -> Any:
    """diffusers' ``dispatch_attention_fn`` with the INT8 kernel for the calls of routed processors it can take."""

    backend = kwargs.get("backend")
    if isinstance(backend, Int8Route):
        kwargs["backend"] = backend.incumbent
        if _thread_compiling():
            # traced once per graph: the checks become guards
            reason = _reason(backend, args, kwargs)
        else:
            reason = _cached_reason(backend, args, kwargs)
            _note(reason or "int8")
        if reason is None:
            qkv = (
                _arg(args, kwargs, 0, "query"),
                _arg(args, kwargs, 1, "key"),
                _arg(args, kwargs, 2, "value"),
            )
            mode = backend.sinks
            return _I8.int8_attention_call(*qkv, mode) if mode else _I8.int8_attention_call(*qkv)
        backend = kwargs["backend"]
    if isinstance(backend, _Q21.StridedCudnn):
        out = _Q21.maybe_strided(backend, args, kwargs)
        if out is not None:
            return out
    return _STATE["original"](*args, **kwargs)


routed_dispatch_attention_fn._unsloth_int8_dispatch = True  # type: ignore[attr-defined]


def original_dispatch() -> Any:
    """diffusers' own ``dispatch_attention_fn`` (None when diffusers has none)."""
    if _STATE["original"] is not None:
        return _STATE["original"]
    try:
        from diffusers.models import attention_dispatch
    except Exception:  # noqa: BLE001
        return None
    fn = getattr(attention_dispatch, "dispatch_attention_fn", None)
    if fn is None or getattr(fn, _ROUTED_ATTR, False):
        return None
    _STATE["original"] = fn
    return fn


def install_dispatch_route() -> int:
    """Point every loaded diffusers / Studio module's ``dispatch_attention_fn`` at the routing wrapper (the processors
    read it from their module's globals at call time). Calls whose backend is not an ``Int8Route`` pass through
    unchanged. Idempotent; returns the number of modules that now hold the wrapper."""
    original = original_dispatch()
    if original is None:
        return 0
    count = 0
    with _LOCK:
        for name, module in list(sys.modules.items()):
            if module is None or not (
                name.startswith("diffusers.") or name.startswith(__package__ or "core.inference")
            ):
                continue
            try:
                current = getattr(module, "dispatch_attention_fn", None)
            except Exception:  # noqa: BLE001 - lazy modules
                continue
            if current is original:
                try:
                    setattr(module, "dispatch_attention_fn", routed_dispatch_attention_fn)
                except Exception:  # noqa: BLE001
                    continue
            if getattr(module, "dispatch_attention_fn", None) is routed_dispatch_attention_fn:
                count += 1
    return count


def _calls_dispatch(proc: Any) -> bool:
    """Whether the processor's ``__call__`` calls ``dispatch_attention_fn`` (directly, or through a module attribute
    or a function-level import of it), or its class declares that its blocks do (``_calls_dispatch_attention_fn``:
    MOSS-Image's in-tree blocks call their module's ``dispatch_attention_fn`` with the processor's backend)."""
    if getattr(type(proc), "_calls_dispatch_attention_fn", False) is True:
        return True
    call = getattr(type(proc), "__call__", None)
    code = getattr(call, "__code__", None)
    if code is None:
        return False
    names = set(code.co_names)
    for const in code.co_consts:
        inner = getattr(const, "co_names", None)
        if inner:
            names.update(inner)
    return "dispatch_attention_fn" in names


def routable_modules(dit: Any) -> list:
    """The attention modules of a DiT whose processor can take an ``Int8Route``."""
    out = []
    # a tensor-parallel denoiser's attention lives in its per-card shards (their head count is the one raced)
    for m in _dit_modules(dit, first_card_only = True):
        proc = getattr(m, "processor", None)
        if proc is None or not hasattr(m, "heads") or not hasattr(proc, "_attention_backend"):
            continue
        if hasattr(type(proc), _STRIDED_FLAG):
            continue
        if getattr(proc, "_parallel_config", None) is not None:
            continue
        if not _calls_dispatch(proc):
            continue
        out.append(m)
    return out


def quantized_weights(dit: Any) -> bool:
    """Whether a Linear of ``dit`` holds a quantized weight: a tensor subclass (torchao INT8 / FP8) or 8-bit storage."""
    import torch

    modules = getattr(dit, "modules", None)
    if not callable(modules):
        return False
    low = {
        torch.int8,
        torch.uint8,
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    }
    for m in modules():
        if not isinstance(m, torch.nn.Linear):
            continue
        w = getattr(m, "weight", None)
        if w is None:
            continue
        if type(w) not in (torch.nn.Parameter, torch.Tensor) or w.dtype in low:
            return True
    return False


def _dits(pipe: Any) -> list:
    from .diffusion_attention import _attention_dits
    try:
        return list(_attention_dits(pipe))
    except Exception:  # noqa: BLE001
        return []


def _dit_modules(dit: Any, first_card_only: bool = False) -> list:
    """``dit.modules()`` plus a tensor-parallel denoiser's per-card block shards (outside the module tree).
    ``first_card_only``: one shard per block (both cards' shards share each block's processor)."""
    modules = getattr(dit, "modules", None)
    if not callable(modules):
        return []
    from .diffusion_tp2 import shard_modules

    return [*modules(), *shard_modules(dit, first_card_only = first_card_only)]


def remove(pipe: Any) -> int:
    """Every routed processor back to its incumbent backend. Returns how many were routed."""
    count = 0
    for dit in _dits(pipe):
        for m in _dit_modules(dit):
            proc = getattr(m, "processor", None)
            backend = getattr(proc, "_attention_backend", None)
            if isinstance(backend, Int8Route):
                proc._attention_backend = backend.incumbent
                count += 1
    return count


def routed_count(pipe: Any) -> int:
    """Engagement census: attention modules whose dispatch calls may run the kernel."""
    return sum(
        1
        for dit in _dits(pipe)
        for m in _dit_modules(dit)
        if isinstance(getattr(getattr(m, "processor", None), "_attention_backend", None), Int8Route)
    )


def status(pipe: Any = None) -> dict:
    routes: dict = {}
    for dit in _dits(pipe) if pipe is not None else ():
        for m in _dit_modules(dit):
            backend = getattr(getattr(m, "processor", None), "_attention_backend", None)
            if isinstance(backend, Int8Route):
                key = f"{type(dit).__name__} heads={m.heads} head_dim={backend.head_dim} vs {backend.value} cards={backend.cards} impl={backend.impl}"
                routes[key] = routes.get(key, 0) + 1
    return {
        "enabled": enabled(),
        "modules": sum(routes.values()),
        "routes": routes,
        "calls": dict(ROUTE_STATS),
    }


def install(
    pipe: Any,
    target: Any,
    *,
    requested: Any = None,
    logger: Any = None,
    speed_active: bool = True,
    speed_unset_only: bool = False,
    policy: Any = None,
) -> int:
    """Routes DiT attention to INT8 where allowed; speed_active=False keeps auto routing off for
    bit-identical output; policy on or off beats the env switch; returns count; never raises."""
    try:
        return _install(pipe, target, requested, logger, speed_active, speed_unset_only, policy)
    except Exception as exc:  # noqa: BLE001 -- an optimisation: the processors keep their backend
        remove(pipe)
        if logger is not None:
            logger.info("diffusion.int8_attention: dispatch route skipped (%s)", exc)
        return 0


def _incumbent_call(original: Any, backend: Any) -> Any:
    """The incumbent as the processor runs it (a strided cuDNN pin races without diffusers' copies)."""

    def run(q: Any, k: Any, v: Any) -> Any:
        out = _Q21.maybe_strided(backend, (q, k, v), {"backend": backend})
        return out if out is not None else original(q, k, v, backend = backend)

    return run


def _race_wins(
    device: Any, dtype: Any, heads: int, head_dim: int, incumbent: Any, name: str, tokens: int
) -> bool:
    """Whether the kernel beats the incumbent by more than ``RACE_MARGIN`` at ``tokens`` tokens on this card. Timed
    like the card race, and stored only once settled (``diffusion_race_timing``); cached per card, dtype, geometry,
    incumbent, size and serving implementation; an out-of-memory probe is retried once, then counts as a loss for this call only (not cached, not persisted)."""
    import torch

    from . import diffusion_int8_attention as I8

    index = I8._device_index(torch.device(device))
    # keyed by the serving implementation (a failed CUDA kernel falls back to Triton)
    try:
        impl = I8.implementation(index, int(head_dim))
    except Exception:  # noqa: BLE001
        impl = None
    key = (str(device), str(dtype), int(heads), int(head_dim), name, int(tokens), impl)
    if key in _LONG_VERDICTS:
        return _LONG_VERDICTS[key]
    card = I8.card_name(index)
    stored_key = repr(("race", *key[1:]))
    stored = None
    if impl is not None:
        try:
            stored = I8.persisted().get(card, stored_key)
        except Exception:  # noqa: BLE001
            stored = None
    from .diffusion_race_timing import contradict, expired, keep_until, noisy_win, settle

    if isinstance(stored, dict) and not expired(stored.get("until")):
        stored = stored.get("won")
    if isinstance(stored, bool):
        _LONG_VERDICTS[key] = stored
        return stored

    def beats(ms: dict) -> bool:
        return ms["int8"] < I8.RACE_MARGIN * ms["incumbent"]

    won = timed = settled = False
    until = None
    # OOM is retried once; a second OOM is a loss for this call only: not cached or persisted.
    for _ in range(2):
        q = k = v = None
        try:
            # The timing events record on the current device's stream, so a secondary card must be current here.
            with torch.no_grad(), torch.cuda.device(device):
                q, k, v = I8.probe_inputs(device, dtype, tokens, heads, head_dim, seed = tokens)
                fns = {
                    "incumbent": lambda: incumbent(q, k, v),
                    "int8": lambda: I8.int8_attention(q, k, v),
                }
                ms = settle(
                    lambda first: I8._race_ms(fns, burst = first),
                    beats,
                    clash = lambda tries: contradict(tries, "int8", "incumbent", I8.RACE_MARGIN),
                )
            won, timed, settled = beats(ms), True, ms.settled
            sure = None if settled else noisy_win(ms.tries, "int8", "incumbent", I8.RACE_MARGIN)
            if sure is not None:
                won, settled, until = sure, True, keep_until()
        except torch.OutOfMemoryError:
            won = False
        finally:
            q = k = v = None
            torch.cuda.empty_cache()
        if timed:
            break
    if not timed:
        return won
    _LONG_VERDICTS[key] = won
    if impl is not None and settled:
        try:
            I8.persisted().put(
                card, stored_key, won if until is None else {"won": won, "until": until}
            )
        except Exception:  # noqa: BLE001
            pass
    return won


def long_verdict(
    device: Any,
    dtype: Any,
    heads: int,
    head_dim: int,
    incumbent: Any,
    name: str,
    tokens: Optional[tuple] = None,
) -> Optional[int]:
    """Crossover token count at LONG_RACE_TOKENS (or a FAMILY_RACE_TOKENS pair), else None."""
    from . import diffusion_int8_attention as I8

    large, small = tokens or LONG_RACE_TOKENS
    if not _race_wins(device, dtype, heads, head_dim, incumbent, name, large):
        return None
    if _race_wins(device, dtype, heads, head_dim, incumbent, name, small):
        return (small + int(I8.RACE_TOKENS[0])) // 2
    return (large + small) // 2


def mid_verdict(
    device: Any, dtype: Any, heads: int, head_dim: int, incumbent: Any, name: str
) -> int:
    """Floor: the race won only at the large size; the crossover lies where the kernel loses."""
    from . import diffusion_int8_attention as I8

    large, small = int(I8.RACE_TOKENS[0]), int(I8.RACE_TOKENS[-1])
    if _race_wins(device, dtype, heads, head_dim, incumbent, name, MID_RACE_TOKENS):
        return (MID_RACE_TOKENS + small) // 2
    return (large + MID_RACE_TOKENS) // 2


def _secondary_cards(primary: int, dits: Any = ()) -> tuple:
    """Other CUDA cards of this load (layer split or CFG replica); outside one, where dits run."""
    try:
        from .diffusion_multigpu import current_selection
        selection = current_selection()
    except Exception:  # noqa: BLE001
        return ()
    if selection is None:
        return tuple(c for c in _denoiser_cards(dits) if c != int(primary))
    if int(selection.primary) != int(primary):
        return ()
    return tuple(int(c) for c in selection.secondaries)


def _denoiser_cards(dits: Any) -> tuple:
    """CUDA indices the DiTs compute on: their weights' cards and an armed CFG-parallel router's replica card."""
    cards: dict = {}
    for dit in dits or ():
        router = getattr(dit, "__dict__", {}).get("_unsloth_cfg_router")
        secondary = getattr(router, "secondary", None)
        if (
            getattr(router, "disabled_reason", None) is None
            and getattr(secondary, "type", None) == "cuda"
            and secondary.index is not None
        ):
            cards[int(secondary.index)] = None
        # a tensor-parallel denoiser's shards sit outside its module tree: its record names their cards
        tp = getattr(dit, "__dict__", {}).get("_unsloth_tp2")
        for name in (tp or {}).get("devices", ()) if isinstance(tp, dict) else ():
            kind, _, index = str(name).partition(":")
            if kind == "cuda" and index.isdigit():
                cards[int(index)] = None
        tensors = getattr(dit, "parameters", None), getattr(dit, "buffers", None)
        for fn in tensors:
            if not callable(fn):
                continue
            try:
                for t in fn():
                    if t.device.type == "cuda" and t.device.index is not None:
                        cards[int(t.device.index)] = None
            except Exception:  # noqa: BLE001 - an unreadable module adds no card
                continue
    return tuple(cards)


def _card_floor(
    device: Any,
    dtype: Any,
    heads: int,
    head_dim: int,
    run: Any,
    name: str,
    forced: bool,
    env_force: bool,
) -> tuple:
    """(verdict, token floor or None) of one card: the accuracy check, then the race (both races unless forced)."""
    from . import diffusion_int8_attention as I8

    found = I8.verdict(device, dtype, heads, head_dim, run, name, timed = not forced)
    stand_in = (
        found.get("impl") == "triton"
        and not env_force
        and I8.impl_setting() == "auto"
        and not I8._is_rocm()
    )
    if forced and stand_in and found.get("ok"):
        found = I8.verdict(device, dtype, heads, head_dim, run, name, timed = True)
    if not found.get("ok"):
        return found, None
    if forced and not stand_in:
        return found, MIN_TOKENS
    if found.get("min_tokens") is None:
        minimum = long_verdict(device, dtype, heads, head_dim, run, name)
        return {**found, "long_min_tokens": minimum}, minimum
    minimum = int(found["min_tokens"])
    if minimum > int(I8.RACE_TOKENS[-1]):
        minimum = mid_verdict(device, dtype, heads, head_dim, run, name)
        found = {**found, "mid_min_tokens": minimum}
    return found, max(minimum, MIN_TOKENS)


def settles_without_flash(
    pipe: Any,
    target: Any,
    *,
    policy: Any = None,
    speed_active: bool = True,
    speed_unset_only: bool = False,
) -> bool:
    """Whether Auto's INT8-vs-native race settles this load without timing flash; the verdict is cached for install."""
    try:
        import torch

        from . import diffusion_int8_attention as I8
        from .diffusion_fp16_attention import wanted as fp16_attention_wanted

        device = torch.device(_target_device(target))
        if (
            not speed_active
            or not enabled()
            or I8.mode(policy) != "auto"
            or device.type != "cuda"
            or not I8._is_rocm()
        ):
            return False
        index = I8._device_index(device)
        dtype = getattr(target, "dtype", None)
        if I8._gfx_arch(index) not in FLASH_SETTLED_ARCHS or str(dtype) != "torch.bfloat16":
            return False
        dits, geometries = _dits(pipe), set()
        for dit in dits:
            half = fp16_attention_wanted(dit, device)
            if _auto_skip_reason(dit, pipe, rocm_auto_dits(index), True, half, speed_unset_only):
                return False
            for m in routable_modules(dit):
                head_dim = I8._head_dim(m)
                if head_dim is None:
                    return False
                geometries.add((int(m.heads), int(head_dim)))
        if not geometries or _secondary_cards(index, dits):
            return False
        I8.int8_attention_op()
        native = _incumbent_call(original_dispatch(), "native")
        for heads, head_dim in sorted(geometries):
            if I8.implementation(index, head_dim) is None:
                return False
            found = I8.verdict(
                torch.device("cuda", index), dtype, heads, head_dim, native, _race_name("native")
            )
            ms = (found.get("ms") or {}).get(int(I8.RACE_TOKENS[0])) or {}
            if not found.get("ok") or not ms:
                return False
            if float(ms["int8"]) > FLASH_SETTLED_RATIO * float(ms["incumbent"]):
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def rocm_consumer_klein_enabled() -> bool:
    """``ROCM_CONSUMER_KLEIN_ENV`` unset or truthy: Auto races FLUX.3 Klein on the RX 9060 XT / RX 7900 XTX."""
    raw = (os.environ.get(ROCM_CONSUMER_KLEIN_ENV) or "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def rocm_auto_dits(index: int) -> frozenset:
    """The DiTs the unset switch races on this ROCm card: ``ROCM_AUTO_DITS`` of its gfx arch and this OS, or none."""
    from . import diffusion_int8_attention as I8
    try:
        arch = I8._gfx_arch(index)
        dits = ROCM_AUTO_DITS.get((arch, sys.platform), frozenset())
        if arch in _ROCM_CONSUMER_ARCHS and not rocm_consumer_klein_enabled():
            return dits - {_ROCM_CONSUMER_KLEIN}
        return dits
    except Exception:  # noqa: BLE001 -- an unreadable arch keeps the incumbent
        return frozenset()


def _rocm_dispatch_dits(index: int) -> frozenset:
    """``rocm_auto_dits`` plus LTX-2.5 on its cards (``_ltx2_int8``: with which weights)."""
    from . import diffusion_int8_attention as I8

    dits = rocm_auto_dits(index)
    try:
        listed = (I8._gfx_arch(index), sys.platform) in LTX2_ROCM_CARDS | LTX2_GGUF_ROCM_CARDS
    except Exception:  # noqa: BLE001 -- an unreadable arch keeps the incumbent
        return dits
    return dits | {LTX2_DIT} if listed else dits


def _native_int8(dit: Any) -> bool:
    from .diffusion_native_quant import NATIVE_INT8, is_native_linear
    return any(is_native_linear(m) and m.scheme == NATIVE_INT8 for m in dit.modules())


def _ltx2_int8(dit: Any, index: int) -> bool:
    """Whether this LTX-2.5 denoiser multiplies in INT8, as the hosted INT8 build or as its GGUF, on a card listed for it."""
    from . import diffusion_gguf_w8a8
    from . import diffusion_int8_attention as I8

    if _native_int8(dit):
        return (I8._gfx_arch(index), sys.platform) in LTX2_ROCM_CARDS
    return _ltx2_gguf_card(index) and diffusion_gguf_w8a8.whole(dit)


def _ltx2_gguf_card(index: int) -> bool:
    from . import diffusion_int8_attention as I8
    return (I8._gfx_arch(index), sys.platform) in LTX2_GGUF_ROCM_CARDS


def ltx2_gguf_int8_but_for_a_lora(dit: Any, target: Any) -> bool:
    from . import diffusion_gguf_w8a8 as w8
    return bool(getattr(dit, w8._WHOLE, False)) and _ltx2_gguf_card(w8._card_index(target))


def install_ltx2_gguf(
    pipe: Any,
    target: Any,
    *,
    logger: Any = None,
    speed_active: bool = True,
    policy: Any = None,
) -> int:
    """``install`` again for an LTX-2.5 GGUF: the load picks the attention before the compile step patches the GGUF
    forward, and only then do its layers get their INT8 mark. Returns the count (0: attention as picked). Never raises."""
    from . import diffusion_gguf_w8a8
    try:
        if not any(
            type(d).__name__ == LTX2_DIT and diffusion_gguf_w8a8.whole(d) for d in _dits(pipe)
        ):
            return 0
        return install(pipe, target, logger = logger, speed_active = speed_active, policy = policy)
    except Exception as exc:  # noqa: BLE001 - an optimisation: the engaged backend stays
        if logger is not None:
            logger.warning("diffusion.int8_attention: not taken for the GGUF: %s", exc)
        return 0


def _auto_skip_reason(
    dit: Any,
    pipe: Any,
    auto_dits: Any,
    rocm: bool,
    half: bool,
    speed_unset_only: bool,
    index: int = 0,
) -> Optional[str]:
    from .diffusion_native_quant import is_native_quantised

    name = type(dit).__name__
    if name not in auto_dits:
        return "no measurement switched it on for this model, card and OS"
    if half and name in FP16_CARD_NATIVE_DITS:
        return "float16 attention is closer to float32 on this card"
    if speed_unset_only and name not in SPEED_UNSET_DITS and not half:
        return "Speed is unset and this load gives it no speed profile"
    if (
        name in AUTO_QUANTIZED_ONLY
        and not quantized_weights(dit)
        # Studio's own Linear class is no nn.Linear; on ROCm it also holds fp8, which was not measured
        and not (half and is_native_quantised(dit))
        and not (rocm and _native_int8(dit))
    ):
        return "it was measured on INT8 weights only and these are not"
    if name in AUTO_SINGLE_EXPERT_ONLY and two_expert_pipeline(pipe):
        return "a second expert denoises too"
    if name == LTX2_DIT:
        if not ltx2_rocm_enabled():
            return f"{LTX2_ROCM_ENV}=0"
        if getattr(pipe, "_unsloth_ltx25_upsampler", None) is None:
            return "only the full-size stage of the two-stage recipe takes it, and this load has one stage"
        if not _ltx2_int8(dit, index):
            return "no measurement switched it on for these weights on this card"
    return None


def _log_skips(skipped: dict, logger: Any) -> None:
    if logger is None:
        return
    known = AUTO_DITS.union(*ROCM_AUTO_DITS.values(), {LTX2_DIT})
    for name, reason in skipped.items():
        if name in known:
            logger.info(
                "diffusion.int8_attention: Auto keeps the standard attention for %s (%s)",
                name,
                reason,
            )


def _target_device(target: Any) -> str:
    return str(getattr(target, "torch_device", None) or getattr(target, "device", "") or "")


def _install(
    pipe: Any,
    target: Any,
    requested: Any,
    logger: Any,
    speed_active: bool = True,
    speed_unset_only: bool = False,
    policy: Any = None,
) -> int:
    import torch

    from . import diffusion_int8_attention as I8
    from .diffusion_fp16_attention import wanted as fp16_attention_wanted

    remove(pipe)
    setting = I8.mode(policy)
    if setting == "off" or not enabled():
        return 0
    forced = setting == "force" or I8.requested(requested)
    device = _target_device(target)
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return 0
    if not forced and not speed_active:
        _log_skips(
            {type(d).__name__: "Speed is off, or starts at a later picture" for d in _dits(pipe)},
            logger,
        )
        return 0
    dev = torch.device(device)
    index = I8._device_index(dev)
    dev = torch.device("cuda", index)
    rocm = I8._is_rocm()
    auto_dits = AUTO_DITS
    if rocm and not forced:
        auto_dits = _rocm_dispatch_dits(index)
    dtype = getattr(target, "dtype", None)
    if str(dtype) not in ("torch.float16", "torch.bfloat16"):
        dtype = (
            torch.bfloat16 if torch.cuda.get_device_capability(index) >= (8, 0) else torch.float16
        )
    candidates = []
    cuda_only = set()
    family: dict = {}
    skipped: dict = {}
    for dit in _dits(pipe):
        # a float32 denoiser on an fp16-only card reaches the kernel through diffusion_fp16_attention alone
        half = fp16_attention_wanted(dit, dev)
        reason = (
            None
            if forced
            else _auto_skip_reason(dit, pipe, auto_dits, rocm, half, speed_unset_only, index)
        )
        if reason is not None:
            skipped[type(dit).__name__] = reason
            continue
        native = set() if forced else native_block_modules(dit)
        mods = [
            m
            for m in routable_modules(dit)
            # a processor the strided race already lost for (install_auto) stays as it was
            if forced or not getattr(m.processor, "_unsloth_int8_raced", False)
        ]
        if type(dit).__name__ == LTX2_DIT and not forced:
            video = video_self_attention_modules(dit)
            mods = [m for m in mods if id(m) in video]
        if native:
            kept = [m for m in mods if id(m) in native]
            mods = [m for m in mods if id(m) not in native]
            if kept and logger is not None:
                logger.info(
                    "diffusion.int8_attention: %d attention module(s) of %s keep %s (NATIVE_BLOCKS: INT8 error on "
                    "their real inputs is several times the other blocks')",
                    len(kept),
                    type(dit).__name__,
                    _backend_name(getattr(kept[0].processor, "_attention_backend", None)),
                )
        candidates.extend(mods)
        family.update((id(m), type(dit).__name__) for m in mods)
        if not forced and not rocm and type(dit).__name__ in AUTO_CUDA_ONLY:
            cuda_only.update(id(m) for m in mods)
    _log_skips(skipped, logger)
    if not candidates or install_dispatch_route() == 0:
        return 0
    I8.int8_attention_op()
    original = original_dispatch()
    env_force = setting == "force" and I8.env_forced(policy)
    cards = [index] + [c for c in _secondary_cards(index, _dits(pipe)) if c != index]
    report: dict = {}
    routed = 0
    for m in candidates:
        proc = m.processor
        head_dim = I8._head_dim(m)
        if head_dim is None:
            continue
        incumbent = proc._attention_backend
        run = _incumbent_call(original, incumbent)
        floors: dict = {}
        impl = None
        for card in cards:
            if rocm and not forced and family.get(id(m)) not in _rocm_dispatch_dits(card):
                continue  # each card of a mixed ROCm load keeps its own measured Auto table
            impl_here = I8.implementation(card, head_dim)
            if impl_here is None or (id(m) in cuda_only and impl_here != "cuda"):
                continue
            name = _race_name(incumbent, card, dtype)
            found, minimum = _card_floor(
                torch.device("cuda", card),
                dtype,
                int(m.heads),
                head_dim,
                run,
                name,
                forced,
                env_force,
            )
            if id(m) in cuda_only and found.get("impl") != "cuda":
                # the verdict ran on Triton (the untried CUDA kernel failed in the check): not the measured path
                found, minimum = {**found, "ok": False, "error": "CUDA kernel only"}, None
            if minimum is not None and not forced and family.get(id(m)) == LTX2_DIT:
                minimum = max(minimum, LTX2_MIN_TOKENS)
                found = {**found, "min_tokens": minimum}
            report[(card, int(m.heads), head_dim, name)] = found
            if minimum is not None:
                floors[card] = minimum
                impl = impl or found.get("impl")
        if not floors:
            continue
        proc._attention_backend = route = Int8Route(
            incumbent,
            floors.get(index, min(floors.values())),
            dtype,
            index,
            head_dim,
            impl,
            cards = floors,
        )
        route.sinks = I8.sink_mode(family.get(id(m), ""), forced)
        if not forced:
            for card in floors:
                I8.register_route(card, head_dim, _raise_route_floor(route, card))
        routed += 1
    if logger is not None:
        for (card, heads, head_dim, name), found in report.items():
            logger.info(
                "diffusion.int8_attention: cuda:%d heads=%d head_dim=%d vs %s: impl=%s ok=%s cos=%s ms=%s "
                "min_tokens=%s%s%s%s",
                card,
                heads,
                head_dim,
                name,
                found.get("impl"),
                found.get("ok"),
                found.get("cos"),
                found.get("ms"),
                found.get("min_tokens"),
                f" long race min_tokens={found['long_min_tokens']}"
                if "long_min_tokens" in found
                else (
                    f" 2048 race min_tokens={found['mid_min_tokens']}"
                    if "mid_min_tokens" in found
                    else ""
                ),
                " (forced)" if forced else "",
                I8.race_note(found),
            )
        if routed:
            logger.info(
                "diffusion.int8_attention: %s on %d attention modules through the attention dispatch (cards %s)",
                I8.BACKEND,
                routed,
                ",".join(str(c) for c in cards),
            )
    return routed
