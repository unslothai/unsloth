# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Two-card Ulysses sequence parallel (guidance-free); bit-exact only if GEMMs keep a row's bits at
any row count; swaps match by module and call kind, not call order; plan mismatch or error keeps
one card.
FLUX.2 runs one joint text + image sequence: each card holds half the text and half the image tokens,
and every self-attention rebuilds the one-card key order."""

from __future__ import annotations

import contextlib
import inspect
import math
import os
import sys
import threading
import weakref
from typing import Any, Callable, Optional
from .diffusion_compiling import is_compiling as _thread_compiling

SP_ENV = "UNSLOTH_DIFFUSION_SEQUENCE_PARALLEL"
# 0 / off: an odd reference (SP_JOINT_TAIL) token count keeps the whole call on one card again, as before.
UNEVEN_TAIL_ENV = "UNSLOTH_DIFFUSION_SP_UNEVEN_REFERENCE"
# Below this many tokens per call the two swaps per layer cost more than half the step saves (images, short clips).
MIN_TOKENS = 4096
# Min priced one-card step for a split to pay; 0.15 s measured on Kaggle 2x T4.
SPLIT_MIN_STEP_S = 0.15
_LOAD_MIN_TOKENS: "weakref.WeakKeyDictionary[Any, int]" = weakref.WeakKeyDictionary()
# A card waiting longer than this on the other card's half gives up (both abort, the step reruns on one card).
WAIT_S = 600.0

# The plans this module was written and checked against: (key, kind, index or name, dim, expected_dims). A class
# whose diffusers ``_cp_plan`` reads differently is not split.
SP_PLANS: dict[str, tuple] = {
    "WanTransformer3DModel": (
        ("", "input", "timestep", 1, 2),
        ("rope", "output", 0, 1, 4),
        ("rope", "output", 1, 1, 4),
        ("blocks.0", "input", "hidden_states", 1, 3),
        ("proj_out", "gather", None, 1, 3),
    ),
    "Flux2Transformer2DModel": (
        ("", "input", "hidden_states", 1, 3),
        ("", "input", "encoder_hidden_states", 1, 3),
        ("", "input", "img_ids", 1, 3),
        ("", "input", "txt_ids", 1, 3),
        ("proj_out", "gather", None, 1, 3),
    ),
}
# Cuts follow the checked diffusers plan; per-token GEMMs whose row count changes (Wan 2.2 TI2V
# timestep embedding, output proj) run on all tokens on both cards for one-card bits; kinds: input /
# output cut args / outputs, gather joins an output, gather_input joins an argument before its
# module.
SP_EXEC_PLANS: dict[str, tuple] = {
    "WanTransformer3DModel": (
        ("condition_embedder", "output", 0, 1, 3),
        ("condition_embedder", "output", 1, 1, 3),
        ("rope", "output", 0, 1, 4),
        ("rope", "output", 1, 1, 4),
        ("blocks.0", "input", "hidden_states", 1, 3),
        ("proj_out", "gather_input", 0, 1, 3),
    ),
    # diffusers' cut of the four root inputs (ids also as [S, 4]); joined before proj_out, as for Wan
    "Flux2Transformer2DModel": (
        ("", "input", "hidden_states", 1, 3),
        ("", "input", "encoder_hidden_states", 1, 3),
        ("", "input", "img_ids", 1, 3),
        ("", "input", "img_ids", 0, 2),
        ("", "input", "txt_ids", 1, 3),
        ("", "input", "txt_ids", 0, 2),
        ("proj_out", "gather_input", 0, 1, 3),
    ),
    "Flux3Transformer2DModel": (
        ("", "input", "hidden_states", 1, 3),
        ("", "input", "encoder_hidden_states", 1, 3),
        ("", "input", "img_ids", 0, 2),
        ("", "input", "img_ids", 1, 3),
        ("", "input", "txt_ids", 0, 2),
        ("", "input", "txt_ids", 1, 3),
        ("", "input", "image_cond_hidden_states", 1, 3),
        ("", "input", "image_cond_ids", 0, 2),
        ("", "input", "image_cond_ids", 1, 3),
        ("proj_out", "gather_input", 0, 1, 3),
    ),
    # Z-Image's token cuts are made in ``_zimage_rank``; this plan lists only the final joint gather.
    "ZImageTransformer2DModel": (("all_final_layer.2-1", "gather_joint", 0, 1, 3),),
}
# Classes with no diffusers ``_cp_plan``: split only while the sources they rely on hash as checked.
SP_SOURCE_GATED = frozenset({"Flux3Transformer2DModel", "ZImageTransformer2DModel"})
# Attention processor classes whose self-attention call passes ``parallel_config`` (diffusers' context parallel
# hook point): the mark Studio sets there is how a call is told apart from cross-attention.
SP_PROCESSORS = frozenset(
    {
        "WanAttnProcessor",
        "Flux2AttnProcessor",
        "Flux2ParallelSelfAttnProcessor",
        "Flux3AttnProcessor",
        # Studio's FLUX.3 processors run the stock call under the mark; ``_ulysses`` picks their INT8 kernel instead.
        "UnslothFlux3QkProcessor",
        "UnslothFlux3StridedAttnProcessor",
        "ZSingleStreamAttnProcessor",
    }
)
# Joint-sequence denoisers: the root input whose tokens lead every self-attention's sequence. Each card holds its
# half of them in front of its half of the image tokens; the swap puts them back in one-card order.
SP_JOINT_PREFIX: dict[str, str] = {
    "Flux2Transformer2DModel": "encoder_hidden_states",
    "Flux3Transformer2DModel": "encoder_hidden_states",
}
# Joint classes' optional trailing run: (its input, the input whose tokens sit between the prefix and it).
SP_JOINT_TAIL: dict[str, tuple] = {
    "Flux3Transformer2DModel": ("image_cond_hidden_states", "hidden_states"),
}
# Name prefix of the joint modules (unlisted classes: all joint); the rest take no text prefix.
SP_JOINT_BLOCKS: dict[str, str] = {
    "Flux3Transformer2DModel": "single_transformer_blocks.",
    "ZImageTransformer2DModel": "layers.",
}
# These prefixes skip the swap check unless the call sets its SP_JOINT_TAIL input (text-to-image never runs them).
SP_SWAP_CHECKED: dict[str, tuple] = {
    "Flux3Transformer2DModel": ("mode_blocks.image_cond.",),
    "ZImageTransformer2DModel": ("siglip_refiner.",),
}
# Z-Image's leading run is built in its forward, not a root input, and its pipeline passes inputs by position.
SP_BUILT_PREFIX = frozenset({"ZImageTransformer2DModel"})
SP_KEYWORD_BOUND = frozenset({"ZImageTransformer2DModel"})
# Z-Image pads its image and its text run each to a multiple of this many tokens (diffusers' ``SEQ_MULTI_OF``).
ZIMAGE_SEQ_MULTIPLE = 32
# Root inputs a joint call must leave unset: reference-image KV caching changes what each attention sees.
SP_UNSPLIT_INPUTS: dict[str, tuple] = {
    "Flux2Transformer2DModel": (
        "kv_cache",
        "kv_cache_mode",
        "num_ref_tokens",
        "joint_attention_kwargs",
    ),
    "Flux3Transformer2DModel": (
        "attention_kwargs",
        "unsloth_cond",
        "unsloth_prefix",
    ),
    "ZImageTransformer2DModel": (
        "controlnet_block_samples",
        "siglip_feats",
        "image_noise_mask",
        "joint_attention_kwargs",
    ),
}

STATS = {
    "forwards": 0,
    "swaps": 0,
    "bytes": 0,
    "repeat_reads": 0,
    "failures": 0,
    "last_error": None,
}

_TLS = threading.local()
_PATCH_LOCK = threading.Lock()


def mode() -> str:
    """``off`` / ``auto`` (default) / ``force``."""
    raw = (os.environ.get(SP_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no", "disable", "disabled"):
        return "off"
    return "force" if raw == "force" else "auto"


def uneven_tail_enabled() -> bool:
    """An odd reference run splits as ceil / floor halves (default on); its swaps already carry each card's length."""
    raw = (os.environ.get(UNEVEN_TAIL_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no", "disable", "disabled")


def uneven_tail(module: Any, kwargs: dict) -> Optional[tuple]:
    """``(card 0, card 1)`` reference tokens of a call whose SP_JOINT_TAIL run is odd, else None."""
    tail = SP_JOINT_TAIL.get(type(module).__name__)
    value = kwargs.get(tail[0]) if tail is not None else None
    if not _torch().is_tensor(value) or value.dim() != 3 or int(value.shape[1]) % 2 == 0:
        return None
    return _split_sizes(int(value.shape[1]))


def _torch():
    import torch
    return torch


class _Mark:
    """Set as ``processor._parallel_config`` during a split call: names the attention module, so the two cards'
    swaps pair by module."""

    __slots__ = ("name", "int8")

    def __init__(
        self,
        name: str,
        int8: Optional[tuple] = None,
    ):
        self.name = name
        self.int8 = int8

    def __repr__(self) -> str:
        return f"_Mark({self.name!r})"


class SequenceParallelError(RuntimeError):
    pass


def _split_sizes(n: int) -> tuple[int, int]:
    first = (int(n) + 1) // 2
    return first, int(n) - first


def _chunk(x: Any, dim: int, rank: int) -> Any:
    first, second = _split_sizes(x.shape[dim])
    start, size = (0, first) if rank == 0 else (first, second)
    return x.narrow(dim, start, size).contiguous()


_SOURCE_CHECKED: dict = {}


def _stock_of(fn: Any, patched: Any, stock: dict, cls: type) -> Any:
    if fn is patched:
        for c in cls.__mro__:
            if c in stock:
                return stock[c]
        return None
    return fn


def _flux3_sources_checked(cls: type) -> bool:
    from . import diffusion_cond_blocks as cb

    mod = sys.modules.get(getattr(cls, "__module__", ""))
    single = getattr(mod, "Flux3SingleTransformerBlock", None)
    proc = getattr(mod, "Flux3AttnProcessor", None)
    if single is None or proc is None:
        return False
    forward = _stock_of(cls.forward, cb._flux3_cached_forward, cb._PATCHED, cls)
    joint = _stock_of(single.forward, cb._flux3_span_single_forward, cb._PATCHED_SINGLE, single)
    if forward is None or joint is None:
        return False
    import hashlib

    def sha16(fn: Any) -> Optional[str]:
        try:
            return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:16]
        except Exception:  # noqa: BLE001
            return None

    from .diffusion_autoopt.patches import source_digest
    from .diffusion_flux3_attn import _PROCESSOR_DIGESTS

    return (
        sha16(forward) in cb._FLUX3_FORWARD_SHA
        and sha16(joint) in cb._FLUX3_SINGLE_SHA
        and source_digest(proc.__call__) in _PROCESSOR_DIGESTS
    )


def _sha16(fn: Any) -> Optional[str]:
    import hashlib
    try:
        return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        return None


# diffusers 0.42.1: the forward cuts no tokens, and blocks mix tokens only in attention.
_ZIMAGE_SHA = {
    "forward": frozenset({"b0ae2e5b7a2d0743"}),
    "_prepare_sequence": frozenset({"179f5372e35d90f7"}),
    "_build_unified_sequence": frozenset({"2ff82ffcdd2901cd"}),
    "block": frozenset({"0010ab78ad4019c9"}),
}


def _zimage_sources_checked(cls: type) -> bool:
    from . import diffusion_arch_patches as arch
    from . import diffusion_zimage_fused as fused
    from .diffusion_autoopt.patches import source_digest

    mod = sys.modules.get(getattr(cls, "__module__", ""))
    block = getattr(mod, "ZImageTransformerBlock", None)
    proc = getattr(mod, "ZSingleStreamAttnProcessor", None)
    if block is None or proc is None:
        return False
    # Studio's fused attention runs the stock call outside a trace; its block forward only fuses two residual adds
    call = proc.__dict__.get("__call__")
    if getattr(call, "__unsloth_zimage_fused__", False):
        call = fused._STATE.get("stock")
    blocks = _ZIMAGE_SHA["block"] | {_sha16(arch._zimage_forward)}
    return (
        all(
            _sha16(getattr(cls, name)) in _ZIMAGE_SHA[name]
            for name in ("forward", "_prepare_sequence", "_build_unified_sequence")
        )
        and _sha16(block.forward) in blocks
        and call is not None
        and source_digest(call) in fused._FINGERPRINTS["ZSingleStreamAttnProcessor.__call__"]
    )


_SOURCE_CHECKS: dict[str, Callable[[type], bool]] = {
    "Flux3Transformer2DModel": _flux3_sources_checked,
    "ZImageTransformer2DModel": _zimage_sources_checked,
}


def _sources_checked(cls: type) -> bool:
    key = (cls, cls.__dict__.get("forward"))
    hit = _SOURCE_CHECKED.get(key)
    if hit is None:
        try:
            hit = bool(_SOURCE_CHECKS[cls.__name__](cls))
        except Exception:  # noqa: BLE001
            hit = False
        _SOURCE_CHECKED[key] = hit
    return hit


def read_plan(cls: Any) -> Optional[tuple]:
    name = getattr(cls, "__name__", "")
    if name in SP_SOURCE_GATED:
        return SP_EXEC_PLANS[name] if isinstance(cls, type) and _sources_checked(cls) else None
    expected = SP_PLANS.get(name)
    raw = getattr(cls, "_cp_plan", None)
    if expected is None or not isinstance(raw, dict):
        return None
    found = []
    try:
        for key, spec in raw.items():
            if isinstance(spec, dict):
                for name, inner in spec.items():
                    if isinstance(inner, (list, tuple)):
                        return None
                    if getattr(inner, "split_output", False):
                        found.append(
                            (key, "output", name, int(inner.split_dim), inner.expected_dims)
                        )
                    else:
                        found.append(
                            (key, "input", name, int(inner.split_dim), inner.expected_dims)
                        )
            elif hasattr(spec, "gather_dim"):
                found.append((key, "gather", None, int(spec.gather_dim), spec.expected_dims))
            else:
                return None
    except Exception:  # noqa: BLE001 - an unreadable plan: no split
        return None
    if sorted(found, key = repr) != sorted(expected, key = repr):
        return None
    return SP_EXEC_PLANS.get(cls.__name__, tuple(found))


def priced_min_tokens(
    params: float,
    tflops: Optional[float],
    efficiency: float = 1.0,
) -> int:
    try:
        rate = float(tflops) * 1e12
        flops_per_token = 2.0 * float(params) * float(efficiency)
    except (TypeError, ValueError):
        return MIN_TOKENS
    if not (rate > 0 and flops_per_token > 0) or math.isinf(rate):
        return MIN_TOKENS
    return max(1, min(MIN_TOKENS, int(math.ceil(SPLIT_MIN_STEP_S * rate / flops_per_token))))


def note_min_tokens(module: Any, tokens: Optional[int]) -> None:
    with contextlib.suppress(TypeError):
        if tokens is None:
            _LOAD_MIN_TOKENS.pop(module, None)
        else:
            _LOAD_MIN_TOKENS[module] = max(1, min(MIN_TOKENS, int(tokens)))


def min_tokens(module: Any) -> int:
    try:
        return int(_LOAD_MIN_TOKENS.get(module, MIN_TOKENS))
    except TypeError:
        return MIN_TOKENS


def refusal(module: Any, tokens: Optional[int] = None) -> Optional[str]:
    """Why a call of ``module`` is not split across two cards, or None."""
    if mode() == "off":
        return f"{SP_ENV}=0"
    torch = _torch()
    if torch.is_grad_enabled():
        return "gradients enabled"
    if _thread_compiling():
        return "inside a compile"
    cls = type(module)
    if read_plan(cls) is None:
        if cls.__name__ in SP_SOURCE_GATED:
            return f"{cls.__name__}'s diffusers source differs from the checked one"
        return (
            f"{cls.__name__} has no checked sequence-parallel plan"
            if cls.__name__ not in SP_PLANS
            else f"{cls.__name__}'s diffusers context-parallel plan differs from the checked one"
        )
    # Also a compile moved below an offload hook (diffusion_block_graph), which clears _compiled_call_impl.
    from .diffusion_cfg_batch import compiled_denoiser

    compiled = compiled_denoiser(module)
    if compiled is not None:
        return f"compiled submodules ({compiled})"
    for name, sub in module.named_modules():
        proc = getattr(sub, "processor", None)
        if proc is None or not hasattr(sub, "heads"):
            continue
        if type(proc).__name__ not in SP_PROCESSORS:
            return f"{name} runs {type(proc).__name__}"
        if getattr(proc, "_parallel_config", None) is not None:
            return f"{name} already has a context-parallel config"
        if int(sub.heads) % 2:
            return f"{name} has an odd head count ({sub.heads})"
    floor = min_tokens(module)
    if tokens is not None and mode() != "force" and int(tokens) < floor:
        return f"{tokens} tokens, under {floor}"
    return None


def call_tokens(
    module: Any,
    latent: Any,
    kwargs: Optional[dict] = None,
) -> Optional[int]:
    """Tokens per sample of a call on ``latent``: (B, C, F, H, W) after patching, or a packed (B, S, C) sequence plus
    the joint prefix (FLUX.2: image + text tokens). None when unreadable."""
    try:
        if type(module).__name__ == "ZImageTransformer2DModel":
            runs = _zimage_runs(kwargs or {})
            return None if runs is None else sum(runs)
        prefix = SP_JOINT_PREFIX.get(type(module).__name__)
        if prefix is not None:
            text = (kwargs or {}).get(prefix)
            tail = SP_JOINT_TAIL.get(type(module).__name__)
            ref = (kwargs or {}).get(tail[0]) if tail is not None else None
            return (
                int(latent.shape[1])
                + (int(text.shape[1]) if text is not None else 0)
                + (int(ref.shape[1]) if ref is not None else 0)
            )
        patch = tuple(int(p) for p in module.config.patch_size)
        f, h, w = (int(s) for s in latent.shape[-3:])
        return (f // patch[0]) * (h // patch[1]) * (w // patch[2])
    except Exception:  # noqa: BLE001
        return None


def joint_sequence(name: str) -> bool:
    return name in SP_JOINT_PREFIX or name in SP_BUILT_PREFIX


def _padded(n: int, multiple: int) -> int:
    return -(-int(n) // multiple) * multiple


def _zimage_runs(kwargs: dict) -> Optional[tuple]:
    torch = _torch()
    x, cap = kwargs.get("x"), kwargs.get("cap_feats")
    if not (
        isinstance(x, (list, tuple)) and isinstance(cap, (list, tuple)) and len(x) == len(cap) == 1
    ):
        return None
    if not (
        torch.is_tensor(x[0]) and x[0].dim() == 4 and torch.is_tensor(cap[0]) and cap[0].dim() == 2
    ):
        return None
    patch, f_patch = int(kwargs.get("patch_size", 2)), int(kwargs.get("f_patch_size", 1))
    f, h, w = (int(n) for n in x[0].shape[1:])
    image = (f // f_patch) * (h // patch) * (w // patch)
    return _padded(image, ZIMAGE_SEQ_MULTIPLE), _padded(cap[0].shape[0], ZIMAGE_SEQ_MULTIPLE)


def _zimage_call_refusal(kwargs: dict) -> Optional[str]:
    x, cap = kwargs.get("x"), kwargs.get("cap_feats")
    if not (isinstance(x, (list, tuple)) and isinstance(cap, (list, tuple))):
        return "x or cap_feats is not a list"
    if len(x) != 1 or len(cap) != 1:
        return f"a batch of {len(x)} images"
    if (kwargs.get("patch_size", 2), kwargs.get("f_patch_size", 1)) != (2, 1):
        return "patching other than 2-1"
    if _zimage_runs(kwargs) is None:
        return "x is not one [C, F, H, W] latent with one [S, C] caption"
    return None


def call_refusal(module: Any, kwargs: dict) -> Optional[str]:
    """Why this call's inputs are not split, or None; joint calls need even text and image token counts (equal card
    halves). A one-reference edit's reference run may be odd: card 0 takes the extra token (``_split_sizes``), and
    each swap and gather joins the cards' runs by their own lengths."""
    torch = _torch()
    name = type(module).__name__
    for key in SP_UNSPLIT_INPUTS.get(name, ()):
        value = kwargs.get(key)
        unset = (
            value is None
            or value is False
            or (isinstance(value, (int, float)) and value == 0)
            or (isinstance(value, dict) and not value)
        )
        if not unset:
            return f"{key} is set"
    if name == "ZImageTransformer2DModel":
        return _zimage_call_refusal(kwargs)
    prefix = SP_JOINT_PREFIX.get(name)
    if prefix is None:
        return None
    keys = ["hidden_states", prefix]
    tail = SP_JOINT_TAIL.get(name)
    if tail is not None and kwargs.get(tail[0]) is not None:
        keys.append(tail[0])
    for key in keys:
        value = kwargs.get(key)
        if not torch.is_tensor(value) or value.dim() != 3:
            return f"{key} is not a [B, S, C] tensor"
        count = int(value.shape[1])
        # only the reference run may split unevenly; the one-reference checks below still apply to it
        uneven_ok = len(keys) > 2 and key == keys[-1] and count > 1 and uneven_tail_enabled()
        if count % 2 and not uneven_ok:
            return f"odd {key} token count ({count})"
    if len(keys) > 2:
        ids = kwargs.get("image_cond_ids")
        n = int(kwargs[tail[0]].shape[1])
        if not torch.is_tensor(ids) or ids.dim() not in (2, 3) or int(ids.shape[-2]) != n:
            return f"image_cond_ids does not hold one row per {tail[0]} token"
        # Limit measured on 2x T4: a 1024 edit with one 1024 reference peaked 295 MiB over a text-to-image split.
        refs = reference_count(ids)
        if refs != 1:
            return f"an edit with {refs} references (only one-reference edits split)"
        image = int(kwargs["hidden_states"].shape[1])
        if n > image:
            return f"{n} reference tokens, over the image's {image}"
    return None


def tail_call(module: Any, kwargs: dict) -> bool:
    tail = SP_JOINT_TAIL.get(type(module).__name__)
    return tail is not None and kwargs.get(tail[0]) is not None


_REF_COUNTS: list = []


def reference_count(ids: Any) -> int:
    """References in FLUX.3 reference ids: diffusers gives reference ``i`` its own last-axis coordinate ``-(1 + i)``."""
    for key, ref, count in _REF_COUNTS:
        if key == id(ids) and ref() is ids:
            return count
    rows = ids[0] if ids.dim() == 3 else ids
    count = int(_torch().unique(rows[:, -1]).numel())
    with contextlib.suppress(TypeError):
        _REF_COUNTS.append((id(ids), weakref.ref(ids), count))
        del _REF_COUNTS[:-4]
    return count


def keyword_call(module: Any, args: tuple, kwargs: dict) -> tuple:
    """Bind positional inputs to their names for SP_KEYWORD_BOUND classes, since a split cuts inputs by name."""
    if not args or type(module).__name__ not in SP_KEYWORD_BOUND:
        return args, kwargs
    try:
        params = list(inspect.signature(type(module).forward).parameters.values())
        bound = inspect.Signature(params).bind(module, *args, **kwargs)
    except (TypeError, ValueError):
        return args, kwargs
    if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params):
        return args, kwargs
    named = dict(bound.arguments)
    named.pop(params[0].name, None)
    return (), named


# FLUX.3 text pads to a multiple of diffusers' default ``pad_multiple`` (80), not ``max_sequence_length``.
FLUX3_TEXT_WINDOW = 80


def _flux3_text_window(pipe: Any) -> int:
    try:
        blocks = getattr(getattr(pipe, "_modular", None), "_blocks", None)
        step = blocks.sub_blocks.get("text_encoder") if blocks is not None else None
        window = int(getattr(step, "pad_multiple", 0) or 0)
        return window if window > 0 else FLUX3_TEXT_WINDOW
    except Exception:  # noqa: BLE001
        return FLUX3_TEXT_WINDOW


def default_request_tokens(pipe: Any, width: int, height: int) -> Optional[tuple]:
    """(image, text) tokens of a default ``width`` x ``height`` render; None when unreadable or not joint-sequence."""
    try:
        name = type(getattr(pipe, "transformer", None)).__name__
        if not joint_sequence(name):
            return None
        side = int(pipe.vae_scale_factor) * 2
        if name == "ZImageTransformer2DModel":
            # prompt length is unknown before a render: take the text run at its least, one padded multiple
            image = (int(height) // side) * (int(width) // side)
            return _padded(image, ZIMAGE_SEQ_MULTIPLE), ZIMAGE_SEQ_MULTIPLE
        if name == "Flux3Transformer2DModel":
            text = _flux3_text_window(pipe)
        else:
            text = inspect.signature(type(pipe).__call__).parameters["max_sequence_length"].default
        if side <= 0 or not isinstance(text, int):
            return None
        return (int(height) // side) * (int(width) // side), int(text)
    except Exception:  # noqa: BLE001
        return None


def _card_identity(device: Any) -> Optional[tuple]:
    torch = _torch()
    if getattr(device, "type", None) != "cuda":
        return None
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    props = torch.cuda.get_device_properties(index)
    return (str(props.name), (int(props.major), int(props.minor)))


# Classes whose split also needs two cards of one model (name and compute capability); others keep only the device
# type rule they shipped with (Wan).
SP_SAME_CARD = frozenset(
    {"Flux2Transformer2DModel", "Flux3Transformer2DModel", "ZImageTransformer2DModel"}
)


def pair_refusal(
    primary: Any,
    secondary: Any,
    cls_name: Optional[str] = None,
    identify: Optional[Callable[[Any], Any]] = None,
) -> Optional[str]:
    """Why two cards do not split a call of ``cls_name`` between them, or None. For :data:`SP_SAME_CARD` classes each
    card runs half the tokens, so a slower card sets the pace of both (``force`` splits anyway). ``identify``
    (device -> (name, ...)) replaces the CUDA properties query (placement passes its probed names)."""
    torch = _torch()
    primary, secondary = torch.device(primary), torch.device(secondary)
    if primary.type != secondary.type:
        return "the replica is on another device type"
    if mode() == "force" or cls_name not in SP_SAME_CARD:
        return None
    try:
        identify = identify or _card_identity
        a, b = identify(primary), identify(secondary)
    except Exception as exc:  # noqa: BLE001 - unreadable card: no split
        return f"card properties unreadable ({type(exc).__name__})"
    if a != b:
        return (
            f"{primary} ({a[0] if a else '?'}) and {secondary} ({b[0] if b else '?'}) are different cards: each runs "
            "half the tokens, so the slower one sets the pace"
        )
    return None


class _Store:
    """The two cards' halves for one split call, keyed by (attention name, kind, publishing rank). A publisher keeps
    its entries for its last two attention names only: the other card can be at most one name behind it."""

    def __init__(self, devices: tuple):
        self.devices = devices
        self.cond = threading.Condition()
        self.entries: dict = {}
        self.names: tuple = ([], [])
        self.failed: Optional[str] = None
        self.seen: tuple = (set(), set())

    def fail(self, why: str) -> None:
        with self.cond:
            if self.failed is None:
                self.failed = why
            self.cond.notify_all()

    def publish(self, rank: int, name: str, kind: str, payload: Any) -> None:
        torch = _torch()
        key = (name, kind, rank)
        with self.cond:
            if key in self.entries:
                # a repeated call on the same inputs: the first copy stands
                STATS["repeat_reads"] += 1
                return
        src = self.devices[rank]
        dst = self.devices[1 - rank]
        moved = tuple(t.to(dst, non_blocking = True) for t in payload)
        event = None
        if getattr(src, "type", None) == "cuda":
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(src))
        nbytes = sum(t.numel() * t.element_size() for t in moved)
        with self.cond:
            names = self.names[rank]
            if name not in names:
                names.append(name)
                while len(names) > 2:
                    old = names.pop(0)
                    for k in [k for k in self.entries if k[0] == old and k[2] == rank]:
                        del self.entries[k]
            self.entries[key] = (moved, event)
            STATS["swaps"] += 1
            STATS["bytes"] += int(nbytes)
            self.cond.notify_all()

    def fetch(self, rank: int, name: str, kind: str) -> tuple:
        torch = _torch()
        key = (name, kind, 1 - rank)
        with self.cond:
            ok = self.cond.wait_for(
                lambda: key in self.entries or self.failed is not None, timeout = WAIT_S
            )
            if self.failed is not None:
                raise SequenceParallelError(f"the other card failed ({self.failed})")
            if not ok:
                raise SequenceParallelError(f"timed out waiting for {name} {kind}")
            moved, event = self.entries[key]
        dev = self.devices[rank]
        if event is not None and getattr(dev, "type", None) == "cuda":
            stream = torch.cuda.current_stream(dev)
            stream.wait_event(event)
            for t in moved:
                t.record_stream(stream)
        return moved


class _Rank:
    __slots__ = ("store", "rank", "prefix", "joint", "middle")

    def __init__(
        self,
        store: _Store,
        rank: int,
        prefix: tuple = (0, 0),
        joint: Optional[str] = None,
        middle: tuple = (0, 0),
    ):
        self.store = store
        self.rank = rank
        self.prefix = (int(prefix[0]), int(prefix[1]))
        self.joint = joint
        self.middle = (int(middle[0]), int(middle[1]))


@contextlib.contextmanager
def _as_rank(ctx: _Rank):
    """This thread runs ``ctx``'s half. No CUDA graph records or replays meanwhile: the other card's thread issues
    CUDA work the whole time, so a block or step graph would wait out its hold on every call, and a replay would skip
    the swaps its kernels need."""
    previous = getattr(_TLS, "ctx", None)
    _TLS.ctx = ctx
    try:
        from .diffusion_bg_compile import no_capture
    except Exception:  # noqa: BLE001 - no graph machinery: nothing records
        no_capture = contextlib.nullcontext
    try:
        with no_capture():
            yield
    finally:
        _TLS.ctx = previous


def _arg(args: tuple, kwargs: dict, index: int, name: str) -> Any:
    return args[index] if len(args) > index else kwargs.get(name)


def _ulysses(
    ctx: _Rank,
    name: str,
    inner: Callable,
    args: tuple,
    kwargs: dict,
    int8: Optional[tuple] = None,
) -> Any:
    """Self-attention over both cards' tokens for half the heads; ``int8``: (token floor, sink mode)."""
    torch = _torch()
    q, k, v = (_arg(args, kwargs, i, n) for i, n in enumerate(("query", "key", "value")))
    if not all(torch.is_tensor(t) and t.dim() == 4 for t in (q, k, v)):
        raise SequenceParallelError(f"{name}: attention inputs are not [B, S, H, D]")
    if _arg(args, kwargs, 3, "attn_mask") is not None:
        raise SequenceParallelError(f"{name}: a masked self-attention cannot be split by heads")
    heads = int(q.shape[2])
    if heads % 2 or int(k.shape[2]) != heads or int(v.shape[2]) != heads:
        raise SequenceParallelError(f"{name}: {heads} query heads cannot be halved")
    r = ctx.rank
    half = heads // 2
    own = slice(r * half, (r + 1) * half)
    other = slice((1 - r) * half, (2 - r) * half)
    same = tuple(q.shape) == tuple(k.shape) == tuple(v.shape)
    if same:
        payload = (torch.stack((q[:, :, other], k[:, :, other], v[:, :, other])),)
    else:
        payload = (
            q[:, :, other].contiguous(),
            torch.stack((k[:, :, other], v[:, :, other])),
        )
    ctx.store.seen[r].add(name)
    ctx.store.publish(r, name, "qkv", payload)
    got = ctx.store.fetch(r, name, "qkv")
    if same:
        pq, pk, pv = got[0].unbind(0)
    else:
        pq = got[0]
        pk, pv = got[1].unbind(0)
    joint = ctx.joint is None or name.startswith(ctx.joint)
    cuts = tuple(c for c in (ctx.prefix, ctx.middle) if c[0] or c[1]) if joint else ()
    lead = (sum(c[0] for c in cuts), sum(c[1] for c in cuts))
    sizes = (int(q.shape[1]), int(pq.shape[1])) if r == 0 else (int(pq.shape[1]), int(q.shape[1]))
    if sizes[0] < lead[0] or sizes[1] < lead[1]:
        raise SequenceParallelError(f"{name}: {sizes} tokens hold no {cuts} leading runs")

    def join(mine: Any, theirs: Any) -> Any:
        a, b = (mine, theirs) if r == 0 else (theirs, mine)
        if not cuts:
            return torch.cat((a, b), dim = 1)
        parts, at = [], [0, 0]
        for n0, n1 in cuts:
            parts += [a[:, at[0] : at[0] + n0], b[:, at[1] : at[1] + n1]]
            at = [at[0] + n0, at[1] + n1]
        return torch.cat((*parts, a[:, at[0] :], b[:, at[1] :]), dim = 1)

    full = (join(q[:, :, own], pq), join(k[:, :, own], pk), join(v[:, :, own], pv))
    rest = tuple(args[3:]) if len(args) > 3 else ()
    kw = {key: val for key, val in kwargs.items() if key not in ("query", "key", "value")}
    if "backend" in kw:
        kw["backend"] = _primary_route(kw["backend"], q.device, ctx.store.devices[0])
    if int8 is not None and int(full[0].shape[1]) >= int(int8[0]):
        from . import diffusion_int8_attention as _i8
        out = _i8.int8_attention_call(*full, int8[1]) if int8[1] else _i8.int8_attention_call(*full)
    else:
        out = inner(*full, *rest, **kw)
    if not cuts:
        pieces = (out[:, : sizes[0]], out[:, sizes[0] :])
    else:
        own: tuple = ([], [])
        at = 0
        for n0, n1 in cuts:
            own[0].append(out[:, at : at + n0])
            own[1].append(out[:, at + n0 : at + n0 + n1])
            at += n0 + n1
        rest0 = sizes[0] - lead[0]
        own[0].append(out[:, at : at + rest0])
        own[1].append(out[:, at + rest0 :])
        pieces = tuple(torch.cat(p, dim = 1) for p in own)
    mine_tok, their_tok = pieces if r == 0 else pieces[::-1]
    ctx.store.publish(r, name, "out", (their_tok.contiguous(),))
    (theirs,) = ctx.store.fetch(r, name, "out")
    return torch.cat((mine_tok, theirs) if r == 0 else (theirs, mine_tok), dim = 2)


_PINNED: dict = {}


def _primary_route(backend: Any, device: Any, primary: Any) -> Any:
    """Route INT8 attention by the primary card's token floor, so both cards run the kernel the primary would."""
    cards = getattr(backend, "cards", None)
    if not isinstance(cards, dict) or not hasattr(backend, "incumbent"):
        return backend
    torch = _torch()
    try:
        primary, device = torch.device(primary), torch.device(device)
    except (TypeError, RuntimeError):
        return backend
    if device.type != "cuda" or primary.type != "cuda":
        return backend
    floor = cards.get(primary.index if primary.index is not None else torch.cuda.current_device())
    if floor is None:
        return backend.incumbent
    if cards.get(device.index) == floor:
        return backend
    key = (id(backend), device.index)
    hit = _PINNED.get(key)
    if hit is None or hit[0] is not backend or hit[1].cards.get(device.index) != floor:
        clone = str.__new__(type(backend), str(backend))
        clone.__dict__.update(backend.__dict__)
        clone.cards = {**cards, int(device.index): int(floor)}
        clone.min_tokens = min(clone.cards.values())
        hit = _PINNED[key] = (backend, clone)
    return hit[1]


def _wrap_dispatch(inner: Callable) -> Callable:
    def dispatch_attention_fn(*args: Any, **kwargs: Any) -> Any:
        mark = kwargs.get("parallel_config")
        if isinstance(mark, _Mark):
            kwargs["parallel_config"] = None
            ctx = getattr(_TLS, "ctx", None)
            if ctx is not None:
                return _ulysses(ctx, mark.name, inner, args, kwargs, mark.int8)
        return inner(*args, **kwargs)

    dispatch_attention_fn._unsloth_sequence_parallel = True  # type: ignore[attr-defined]
    dispatch_attention_fn.__wrapped__ = inner  # type: ignore[attr-defined]
    return dispatch_attention_fn


def _dispatch_modules(modules: tuple) -> list:
    names = set()
    for module in modules:
        for sub in module.modules():
            proc = getattr(sub, "processor", None)
            if proc is not None and type(proc).__name__ in SP_PROCESSORS:
                # a Studio subclass falls back to its diffusers base's call, which reads its own module's dispatch
                names.update(
                    c.__module__ for c in type(proc).__mro__ if c.__name__ in SP_PROCESSORS
                )
    return [sys.modules[n] for n in sorted(names) if n in sys.modules]


def _int8_routes(module: Any, device: Any) -> dict:
    routes: dict = {}
    for name, sub in module.named_modules():
        proc = getattr(sub, "processor", None)
        if proc is None or getattr(proc, "_unsloth_int8", False) is not True:
            continue
        from . import diffusion_int8_attention as _i8

        routes[name] = (
            int(_i8.card_floor(proc, device)),
            int(getattr(proc, "_unsloth_int8_sinks", 0) or 0),
        )
    return routes


@contextlib.contextmanager
def _patched(modules: tuple, device: Any = None):
    """Marks ``modules``' processors and wraps their ``dispatch_attention_fn`` for one split call, then restores both."""
    marks = []
    routes = _int8_routes(modules[0], device) if modules else {}
    for module in modules:
        for name, sub in module.named_modules():
            proc = getattr(sub, "processor", None)
            if proc is not None and type(proc).__name__ in SP_PROCESSORS:
                marks.append((proc, proc.__dict__.get("_parallel_config", _UNSET)))
                proc._parallel_config = _Mark(name, routes.get(name))
    swapped = []
    with _PATCH_LOCK:
        for mod in _dispatch_modules(modules):
            current = getattr(mod, "dispatch_attention_fn", None)
            if current is None or getattr(current, "_unsloth_sequence_parallel", False):
                continue
            wrapper = _wrap_dispatch(current)
            mod.dispatch_attention_fn = wrapper
            swapped.append((mod, current, wrapper))
    try:
        yield
    finally:
        with _PATCH_LOCK:
            for mod, current, wrapper in swapped:
                if getattr(mod, "dispatch_attention_fn", None) is wrapper:
                    mod.dispatch_attention_fn = current
        for proc, previous in marks:
            if previous is _UNSET:
                proc.__dict__.pop("_parallel_config", None)
            else:
                proc._parallel_config = previous


_UNSET = object()


def _param_index(fn: Any, name: Any) -> Optional[int]:
    if isinstance(name, int):
        return name
    try:
        params = [p for p in inspect.signature(fn).parameters.values() if p.name != "self"]
    except (TypeError, ValueError):
        return None
    for i, p in enumerate(params):
        if p.name == name and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            return i
    return None


def _split_input(fn: Any, args: tuple, kwargs: dict, name: str, dim: int, dims: Any, rank: int):
    """``(args, kwargs)`` with input ``name`` cut to this rank's tokens (unchanged when absent or of another rank)."""
    torch = _torch()
    if name in kwargs:
        value = kwargs[name]
        if torch.is_tensor(value) and (dims is None or value.dim() == dims):
            kwargs = {**kwargs, name: _chunk(value, dim, rank)}
        return args, kwargs
    index = _param_index(fn, name)
    if index is not None and index < len(args):
        value = args[index]
        if torch.is_tensor(value) and (dims is None or value.dim() == dims):
            args = (*args[:index], _chunk(value, dim, rank), *args[index + 1 :])
    return args, kwargs


def _install_hooks(module: Any, plan: tuple, rank: int, store: _Store, engaged: dict) -> list:
    handles = []
    subs = dict(module.named_modules())
    for key, kind, name, dim, dims in plan:
        if key == "":
            continue
        sub = subs.get(key)
        if sub is None:
            raise SequenceParallelError(f"{type(module).__name__} has no submodule {key}")
        if kind == "input":

            def pre(
                mod,
                args,
                kwargs,
                _n = name,
                _d = dim,
                _x = dims,
                _k = key,
            ):
                engaged[_k] = engaged.get(_k, 0) + 1
                return _split_input(type(mod).forward, args, kwargs, _n, _d, _x, rank)

            handles.append(sub.register_forward_pre_hook(pre, with_kwargs = True))
        elif kind == "output":

            def post(
                mod,
                args,
                output,
                _n = name,
                _d = dim,
                _x = dims,
                _k = key,
            ):
                engaged[(_k, _n)] = engaged.get((_k, _n), 0) + 1
                seq = list(output) if isinstance(output, (tuple, list)) else None
                if seq is None or not isinstance(_n, int) or _n >= len(seq):
                    raise SequenceParallelError(f"{_k} output {_n} is not in its output")
                value = seq[_n]
                if _x is None or value.dim() == _x:
                    seq[_n] = _chunk(value, _d, rank)
                return type(output)(seq)

            handles.append(sub.register_forward_hook(post))
        elif kind in ("gather_input", "gather_joint"):

            def gather_in(
                mod,
                args,
                kwargs,
                _n = name,
                _d = dim,
                _x = dims,
                _k = key,
                _j = kind == "gather_joint",
            ):
                torch = _torch()
                engaged[_k] = engaged.get(_k, 0) + 1
                index = _param_index(type(mod).forward, _n)
                if _n in kwargs:
                    value = kwargs[_n]
                elif index is not None and index < len(args):
                    value = args[index]
                else:
                    raise SequenceParallelError(f"{_k} has no input {_n}")
                if not torch.is_tensor(value) or (_x is not None and value.dim() != _x):
                    raise SequenceParallelError(f"{_k} input {_n} is not a {_x}-dim tensor")
                store.publish(rank, f"gather:{_k}", "in", (value.contiguous(),))
                (theirs,) = store.fetch(rank, f"gather:{_k}", "in")
                a, b = (value, theirs) if rank == 0 else (theirs, value)
                t0, t1 = getattr(getattr(_TLS, "ctx", None), "prefix", (0, 0)) if _j else (0, 0)
                if t0 or t1:
                    pieces = (a[:, :t0], b[:, :t1], a[:, t0:], b[:, t1:])
                    full = torch.cat(pieces, dim = _d)
                else:
                    full = torch.cat((a, b), dim = _d)
                if _n in kwargs:
                    return args, {**kwargs, _n: full}
                return (*args[:index], full, *args[index + 1 :]), kwargs

            handles.append(sub.register_forward_pre_hook(gather_in, with_kwargs = True))
        else:

            def gather(
                mod,
                args,
                output,
                _d = dim,
                _k = key,
            ):
                torch = _torch()
                engaged[_k] = engaged.get(_k, 0) + 1
                if not torch.is_tensor(output):
                    raise SequenceParallelError(f"{_k} output is not a tensor")
                store.publish(rank, f"gather:{_k}", "out", (output.contiguous(),))
                (theirs,) = store.fetch(rank, f"gather:{_k}", "out")
                pair = (output, theirs) if rank == 0 else (theirs, output)
                return torch.cat(pair, dim = _d)

            handles.append(sub.register_forward_hook(gather))
    return handles


@contextlib.contextmanager
def _zimage_rank(module: Any, ctx: _Rank, engaged: dict):
    """Cut each Z-Image token run to this card's half; the image run's halves become the swap's prefix."""
    stock = type(module)._prepare_sequence

    def _prepare_sequence(*args: Any, **kwargs: Any) -> Any:
        torch = _torch()
        feats, freqs, mask, seqlens, noise = stock(module, *args, **kwargs)
        if (
            mask is not None
            or noise is not None
            or not (torch.is_tensor(feats) and torch.is_tensor(freqs))
            or feats.dim() != 3
            or int(feats.shape[0]) != 1
            or tuple(freqs.shape[:2]) != tuple(feats.shape[:2])
        ):
            raise SequenceParallelError("a masked or batched Z-Image run cannot be split by tokens")
        runs = engaged.get("_prepare_sequence", 0)
        engaged["_prepare_sequence"] = runs + 1
        if runs == 0:
            ctx.prefix = _split_sizes(int(feats.shape[1]))
        return _chunk(feats, 1, ctx.rank), _chunk(freqs, 1, ctx.rank), None, seqlens, None

    module.__dict__["_prepare_sequence"] = _prepare_sequence
    try:
        yield
    finally:
        module.__dict__.pop("_prepare_sequence", None)


# Per-rank patches a class's split runs under, and the runs each must build (image and text).
SP_RANK_PATCHES: dict[str, tuple] = {
    "ZImageTransformer2DModel": (_zimage_rank, "_prepare_sequence", 2)
}


def _rank_patch(module: Any, ctx: _Rank, engaged: dict) -> Any:
    patch = SP_RANK_PATCHES.get(type(module).__name__)
    return patch[0](module, ctx, engaged) if patch is not None else contextlib.nullcontext()


def run(
    module: Any,
    replica: Any,
    submit: Callable[[Callable[[], Any]], Any],
    wait: Callable[[Any], Any],
    *,
    primary_forward: Callable[..., Any],
    args: tuple,
    kwargs: dict,
    replica_args: tuple,
    replica_kwargs: dict,
    devices: tuple,
) -> Any:
    """One call of ``module`` split over two cards: ``primary_forward(*args, **kwargs)`` on the caller's thread as
    rank 0, ``replica(*replica_args, **replica_kwargs)`` through ``submit`` as rank 1. Returns rank 0's output (the
    whole call's). Raises :class:`SequenceParallelError` (or the card's own error) when either rank fails."""
    plan = read_plan(type(module))
    if plan is None or read_plan(type(replica)) is None:
        raise SequenceParallelError("no checked plan")
    torch = _torch()
    store = _Store(tuple(devices))
    root = [p for p in plan if p[0] == ""]
    forward = type(module).forward

    def cut(a: tuple, k: dict, rank: int) -> tuple:
        for _key, _kind, name, dim, dims in root:
            a, k = _split_input(forward, a, k, name, dim, dims, rank)
        return a, k

    a0, k0 = cut(args, kwargs, 0)
    a1, k1 = cut(replica_args, replica_kwargs, 1)
    prefix = (0, 0)
    blocks = SP_JOINT_BLOCKS.get(type(module).__name__)
    joint = SP_JOINT_PREFIX.get(type(module).__name__)
    if joint is not None:
        index = _param_index(forward, joint)
        held = [
            k.get(joint, a[index] if index is not None and index < len(a) else None)
            for a, k in ((a0, k0), (a1, k1))
        ]
        if not all(torch.is_tensor(t) and t.dim() == 3 for t in held):
            raise SequenceParallelError(f"{joint} is not a [B, S, C] tensor")
        prefix = (int(held[0].shape[1]), int(held[1].shape[1]))
    middle = (0, 0)
    tail = SP_JOINT_TAIL.get(type(module).__name__)
    if tail is not None:

        def held_input(a: tuple, k: dict, key: str) -> Any:
            index = _param_index(forward, key)
            return k.get(key, a[index] if index is not None and index < len(a) else None)

        trailing = [held_input(a, k, tail[0]) for a, k in ((a0, k0), (a1, k1))]
        if any(t is not None for t in trailing):
            mid = [held_input(a, k, tail[1]) for a, k in ((a0, k0), (a1, k1))]
            if not all(torch.is_tensor(t) and t.dim() == 3 for t in (*trailing, *mid)):
                raise SequenceParallelError(f"{tail[0]} or {tail[1]} is not a [B, S, C] tensor")
            middle = (int(mid[0].shape[1]), int(mid[1].shape[1]))
    engaged: tuple = ({}, {})
    handles = []
    try:
        handles += _install_hooks(module, plan, 0, store, engaged[0])
        handles += _install_hooks(replica, plan, 1, store, engaged[1])
        with _patched((module, replica), devices[0]):
            replica_error: list = []

            def second() -> Any:
                try:
                    ctx = _Rank(store, 1, prefix, blocks, middle)
                    with _as_rank(ctx), _rank_patch(replica, ctx, engaged[1]):
                        return replica(*a1, **k1)
                except BaseException as exc:
                    replica_error.append(exc)
                    store.fail(f"{type(exc).__name__}: {exc}")
                    raise

            job = submit(second)
            try:
                ctx = _Rank(store, 0, prefix, blocks, middle)
                with _as_rank(ctx), _rank_patch(module, ctx, engaged[0]):
                    out = primary_forward(*a0, **k0)
            except BaseException as exc:
                store.fail(f"{type(exc).__name__}: {exc}")
                with contextlib.suppress(BaseException):
                    wait(job)
                if replica_error and isinstance(exc, SequenceParallelError):
                    # the primary only saw the replica's failure: keep its type (an OOM stays an OOM) as the cause
                    raise SequenceParallelError(
                        f"the replica card failed ({type(replica_error[0]).__name__})"
                    ) from replica_error[0]
                raise
            wait(job)
    except BaseException as exc:
        STATS["failures"] += 1
        STATS["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
        raise
    finally:
        for h in handles:
            h.remove()
    needed = {p[0] if p[1] != "output" else (p[0], p[2]) for p in plan if p[0] != ""}
    patch = SP_RANK_PATCHES.get(type(module).__name__)
    for rank in (0, 1):
        missing = sorted(map(str, needed - set(engaged[rank])))
        if patch is not None and engaged[rank].get(patch[1], 0) != patch[2]:
            missing.append(f"{patch[2]} {patch[1]} runs")
        if missing:
            STATS["failures"] += 1
            raise SequenceParallelError(f"rank {rank} never reached {', '.join(missing)}")
    skipped = SP_SWAP_CHECKED.get(type(module).__name__)
    if skipped is not None and any(middle):
        skipped = ()
    if skipped is not None:
        marked = {
            name
            for name, sub in module.named_modules()
            if type(getattr(sub, "processor", None)).__name__ in SP_PROCESSORS
            and not name.startswith(skipped)
        }
        for rank in (0, 1):
            unswapped = sorted(marked - store.seen[rank])
            if unswapped:
                STATS["failures"] += 1
                raise SequenceParallelError(
                    f"rank {rank} attended without the swap in {', '.join(unswapped[:3])}"
                )
    STATS["forwards"] += 1
    return out


def status() -> dict:
    return {"mode": mode(), **STATS}
