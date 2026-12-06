# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Two-card Ulysses sequence parallel (guidance-free); bit-exact only if GEMMs keep a row's bits at
any row count; swaps match by module and call kind, not call order; plan mismatch or error keeps
one card.
FLUX.2 runs one joint text + image sequence: each card holds half the text and half the image tokens,
and every self-attention rebuilds the one-card key order (all text, then all image tokens).
FLUX.3 first runs per-mode blocks (text alone, image alone: each card's half of one mode, no text prefix), then joint
blocks over text + image as FLUX.2."""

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
    # No diffusers plan (0.42): the same cut as FLUX.2 (its ids are [S, 4]), gated on the checked source instead.
    "Flux3Transformer2DModel": (
        ("", "input", "hidden_states", 1, 3),
        ("", "input", "encoder_hidden_states", 1, 3),
        ("", "input", "img_ids", 0, 2),
        ("", "input", "img_ids", 1, 3),
        ("", "input", "txt_ids", 0, 2),
        ("", "input", "txt_ids", 1, 3),
        ("proj_out", "gather_input", 0, 1, 3),
    ),
}
# Classes diffusers attaches no ``_cp_plan`` to: split only while the sources the plan relies on hash as checked (the
# root forward's per-mode then joint order, the joint block's text-first concat, the processor passing
# ``parallel_config``). Studio's own replacements of those forwards mirror the same stock sources.
SP_SOURCE_GATED = frozenset({"Flux3Transformer2DModel"})
# Attention processor classes whose self-attention call passes ``parallel_config`` (diffusers' context parallel
# hook point): the mark Studio sets there is how a call is told apart from cross-attention.
SP_PROCESSORS = frozenset(
    {
        "WanAttnProcessor",
        "Flux2AttnProcessor",
        "Flux2ParallelSelfAttnProcessor",
        "Flux3AttnProcessor",
        # Studio's FLUX.3 processors run the stock call whenever ``_parallel_config`` is set (diffusion_flux3_qk_rope,
        # diffusion_flux3_attn); the INT8 kernel the strided one would pick is chosen in ``_ulysses`` instead.
        "UnslothFlux3QkProcessor",
        "UnslothFlux3StridedAttnProcessor",
    }
)
# Joint-sequence denoisers: the root input whose tokens lead every self-attention's sequence. Each card holds its
# half of them in front of its half of the image tokens; the swap puts them back in one-card order.
SP_JOINT_PREFIX: dict[str, str] = {
    "Flux2Transformer2DModel": "encoder_hidden_states",
    "Flux3Transformer2DModel": "encoder_hidden_states",
}
# Classes where only some attention modules see the joint sequence (the qualified-name prefix of those); the rest
# attend within one token mode, whose one-card order is rank 0's tokens then rank 1's. Absent: every call is joint.
SP_JOINT_BLOCKS: dict[str, str] = {"Flux3Transformer2DModel": "single_transformer_blocks."}
# Classes whose every marked self-attention a split call must swap exactly as marked (a Studio fast path that attended
# without the swap would have seen half the tokens): the name prefixes a plain text-to-image call never runs.
SP_SWAP_CHECKED: dict[str, tuple] = {"Flux3Transformer2DModel": ("mode_blocks.image_cond.",)}
# Root inputs a joint call must leave unset: reference-image KV caching changes what each attention sees.
SP_UNSPLIT_INPUTS: dict[str, tuple] = {
    "Flux2Transformer2DModel": (
        "kv_cache",
        "kv_cache_mode",
        "num_ref_tokens",
        "joint_attention_kwargs",
    ),
    # Reference images (edits) and precomputed conditioning states are not split yet; a LoRA scale stays one-card.
    "Flux3Transformer2DModel": (
        "image_cond_hidden_states",
        "image_cond_ids",
        "attention_kwargs",
        "unsloth_cond",
        "unsloth_prefix",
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


def _torch():
    import torch
    return torch


class _Mark:
    """Set as ``processor._parallel_config`` during a split call: names the attention module, so the two cards'
    swaps pair by module (diffusers passes it only on a self-attention call). ``int8``: (token floor, sink mode) of
    the primary's INT8 attention kernel for this module, or None."""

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
    """The diffusers function behind a Studio replacement of ``cls``'s forward (diffusion_cond_blocks)."""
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


_SOURCE_CHECKS: dict[str, Callable[[type], bool]] = {
    "Flux3Transformer2DModel": _flux3_sources_checked
}


def _sources_checked(cls: type) -> bool:
    key = (cls, cls.__dict__.get("forward"))
    hit = _SOURCE_CHECKED.get(key)
    if hit is None:
        try:
            hit = bool(_SOURCE_CHECKS[cls.__name__](cls))
        except Exception:  # noqa: BLE001 - an unreadable source: no split
            hit = False
        _SOURCE_CHECKED[key] = hit
    return hit


def read_plan(cls: Any) -> Optional[tuple]:
    """The checked plan for ``cls`` when its diffusers ``_cp_plan`` matches ``SP_PLANS`` (or, for
    :data:`SP_SOURCE_GATED` classes, its diffusers sources hash as checked), else None."""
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
        prefix = SP_JOINT_PREFIX.get(type(module).__name__)
        if prefix is not None:
            text = (kwargs or {}).get(prefix)
            return int(latent.shape[1]) + (int(text.shape[1]) if text is not None else 0)
        patch = tuple(int(p) for p in module.config.patch_size)
        f, h, w = (int(s) for s in latent.shape[-3:])
        return (f // patch[0]) * (h // patch[1]) * (w // patch[2])
    except Exception:  # noqa: BLE001
        return None


def call_refusal(module: Any, kwargs: dict) -> Optional[str]:
    """Why this call's inputs are not split, or None. Joint calls need both token counts even (each card holds the
    same number of text and of image tokens, so neither waits on the other) and no reference-image KV cache."""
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
    prefix = SP_JOINT_PREFIX.get(name)
    if prefix is None:
        return None
    for key in ("hidden_states", prefix):
        value = kwargs.get(key)
        if not torch.is_tensor(value) or value.dim() != 3:
            return f"{key} is not a [B, S, C] tensor"
        if int(value.shape[1]) % 2:
            return f"odd {key} token count ({int(value.shape[1])})"
    return None


# FLUX.3's text step pads a prompt to a multiple of this many tokens (diffusers' default ``pad_multiple``), not to
# ``max_sequence_length``: a default prompt is one window.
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
    """(image tokens, text tokens) of a ``width`` x ``height`` default render of ``pipe``, for joint-sequence denoisers
    only (FLUX.2 / FLUX.3: 2 x 2 latent patches; FLUX.2 pads the prompt to the pipeline's ``max_sequence_length``,
    FLUX.3 to one text window). None when unreadable."""
    try:
        name = type(getattr(pipe, "transformer", None)).__name__
        if name not in SP_JOINT_PREFIX:
            return None
        side = int(pipe.vae_scale_factor) * 2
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
SP_SAME_CARD = frozenset({"Flux2Transformer2DModel", "Flux3Transformer2DModel"})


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
        # attention names each rank swapped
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
    """``prefix``: (rank 0's, rank 1's) joint-prefix tokens at the front of every joint self-attention sequence.
    ``joint``: the qualified-name prefix of the joint attention modules (None: every module is joint); the others
    attend within one token mode and take no prefix."""

    __slots__ = ("store", "rank", "prefix", "joint")

    def __init__(
        self,
        store: _Store,
        rank: int,
        prefix: tuple = (0, 0),
        joint: Optional[str] = None,
    ):
        self.store = store
        self.rank = rank
        self.prefix = (int(prefix[0]), int(prefix[1]))
        self.joint = joint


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
    """Self-attention over both cards' tokens for half of the heads; returns this card's tokens, every head. ``int8``
    (token floor, sink mode): a call of at least the floor's tokens in all runs the INT8 kernel the primary's strided
    processor would have run on one card, on both cards alike."""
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
    t0, t1 = ctx.prefix if ctx.joint is None or name.startswith(ctx.joint) else (0, 0)
    sizes = (int(q.shape[1]), int(pq.shape[1])) if r == 0 else (int(pq.shape[1]), int(q.shape[1]))
    if sizes[0] < t0 or sizes[1] < t1:
        raise SequenceParallelError(f"{name}: {sizes} tokens hold no ({t0}, {t1}) prefix")

    def join(mine: Any, theirs: Any) -> Any:
        a, b = (mine, theirs) if r == 0 else (theirs, mine)
        if not (t0 or t1):
            return torch.cat((a, b), dim = 1)
        # one-card order: rank 0's prefix, rank 1's prefix, then rank 0's and rank 1's remaining tokens
        return torch.cat((a[:, :t0], b[:, :t1], a[:, t0:], b[:, t1:]), dim = 1)

    full = (join(q[:, :, own], pq), join(k[:, :, own], pk), join(v[:, :, own], pv))
    rest = tuple(args[3:]) if len(args) > 3 else ()
    kw = {key: val for key, val in kwargs.items() if key not in ("query", "key", "value")}
    if int8 is not None and int(full[0].shape[1]) >= int(int8[0]):
        from . import diffusion_int8_attention as _i8
        out = _i8.int8_attention_call(*full, int8[1]) if int8[1] else _i8.int8_attention_call(*full)
    else:
        out = inner(*full, *rest, **kw)
    if not (t0 or t1):
        pieces = (out[:, : sizes[0]], out[:, sizes[0] :])
    else:
        text, img0 = t0 + t1, sizes[0] - t0
        pieces = (
            torch.cat((out[:, :t0], out[:, text : text + img0]), dim = 1),
            torch.cat((out[:, t0:text], out[:, text + img0 :]), dim = 1),
        )
    mine_tok, their_tok = pieces if r == 0 else pieces[::-1]
    ctx.store.publish(r, name, "out", (their_tok.contiguous(),))
    (theirs,) = ctx.store.fetch(r, name, "out")
    return torch.cat((mine_tok, theirs) if r == 0 else (theirs, mine_tok), dim = 2)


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
    """{attention module name: (token floor, sink mode)} of the processors that run the INT8 kernel on ``device``
    (the primary card: one card would have run every head there)."""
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
    """Marks every split-capable processor of ``modules`` and wraps its module's ``dispatch_attention_fn`` for the
    duration of one split call; both are put back after it. ``device``: the first module's card, whose INT8 attention
    routes both modules' marks carry."""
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
        elif kind == "gather_input":

            def gather_in(
                mod,
                args,
                kwargs,
                _n = name,
                _d = dim,
                _x = dims,
                _k = key,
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
                full = torch.cat((value, theirs) if rank == 0 else (theirs, value), dim = _d)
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
    engaged: tuple = ({}, {})
    handles = []
    try:
        handles += _install_hooks(module, plan, 0, store, engaged[0])
        handles += _install_hooks(replica, plan, 1, store, engaged[1])
        with _patched((module, replica), devices[0]):
            replica_error: list = []

            def second() -> Any:
                try:
                    with _as_rank(_Rank(store, 1, prefix, blocks)):
                        return replica(*a1, **k1)
                except BaseException as exc:
                    replica_error.append(exc)
                    store.fail(f"{type(exc).__name__}: {exc}")
                    raise

            job = submit(second)
            try:
                with _as_rank(_Rank(store, 0, prefix, blocks)):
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
    for rank in (0, 1):
        missing = sorted(map(str, needed - set(engaged[rank])))
        if missing:
            STATS["failures"] += 1
            raise SequenceParallelError(f"rank {rank} never reached {', '.join(missing)}")
    skipped = SP_SWAP_CHECKED.get(type(module).__name__)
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
