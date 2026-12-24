# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Builds a text encoder without its dead tail, so ``from_pretrained`` (or the hosted INT8 / FP8 reader) never reads
the decoder layers after the deepest hidden state the pipeline reads, nor an untied ``lm_head`` it never calls.

The end state is the one ``diffusion_te_truncate`` reaches after a full load (same slot count, the same weightless
pass-through class in the dead slots, the final norm kept), only reached before the bytes are read: inside
``tail_skipped`` a matching encoder builds its tail slots as pass-throughs (on the meta device under
``from_pretrained``), so their checkpoint tensors are unexpected keys and are skipped, never materialised.

``FAMILY_TE_READ_DEPTH`` says how deep each family reads; the post-load dead-tail probe still runs on the result and
must agree. Any disagreement, or a probe that cannot run, reloads that encoder whole (``restore_full``), so outputs
stay bit-identical to a full load. ``UNSLOTH_DIFFUSION_TE_PRELOAD_TAIL=0`` (or the truncation kill switch
``UNSLOTH_DIFFUSION_TE_TRUNCATE=0``) loads every encoder whole as before."""

from __future__ import annotations

import os
import re
import threading
from contextlib import contextmanager
from typing import Any, Iterable, Iterator, Optional

PRELOAD_ENV = "UNSLOTH_DIFFUSION_TE_PRELOAD_TAIL"
PRELOAD_ATTR = "_unsloth_te_preload_tail"
RELOAD_ATTR = "_unsloth_te_full_reload"

# family -> {pipeline component: (decoder layers in the release, deepest hidden_states index the pipeline reads)}.
# hidden_states[d] is the output of decoder layer d - 1, so layers d .. L - 1 only feed states nobody reads. The final
# norm stays (it only ever follows the last slot, whose input is the read state). Probe-verified after every load.
FAMILY_TE_READ_DEPTH: dict[str, dict[str, tuple[int, int]]] = {
    # Mistral-Small-3.2-24B (40 layers): the pipeline stacks hidden_states[10, 20, 30].
    "flux.2-dev": {"text_encoder": (40, 30)},
    # Qwen3-4B (36 layers): hidden_states[9, 18, 27].
    "flux.2-klein": {"text_encoder": (36, 27)},
    # Qwen3-VL-4B (36 layers): hidden_states[4, 8, ..., 32].
    "flux.3-klein": {"text_encoder": (36, 32)},
    "flux.3-klein-base": {"text_encoder": (36, 32)},
    # Qwen3-4B (36 layers): hidden_states[-2], the output of layer 34.
    "z-image": {"text_encoder": (36, 35)},
}

# family -> the text_encoder class whose untied lm_head is built as a weightless stand-in (the head
# diffusion_text_encoder_trim drops after a full load). By class, so another encoder of the same pipeline keeps its head.
FAMILY_TE_HEAD_CLASS: dict[str, str] = {
    "flux.2-dev": "Mistral3ForConditionalGeneration",
    "qwen-image-2.1": "Qwen3VLForConditionalGeneration",
    "qwen-image": "Qwen2_5_VLForConditionalGeneration",
    "qwen-image-edit": "Qwen2_5_VLForConditionalGeneration",
    "qwen-image-layered": "Qwen2_5_VLForConditionalGeneration",
    "hunyuanimage-2.1": "Qwen2_5_VLForConditionalGeneration",
}

# Module-path tokens of towers that are not the language stack (shared with diffusion_te_truncate).
_NON_LANGUAGE_TOKENS = ("visual", "vision", "audio", "image_encoder", "patch_embed")
_LAYER_KEY = re.compile(r"^(?P<stack>(?:[\w]+\.)*?layers)\.(?P<index>\d+)\.")

_local = threading.local()
_PATCH_LOCK = threading.Lock()
_PATCHED: list = []


def preload_enabled() -> bool:
    from .diffusion_te_truncate import truncate_enabled
    off = (os.environ.get(PRELOAD_ENV) or "").strip().lower() in ("0", "false", "no", "off")
    return truncate_enabled() and not off


def family_read_depth(
    family: Optional[str], component: str = "text_encoder"
) -> Optional[tuple[int, int]]:
    entry = FAMILY_TE_READ_DEPTH.get((family or "").strip().lower(), {}).get(component)
    return entry if preload_enabled() else None


def _active() -> Optional[dict]:
    frames = getattr(_local, "frames", None)
    return frames[-1] if frames else None


@contextmanager
def tail_skipped(family: Optional[str] = None) -> Iterator[dict]:
    """Inside, an encoder built on this thread that matches ``family``'s entry gets its dead tail as pass-throughs and
    (for a family that trims it) no untied ``lm_head``. ``bind_family`` may name the family later in the scope. Per
    thread, so a concurrent chat-model load is never touched."""
    frame = {"family": family}
    frames = getattr(_local, "frames", None)
    if frames is None:
        frames = _local.frames = []
    frames.append(frame)
    try:
        _install()
        yield frame
    finally:
        for i in range(len(frames) - 1, -1, -1):
            if frames[i] is frame:
                del frames[i]
                break


def scoped_load(fn: Any) -> Any:
    """Decorator: the whole load runs inside one ``tail_skipped`` scope; the load names its family with
    ``bind_family`` once it knows it, so no encoder is touched before that."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with tail_skipped(None):
            return fn(*args, **kwargs)

    return wrapper


def bind_family(family: Optional[str]) -> None:
    frame = _active()
    if frame is not None:
        frame["family"] = family


@contextmanager
def direct_build(tail: bool) -> Iterator[None]:
    """A direct ``encoder_cls(config)`` build (the hosted INT8 / FP8 reader) whose checkpoint already lacks the tail:
    skip the tail slots only when ``tail``. Outside it (and outside ``from_pretrained``) a build is always whole, so a
    caller that fits a full checkpoint to the module (ComfyUI files, cast-cache source names) never sees a short one."""
    frame = _active()
    if frame is None:
        yield
        return
    saved = frame.get("direct")
    frame["direct"] = bool(tail)
    try:
        yield
    finally:
        frame["direct"] = saved


@contextmanager
def suspended() -> Iterator[None]:
    """A full load inside a scope (the restore path)."""
    frames = getattr(_local, "frames", None)
    saved = list(frames or [])
    if frames:
        frames.clear()
    try:
        yield
    finally:
        if saved:
            _local.frames.extend(saved)


def _is_vision_config(config: Any) -> bool:
    kind = str(getattr(config, "model_type", "") or "").lower()
    return any(token in kind for token in ("vision", "pixtral", "visual", "siglip", "clip_vision"))


def _skip_tail(model: Any, layers: int, depth: int) -> Optional[dict]:
    from .diffusion_te_truncate import _find_stack, _make_passthrough, is_passthrough

    config = getattr(model, "config", None)
    if config is None or _is_vision_config(config):
        return None
    if int(getattr(config, "num_hidden_layers", -1) or -1) != layers:
        return None
    found = _find_stack(model)
    if found is None:
        return None
    name, stack = found
    if len(stack) != layers or any(is_passthrough(m) for m in stack) or not 0 < depth < layers:
        return None
    # The dead slots learn the layer output format (tensor or tuple) from the last live layer, which always runs first.
    fmt: dict = {"tuple_len": None, "seen": False}
    replacements = [_make_passthrough(stack[i], fmt) for i in range(depth, layers)]
    handle: list = []

    def record(
        _m: Any,
        _a: Any,
        output: Any,
        fmt: dict = fmt,
    ) -> None:
        fmt["tuple_len"] = len(output) if isinstance(output, tuple) else None
        fmt["seen"] = True
        # The format never changes, so one call is enough.
        while handle:
            handle.pop().remove()

    tail = "|".join(str(i) for i in range(depth, layers))
    pattern = rf"(^|\.){re.escape(name)}\.(?:{tail})\."
    handle.append(stack[depth - 1].register_forward_hook(record))
    for i, slot in zip(range(depth, layers), replacements):
        stack[i] = slot
    _add_ignore(model, pattern)
    entry = {
        "layers": layers,
        "kept_layers": depth,
        "skipped_layers": layers - depth,
        "ignore": pattern,
    }
    setattr(model, PRELOAD_ATTR, entry)
    return entry


def _add_ignore(model: Any, *patterns: str) -> None:
    # Sorted: the encoder fingerprint (diffusion_te_truncate_cache) digests this list.
    ignore = set(getattr(model, "_keys_to_ignore_on_load_unexpected", None) or ())
    ignore.update(patterns)
    model._keys_to_ignore_on_load_unexpected = sorted(ignore)


def _skip_head(model: Any, family: str) -> bool:
    from .diffusion_text_encoder_trim import is_trimmed, trim_text_encoder

    if is_trimmed(model) or getattr(model, "lm_head", None) is None:
        return False
    if trim_text_encoder(model).get("lm_head") != "dropped":
        return False
    _add_ignore(model, r"(^|\.)lm_head\.weight$")
    setattr(model, PRELOAD_ATTR, {**(getattr(model, PRELOAD_ATTR, None) or {}), "lm_head": True})
    return True


def _on_build(model: Any) -> None:
    frame = _active()
    family = (frame or {}).get("family")
    if not family or not preload_enabled():
        return
    # Only builds whose weights skip the tail too: a from_pretrained load, or a direct build of a checkpoint that
    # already dropped it (direct_build). A direct build elsewhere fits a full checkpoint and stays whole.
    in_load = frame.get("loads", 0) > 0
    if not in_load and not frame.get("direct"):
        return
    entry = FAMILY_TE_READ_DEPTH.get(str(family).strip().lower(), {}).get("text_encoder")
    if entry is not None:
        _skip_tail(model, *entry)
        # transformers 4.x reads the ignore list of the top-level model only: lift the inner stack's pattern.
        lifted = [
            e["ignore"]
            for m in model.modules()
            if m is not model
            for e in (getattr(m, PRELOAD_ATTR, None),)
            if isinstance(e, dict) and e.get("ignore")
        ]
        if lifted:
            _add_ignore(model, *lifted)
    head_class = FAMILY_TE_HEAD_CLASS.get(str(family).strip().lower())
    if in_load and head_class is not None and type(model).__name__ == head_class:
        _skip_head(model, family)


def _replay(cls: Any, raw: Any, args: tuple, kwargs: dict, model: Any) -> Any:
    """The same ``from_pretrained`` call (path, subfolder, dtype, device map, token ...) without the tail skip."""
    from .diffusion_te_vision import _skipping, drop_vision_tower, vision_tower_skipped

    # The caller's skip scope is still open here (its drop_vision_tower runs after this returns).
    drop = _skipping()
    kwargs = {k: v for k, v in kwargs.items() if k != "output_loading_info"}

    def reload() -> Any:
        with suspended(), vision_tower_skipped(drop):
            full = raw(cls, *args, **kwargs)
        if drop:
            drop_vision_tower(full)
        return full.eval()

    return reload


def _install() -> bool:
    """Wrap ``PreTrainedModel.post_init`` and ``from_pretrained`` once: inside a scope a matching model built by
    ``from_pretrained`` is trimmed right before its own post_init, so the load skips its tail keys, and the loaded
    model carries a whole-reload replay of the call. Outside a scope both are the original methods."""
    try:
        from transformers import PreTrainedModel
    except Exception:  # noqa: BLE001 - no transformers: nothing to build
        return False
    with _PATCH_LOCK:
        if _PATCHED:
            return True
        original = PreTrainedModel.post_init

        def post_init(self: Any, *args: Any, **kwargs: Any) -> Any:
            if _active() is not None:
                try:
                    _on_build(self)
                except Exception:  # noqa: BLE001 - a model this cannot read is built whole
                    pass
            return original(self, *args, **kwargs)

        post_init.__wrapped__ = original  # type: ignore[attr-defined]
        raw = PreTrainedModel.__dict__["from_pretrained"].__func__

        def from_pretrained(cls: Any, *args: Any, **kwargs: Any) -> Any:
            frame = _active()
            if frame is None:
                return raw(cls, *args, **kwargs)
            frame["loads"] = frame.get("loads", 0) + 1
            try:
                out = raw(cls, *args, **kwargs)
            finally:
                frame["loads"] -= 1
            model = out[0] if isinstance(out, tuple) else out
            if (
                frame.get("loads", 0) == 0
                and preloaded(model) is not None
                and getattr(model, RELOAD_ATTR, None) is None
            ):
                setattr(model, RELOAD_ATTR, _replay(cls, raw, args, kwargs, model))
            return out

        from_pretrained.__wrapped__ = raw  # type: ignore[attr-defined]
        PreTrainedModel.post_init = post_init
        PreTrainedModel.from_pretrained = classmethod(from_pretrained)
        _PATCHED.append(original)
    return True


def tail_checkpoint_names(
    names: Iterable[str],
    family: Optional[str],
    component: str = "text_encoder",
) -> set:
    """Tensor names of the dead tail in a single-file checkpoint (the hosted INT8 / FP8 encoders): the stack whose
    deepest index is the release's last layer, indices from the read depth on. Empty outside a scope or on any
    mismatch, so the strict load then fails loudly instead of loading a short stack."""
    frame = _active()
    if frame is None:
        return set()
    entry = family_read_depth(family or frame.get("family"), component)
    if entry is None:
        return set()
    layers, depth = entry
    stacks: dict[str, dict[int, list]] = {}
    for name in names:
        match = _LAYER_KEY.match(name)
        if match is None or any(t in match.group("stack").lower() for t in _NON_LANGUAGE_TOKENS):
            continue
        stacks.setdefault(match.group("stack"), {}).setdefault(
            int(match.group("index")), []
        ).append(name)
    candidates = [s for s, idx in stacks.items() if max(idx) + 1 == layers and len(idx) == layers]
    if len(candidates) != 1:
        return set()
    by_index = stacks[candidates[0]]
    return {name for i in range(depth, layers) for name in by_index[i]}


def built_short(module: Any) -> bool:
    """Whether a scope built ``module`` (or a submodule) without its dead tail or its untied ``lm_head``."""
    import torch

    if not isinstance(module, torch.nn.Module):
        return False
    return any(getattr(m, PRELOAD_ATTR, None) for m in module.modules())


def preloaded(encoder: Any) -> Optional[dict]:
    """The tail-skip entry of an encoder built in a scope (on it or its language model), else None."""
    import torch

    if not isinstance(encoder, torch.nn.Module):
        return None
    for module in encoder.modules():
        entry = getattr(module, PRELOAD_ATTR, None)
        if entry and entry.get("kept_layers") is not None:
            return entry
    return None


def _redo_post_load(encoder: Any, full: Any) -> None:
    """Re-apply what the load did to ``encoder`` after ``from_pretrained`` returned: the per-op upcast of a
    manual-cast load (FLUX.3 fp16 / fp32) and the lm_head trim, so the reload computes exactly as the original."""
    import torch

    from .diffusion_manual_cast import apply_manual_cast_, manual_cast_info
    from .diffusion_text_encoder_trim import is_trimmed, trim_text_encoder

    info = manual_cast_info(encoder) if manual_cast_info(full) is None else None
    if info is not None:
        compute = getattr(torch, str(info.get("compute_dtype", "")).replace("torch.", ""), None)
        if not isinstance(compute, torch.dtype):
            raise RuntimeError(
                f"cannot re-apply the manual cast {info!r} to the whole reload; set {PRELOAD_ENV}=0"
            )
        apply_manual_cast_(full, compute)
    if is_trimmed(encoder) and not is_trimmed(full):
        trim_text_encoder(full)


def restore_full(
    pipe: Any,
    attr: str,
    logger: Any = None,
    reason: str = "",
) -> bool:
    """Swap ``pipe.<attr>`` for a whole reload of it. Raises when it cannot: a short encoder never encodes."""
    encoder = getattr(pipe, attr, None)
    reload = getattr(encoder, RELOAD_ATTR, None)
    if reload is None:
        raise RuntimeError(
            f"{attr} was built without its dead tail and cannot be reloaded whole ({reason}); "
            f"set {PRELOAD_ENV}=0"
        )
    try:
        from .diffusion_small_host import engaged_on
        prepared = attr in ((engaged_on(pipe) or {}).get("components") or {})
    except Exception:  # noqa: BLE001
        prepared = False
    if prepared:
        # The small-host route already cast / mapped this encoder; a plain reload would bypass it.
        raise RuntimeError(
            f"{attr} was built without its dead tail and the small-host route already prepared it ({reason}); "
            f"set {PRELOAD_ENV}=0"
        )
    with suspended():
        full = reload()
    if full is None:
        raise RuntimeError(
            f"{attr}: the whole reload returned nothing ({reason}); set {PRELOAD_ENV}=0"
        )
    _redo_post_load(encoder, full)
    setattr(pipe, attr, full)
    if logger is not None:
        logger.warning(
            "diffusion.text_encoder: %s reloaded whole: the dead-tail probe disagreed with the load-time skip (%s)",
            attr,
            reason,
        )
    return True


__all__ = [
    "PRELOAD_ENV",
    "FAMILY_TE_READ_DEPTH",
    "preload_enabled",
    "family_read_depth",
    "tail_skipped",
    "bind_family",
    "scoped_load",
    "suspended",
    "direct_build",
    "tail_checkpoint_names",
    "preloaded",
    "built_short",
    "restore_full",
]
