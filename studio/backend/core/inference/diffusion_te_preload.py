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
        frames.remove(frame)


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

    def record(
        _m: Any,
        _a: Any,
        output: Any,
        fmt: dict = fmt,
    ) -> None:
        fmt["tuple_len"] = len(output) if isinstance(output, tuple) else None
        fmt["seen"] = True

    stack[depth - 1].register_forward_hook(record)
    for i in range(depth, layers):
        stack[i] = _make_passthrough(stack[i], fmt)
    tail = "|".join(str(i) for i in range(depth, layers))
    pattern = rf"(^|\.){re.escape(name)}\.(?:{tail})\."
    ignore = set(getattr(model, "_keys_to_ignore_on_load_unexpected", None) or ())
    ignore.add(pattern)
    model._keys_to_ignore_on_load_unexpected = list(ignore)
    entry = {"layers": layers, "kept_layers": depth, "skipped_layers": layers - depth}
    setattr(model, PRELOAD_ATTR, entry)
    return entry


def _skip_head(model: Any, family: str) -> bool:
    from .diffusion_text_encoder_trim import is_trimmed, trim_text_encoder

    if is_trimmed(model) or getattr(model, "lm_head", None) is None:
        return False
    if trim_text_encoder(model).get("lm_head") != "dropped":
        return False
    ignore = set(getattr(model, "_keys_to_ignore_on_load_unexpected", None) or ())
    ignore.add(r"(^|\.)lm_head\.weight$")
    model._keys_to_ignore_on_load_unexpected = list(ignore)
    setattr(model, PRELOAD_ATTR, {**(getattr(model, PRELOAD_ATTR, None) or {}), "lm_head": True})
    return True


def _on_build(model: Any) -> None:
    frame = _active()
    family = (frame or {}).get("family")
    if not family or not preload_enabled():
        return
    entry = FAMILY_TE_READ_DEPTH.get(str(family).strip().lower(), {}).get("text_encoder")
    if entry is not None:
        _skip_tail(model, *entry)
    head_class = FAMILY_TE_HEAD_CLASS.get(str(family).strip().lower())
    if head_class is not None and type(model).__name__ == head_class:
        _skip_head(model, family)


def _install() -> bool:
    """Wrap ``PreTrainedModel.post_init`` once: inside a scope a matching model is trimmed right before its own
    post_init, so the parent's post_init collects the ignore patterns and every load sees the trimmed structure.
    Outside a scope it is the original method."""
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
        PreTrainedModel.post_init = post_init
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


def default_reloader(encoder: Any) -> Any:
    """Whole reload of a ``from_pretrained`` encoder from where it was read (a local snapshot folder)."""
    path = getattr(getattr(encoder, "config", None), "_name_or_path", None) or getattr(
        encoder, "name_or_path", None
    )
    if not path or not os.path.isdir(str(path)):
        return None
    cls, dtype = type(encoder), getattr(encoder, "dtype", None)

    def reload() -> Any:
        from .diffusion_te_vision import drop_vision_tower, has_vision_tower, vision_tower_skipped

        drop = not has_vision_tower(encoder)
        with suspended(), vision_tower_skipped(drop):
            full = cls.from_pretrained(str(path), dtype = dtype)
        if drop:
            drop_vision_tower(full)
        return full.eval()

    return reload


def restore_full(
    pipe: Any,
    attr: str,
    logger: Any = None,
    reason: str = "",
) -> bool:
    """Swap ``pipe.<attr>`` for a whole reload of it. Raises when it cannot: a short encoder never encodes."""
    encoder = getattr(pipe, attr, None)
    reload = getattr(encoder, RELOAD_ATTR, None) or default_reloader(encoder)
    if reload is None:
        raise RuntimeError(
            f"{attr} was built without its dead tail and cannot be reloaded whole ({reason}); "
            f"set {PRELOAD_ENV}=0"
        )
    with suspended():
        full = reload()
    if full is None:
        raise RuntimeError(
            f"{attr}: the whole reload returned nothing ({reason}); set {PRELOAD_ENV}=0"
        )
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
    "tail_checkpoint_names",
    "preloaded",
    "restore_full",
]
