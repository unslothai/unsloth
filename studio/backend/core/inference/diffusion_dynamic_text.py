# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import os
import threading
from typing import Any, Optional

SLICE_IDENTITY_ENV = "UNSLOTH_DIFFUSION_SLICE_IDENTITY_FIX"
_SLICE_LOCK = threading.Lock()
_SLICE_STATE: dict[str, Any] = {}


def _hooked_args(tail: str) -> tuple[str, ...]:
    return tuple(root + tail + "$" for root in (r".*\['args'\]", r".*\['___stack\d+'\]\[0\]"))


# segments[0][0] stays static: a symbol there trips torchao CantSplit.
_QWEN_IMAGE_21_SOURCES: tuple[str, ...] = (
    "L['hidden_states']",
    "L['rotary_emb']",
    "L['target_token_mask']",
    "L['key_valid']",
    "L['attention_mask']",
    "L['layer_cache'].k",
    "L['layer_cache'].v",
    "L['cache_write_slice'].stop",
    "L['segments'][0][1]",
    r".*\['(hidden_states|rotary_emb|target_token_mask|key_valid|attention_mask)'\]$",
    r".*\['layer_cache'\]\.[kv]$",
    r".*\['cache_write_slice'\]\.stop$",
    r".*\['segments'\]\[\d+\]\[1\]$",
    r".*\['segments'\]\[[1-9]\d*\]\[0\]$",
)

# Suffix regexes cover FBCache hook paths, also after a graph break.
_QWEN_IMAGE_SOURCES: tuple[str, ...] = (
    "L['encoder_hidden_states']",
    "L['encoder_hidden_states_mask']",
    "L['image_rotary_emb'][1]",
    r".*\['encoder_hidden_states'\]$",
    r".*\['encoder_hidden_states_mask'\]$",
    r".*\['image_rotary_emb'\]\[1\]$",
)

_MINIMAX_H3_SOURCES: tuple[str, ...] = (
    "L['hidden_states']",
    "L['adaln_indices']",
    "L['rotary_emb'][0]",
    "L['rotary_emb'][1]",
    "L['temb']",
    *_hooked_args(r"\[[02]\]"),
    *_hooked_args(r"\[3\]\[[01]\]"),
    *_hooked_args(r"\[1\]"),
)

_FLUX3_SOURCES: tuple[str, ...] = (
    "L['hidden_states']",
    "L['temb_mod']",
    "L['encoder_hidden_states']",
    "L['temb_mod_context']",
    "L['image_rotary_emb'][0]",
    "L['image_rotary_emb'][1]",
    r".*\['(hidden_states|temb_mod|encoder_hidden_states|temb_mod_context)'\]$",
    r".*\['image_rotary_emb'\]\[[01]\]$",
    *_hooked_args(r"\[[01]\]"),
    *_hooked_args(r"\[2\]\[[01]\]"),
)

_FLUX1_SOURCES: tuple[str, ...] = (
    "L['hidden_states']",
    "L['encoder_hidden_states']",
    "L['image_rotary_emb'][0]",
    "L['image_rotary_emb'][1]",
    r".*\['hidden_states'\]$",
    r".*\['encoder_hidden_states'\]$",
    r".*\['image_rotary_emb'\]\[[01]\]$",
)

# The caption is padded to a multiple of 32, so length follows the prompt.
_ZIMAGE_SOURCES: tuple[str, ...] = (
    "L['x']",
    "L['attn_mask']",
    "L['freqs_cis']",
    *_hooked_args(r"\[[0-2]\]"),
)

_COSMOS3_SOURCES: tuple[str, ...] = (
    "L['und_seq']",
    "L['rotary_emb'][0]",
    "L['rotary_emb'][1]",
)

_MOSS_IMAGE_SOURCES: tuple[str, ...] = (
    "L['x']",
    "L['rope'][0]",
    "L['rope'][1]",
    *_hooked_args(r"\[0\]"),
    *_hooked_args(r"\[1\]\[[01]\]"),
)
_IDEOGRAM46_SOURCES: tuple[str, ...] = (
    "L['hidden_states']",
    "L['attention_mask']",
    "L['image_rotary_emb'][0]",
    "L['image_rotary_emb'][1]",
    r".*\['(hidden_states|attention_mask)'\]$",
    r".*\['image_rotary_emb'\]\[[01]\]$",
    *_hooked_args(r"\[[01]\]"),
    *_hooked_args(r"\[2\]\[[01]\]"),
)
# Tuple: prompt-length dynamo sources; FIXED_LENGTH: padded, so no new shapes.
FIXED_LENGTH = "fixed"
PROMPT_LENGTH_POLICY: dict[str, Any] = {
    "FluxTransformer2DModel": _FLUX1_SOURCES,
    "Flux2Transformer2DModel": FIXED_LENGTH,
    "Flux3Transformer2DModel": _FLUX3_SOURCES,
    "QwenImageTransformer2DModel": _QWEN_IMAGE_SOURCES,
    "QwenImage21Transformer2DModel": _QWEN_IMAGE_21_SOURCES,
    "ZImageTransformer2DModel": _ZIMAGE_SOURCES,
    "Krea2Transformer2DModel": FIXED_LENGTH,
    "ChromaTransformer2DModel": FIXED_LENGTH,
    "CosmosTransformer3DModel": FIXED_LENGTH,
    "Lumina2Transformer2DModel": FIXED_LENGTH,
    "HunyuanImageTransformer2DModel": FIXED_LENGTH,
    "HiDreamImageTransformer2DModel": FIXED_LENGTH,
    "Ideogram4Transformer2DModel": FIXED_LENGTH,
    "Ideogram46Transformer2DModel": _IDEOGRAM46_SOURCES,
    "UNet2DConditionModel": FIXED_LENGTH,
    "MiniMaxH3Transformer3DModel": _MINIMAX_H3_SOURCES,
    "MiniMaxH3ImageTransformer2DModel": _MINIMAX_H3_SOURCES,
    "MOSSImageTransformer": _MOSS_IMAGE_SOURCES,
    "LTX2VideoTransformer3DModel": FIXED_LENGTH,
    "WanTransformer3DModel": FIXED_LENGTH,
    "HunyuanVideo15Transformer3DModel": FIXED_LENGTH,
    "Cosmos3OmniTransformer": _COSMOS3_SOURCES,
}


def prompt_length_varies(transformer: Any) -> bool:
    cls = transformer if isinstance(transformer, type) else type(transformer)
    return isinstance(PROMPT_LENGTH_POLICY.get(cls.__name__), tuple)


_FAMILY_SOURCES: dict[str, tuple[str, ...]] = {
    "FluxTransformer2DModel": _FLUX1_SOURCES,
    "ZImageTransformer2DModel": _ZIMAGE_SOURCES,
    "Flux3Transformer2DModel": _FLUX3_SOURCES,
    "QwenImage21Transformer2DModel": _QWEN_IMAGE_21_SOURCES,
    "QwenImageTransformer2DModel": _QWEN_IMAGE_SOURCES,
    "MiniMaxH3Transformer3DModel": _MINIMAX_H3_SOURCES,
    "MOSSImageTransformer": _MOSS_IMAGE_SOURCES,
}

_ARMED_WHEN_DYNAMIC: frozenset[str] = frozenset({"QwenImageTransformer2DModel"})


def _armed_when_dynamic(transformer: Any) -> bool:
    return type(transformer).__name__ in _ARMED_WHEN_DYNAMIC


# Unbacked: a backed symbol specialises size 1, and H3's temb has 1 row on step 1, 2 after.
_FAMILY_UNBACKED: dict[str, tuple[str, ...]] = {
    "MiniMaxH3Transformer3DModel": ("L['temb']", *_hooked_args(r"\[1\]")),
}


def _compiler_config() -> Any:
    try:
        import torch.compiler.config as cfg  # noqa: PLC0415
        from torch._dynamo.variables import builder  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - torch < 2.7 or no torch
        return None
    try:
        getattr(cfg, "dynamic_sources")
    except Exception:  # noqa: BLE001 - knob absent on this build
        return None
    # 2.7 caches its first read per process, so per-forward scoping leaks; needs 2.8+.
    if not callable(getattr(builder, "is_dynamic_source", None)):
        return None
    return cfg


def supported() -> bool:
    return _compiler_config() is not None


def unbacked_supported() -> bool:
    cfg = _compiler_config()
    if cfg is None:
        return False
    try:
        from torch._dynamo.variables import builder  # noqa: PLC0415
        getattr(cfg, "unbacked_sources")
    except Exception:  # noqa: BLE001 - knob absent on this build
        return False
    return callable(getattr(builder, "is_unbacked_source", None))


def _torchao_float8_weights(transformer: Any) -> bool:
    try:
        from .diffusion_speed import torchao_weight_tensors
        for t in torchao_weight_tensors(transformer):
            if "float8" in type(t).__name__.lower():
                return True
            # torchao < 0.12: AffineQuantizedTensor + Float8Layout
            layout = getattr(t, "_layout", None)
            if layout is not None and "float8" in type(layout).__name__.lower():
                return True
    except Exception:  # noqa: BLE001 - unreadable: keep the family's choice
        return False
    return False


def unbacked_sources_for(transformer: Any) -> tuple[str, ...]:
    if not unbacked_supported():
        return ()
    unbacked = _FAMILY_UNBACKED.get(type(transformer).__name__, ())
    if unbacked and _torchao_float8_weights(transformer):
        # torchao float8 activation quant guards on the row count, so unbacked temb runs eager.
        return ()
    return unbacked


def sources_for(transformer: Any) -> tuple[str, ...]:
    unbacked = set(unbacked_sources_for(transformer))
    return tuple(
        s for s in _FAMILY_SOURCES.get(type(transformer).__name__, ()) if s not in unbacked
    )


def fingerprint(transformer: Any, dynamic: Any) -> Optional[str]:
    if dynamic is True and not _armed_when_dynamic(transformer):
        unbacked = unbacked_sources_for(transformer)
        return "unbacked:" + ",".join(unbacked) if unbacked else None
    if dynamic is not None and dynamic is not True:
        return None
    sources = sources_for(transformer)
    if not sources or not supported():
        return None
    unbacked = unbacked_sources_for(transformer)
    return ",".join(sources) + (";unbacked:" + ",".join(unbacked) if unbacked else "")


def _slice_identity_specialises() -> bool:
    """torch 2.13+ guards a traced slice's bounds to answer `is`."""
    from torch._dynamo.variables import ConstantVariable, SliceVariable  # noqa: PLC0415
    from torch._dynamo.variables.base import NO_SUCH_SUBOBJ  # noqa: PLC0415

    if "get_real_python_backed_value" in vars(SliceVariable):
        return False
    if not callable(getattr(SliceVariable, "get_real_python_backed_value", None)):
        return False
    probe = SliceVariable([ConstantVariable.create(0), ConstantVariable.create(1)])
    return probe.get_real_python_backed_value() is not NO_SUCH_SUBOBJ


def install_slice_identity_fix(logger: Any = None) -> bool:
    if (os.environ.get(SLICE_IDENTITY_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    with _SLICE_LOCK:
        if "original" in _SLICE_STATE:
            return True
        if _SLICE_STATE.get("not_needed"):
            return False
        try:
            if not _slice_identity_specialises():
                _SLICE_STATE["not_needed"] = True
                return False
            from torch._dynamo.variables import SliceVariable, SymNodeVariable  # noqa: PLC0415
            from torch._dynamo.variables.base import NO_SUCH_SUBOBJ  # noqa: PLC0415
        except Exception:  # noqa: BLE001 - internals moved: leave torch alone
            return False
        original = SliceVariable.get_real_python_backed_value

        def get_real_python_backed_value(self: Any) -> object:
            # Stock builds a fresh slice, so "no backing object" keeps every answer without the guard.
            if any(isinstance(item, SymNodeVariable) for item in getattr(self, "items", ())):
                return NO_SUCH_SUBOBJ
            return original(self)

        get_real_python_backed_value._unsloth_slice_identity = True  # type: ignore[attr-defined]
        SliceVariable.get_real_python_backed_value = get_real_python_backed_value
        _SLICE_STATE["original"] = original
        _SLICE_STATE["cls"] = SliceVariable
    if logger is not None:
        logger.info(
            "diffusion.dynamic_text: symbolic slice bounds stay symbolic under `is None` (torch 2.13+ recompile fix)"
        )
    return True


def uninstall_slice_identity_fix() -> None:
    with _SLICE_LOCK:
        _SLICE_STATE.pop("not_needed", None)
        cls = _SLICE_STATE.pop("cls", None)
        if _SLICE_STATE.pop("original", None) is not None and cls is not None:
            try:
                del cls.get_real_python_backed_value
            except AttributeError:
                pass


def _arms_slice_bound(sources: tuple[str, ...]) -> bool:
    return any(s.endswith((".start", ".stop", ".step")) for s in sources)


def _merge(current: str, extra: tuple[str, ...]) -> str:
    parts = [p for p in (current or "").split(",") if p.strip()]
    for s in extra:
        if s not in parts:
            parts.append(s)
    return ",".join(parts)


def install(
    transformer: Any,
    logger: Any = None,
    *,
    dynamic: Any = None,
) -> bool:
    """None arms dynamic + unbacked; True only unbacked (both for _ARMED_WHEN_DYNAMIC); False nothing."""
    if dynamic is False:
        return False
    if getattr(transformer, "_unsloth_dynamic_text", None) is not None:
        return True
    # dynamic=True makes the slice bound symbolic too.
    if _arms_slice_bound(sources_for(transformer)):
        try:
            install_slice_identity_fix(logger)
        except Exception as exc:  # noqa: BLE001 - optimisation only
            if logger is not None:
                logger.warning("diffusion.dynamic_text: slice identity fix failed: %s", exc)
    unbacked = unbacked_sources_for(transformer)
    sources = (
        sources_for(transformer) if dynamic is None or _armed_when_dynamic(transformer) else ()
    )
    cfg = _compiler_config()
    if not (sources or unbacked) or cfg is None:
        return False
    saved: list[tuple[Optional[str], Optional[str]]] = []

    def _enter(module: Any, args: Any) -> None:
        prev = cfg.dynamic_sources
        prev_unbacked = cfg.unbacked_sources if unbacked else None
        saved.append((prev, prev_unbacked))
        cfg.dynamic_sources = _merge(prev, sources)
        if unbacked:
            cfg.unbacked_sources = _merge(prev_unbacked, unbacked)

    def _exit(module: Any, args: Any, output: Any) -> None:
        if saved:
            prev, prev_unbacked = saved.pop()
            cfg.dynamic_sources = prev
            if unbacked:
                cfg.unbacked_sources = prev_unbacked

    try:
        pre = transformer.register_forward_pre_hook(_enter)
        post = transformer.register_forward_hook(_exit, always_call = True)
    except Exception as exc:  # noqa: BLE001 - optimisation only
        if logger is not None:
            logger.warning("diffusion.dynamic_text: install failed: %s", exc)
        return False
    transformer._unsloth_dynamic_text = (pre, post)
    if logger is not None:
        logger.info(
            "diffusion.dynamic_text: %s of %s compile %s from the first forward",
            "prompt-length dims" if sources else ",".join(unbacked),
            type(transformer).__name__,
            "dynamic" if sources else "unbacked",
        )
    return True


def hook_ids(transformer: Any) -> frozenset:
    return frozenset(h.id for h in getattr(transformer, "_unsloth_dynamic_text", None) or ())


@contextlib.contextmanager
def around_calls(transformer: Any):
    """What the hooks set for one call, for several calls of the transformer or its copies."""
    pre, post = getattr(transformer, "_unsloth_dynamic_text", None) or (None, None)
    enter = None if pre is None else transformer._forward_pre_hooks.get(pre.id)
    leave = None if post is None else transformer._forward_hooks.get(post.id)
    if enter is None or leave is None:
        yield
        return
    enter(transformer, ())
    try:
        yield
    finally:
        leave(transformer, (), None)


def uninstall(transformer: Any) -> None:
    handles = getattr(transformer, "_unsloth_dynamic_text", None)
    if not handles:
        return
    for h in handles:
        try:
            h.remove()
        except Exception:  # noqa: BLE001
            pass
    try:
        del transformer._unsloth_dynamic_text
    except Exception:  # noqa: BLE001
        pass
