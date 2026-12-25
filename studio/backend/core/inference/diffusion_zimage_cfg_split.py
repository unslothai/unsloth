# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Z-Image CFG as two guidance-off calls to avoid recompiles; resident denoisers only; Studio splits
only when compiled or graph-replayed; declined under step cache; CFG-parallel uses run_pair;
eager OOM retries split; UNSLOTH_DIFFUSION_ZIMAGE_CFG_SPLIT=0"""

from __future__ import annotations

import contextlib
import functools
import os
import threading
from typing import Any, Optional

ZIMAGE_CFG_SPLIT_ENV = "UNSLOTH_DIFFUSION_ZIMAGE_CFG_SPLIT"
_TRANSFORMER_CLASS = "ZImageTransformer2DModel"
_STREAMED_POLICIES = ("streaming", "sequential")
_GROUP_POLICY = "group"
# Instance attributes: armed at load, images per guidance-off call during a render, per-load counters.
_ARMED_ATTR = "_unsloth_zimage_cfg_split"
_SAMPLES_ATTR = "_unsloth_zimage_cfg_samples"
_STATS_ATTR = "_unsloth_zimage_cfg_split_stats"
_COMPILED_ONLY_ATTR = "_unsloth_zimage_cfg_split_compiled_only"
# During an eager compiled_only render: the guided call runs batched and splits only once it ran out of memory.
_EAGER_ATTR = "_unsloth_zimage_cfg_eager"
_OOM_ATTR = "_unsloth_zimage_cfg_oom"
_POLICY_ATTR = "_unsloth_zimage_cfg_policy"
_ROWS_PAIR_ATTR = "_unsloth_zimage_rows_pair"
# diffusion_memory._keep_groups_resident / release_resident_groups keep {"streamed": <groups not resident>} here.
_STREAM_STATE_ATTR = "_unsloth_stream_state"
# Keyword arguments a split call may carry (anything else, e.g. siglip / controlnet / noise masks, runs batched).
_PLAIN_KWARGS = frozenset({"return_dict", "joint_attention_kwargs", "patch_size", "f_patch_size"})

_LOCK = threading.Lock()
_PATCHED: dict = {}


def zimage_cfg_split_disabled() -> bool:
    return (os.environ.get(ZIMAGE_CFG_SPLIT_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


def _is_zimage(module: Any) -> bool:
    return type(module).__name__ == _TRANSFORMER_CLASS


def _skip_keys_calls_apart(skip: Any) -> bool:
    """Whether a static step skip keys cond / uncond apart: without a step signal one shared counter advances twice."""
    if not hasattr(skip, "plan"):
        return False
    if not skip.plan:
        return True
    return getattr(skip, "context", None) is None and bool(getattr(skip, "step_signal", False))


def _has_offload_groups(module: Any) -> bool:
    try:
        from .diffusion_memory import _offload_groups
        return bool(_offload_groups(module))
    except Exception:  # noqa: BLE001 - unknown: streaming
        return True


def _groups_stream(module: Any, slots: dict) -> bool:
    """Whether any offload group streams now (unknown = streaming)."""
    state = slots.get(_STREAM_STATE_ATTR)
    if not isinstance(state, dict):
        return _has_offload_groups(module)
    try:
        return int(state.get("streamed", 1)) > 0
    except (TypeError, ValueError):
        return True


def _streams_now(module: Any, slots: dict) -> bool:
    return slots.get(_POLICY_ATTR) == _GROUP_POLICY and _groups_stream(module, slots)


def _declined_now(module: Any) -> Optional[str]:
    slots = getattr(module, "__dict__", {})
    if _streams_now(module, slots):
        return "denoiser blocks stream (group offload)"
    # FBCache keeps one residual per cache_context; two calls in one context would compare cond against uncond.
    if getattr(module, "_unsloth_step_cache", None):
        return "step cache"
    # A CFG-parallel router installed after the skip takes the forward slot.
    for skip in (slots.get("_unsloth_static_skip"), slots.get("forward")):
        if getattr(skip, "_unsloth_outer_forward", False) and not _skip_keys_calls_apart(skip):
            return "static step skip without a per-step call order"
    if getattr(module, "training", False):
        return "training"
    return None


def _live_graph_wrapper(denoiser: Any) -> bool:
    """CUDA-graph wrapper on denoiser or blocks (read from module: from_pipe lacks handles)."""
    from .diffusion_cuda_graph import _LIVE_WRAPPERS

    owned = {id(m) for m in denoiser.modules()}
    return any(
        getattr(w, "enabled", False)
        and not getattr(w, "poisoned", False)
        and id(getattr(w, "module", None)) in owned
        for w in tuple(_LIVE_WRAPPERS)
    )


def _graph_handle_live(handle: Any) -> bool:
    """A pipe graph handle that can still replay: enabled, and not poisoned unless a per-block fallback remains."""
    if not getattr(handle, "enabled", True):
        return False
    if not getattr(handle, "poisoned", False):
        return True
    if getattr(handle, "fallback", None) is not None:
        return True
    fallback = getattr(handle, "fallback_handle", None)
    return fallback is not None and _graph_handle_live(fallback)


def _graphs_engaged(pipe: Any, denoiser: Any) -> bool:
    """Whether ``denoiser`` runs compiled code or replays CUDA graphs now, the only case a split saves anything."""
    try:
        from .diffusion_bg_compile import eager_forced

        # A render recording for a pending background compile bypasses compiled calls and graphs alike.
        if eager_forced():
            return False
    except Exception:  # noqa: BLE001 - unknown: read the denoiser
        pass
    try:
        from .diffusion_cfg_batch import compiled_denoiser
    except Exception:  # noqa: BLE001 - unknown: keep the split
        return True
    try:
        # A capture that failed for good leaves its poisoned handle in the tuple: it replays nothing.
        if any(
            _graph_handle_live(h) for h in tuple(getattr(pipe, "_unsloth_cuda_graphs", None) or ())
        ):
            return True
        if _live_graph_wrapper(denoiser):
            return True
        # A compile that failed at its first forward left marks on the transformer but runs eager.
        guard = getattr(denoiser, "__dict__", {}).get("_unsloth_compile_guard")
        if guard is not None and getattr(guard, "error", None):
            return False
        if compiled_denoiser(denoiser) is not None:
            return True
        return any(
            hasattr(getattr(sub, "__dict__", {}).get("forward"), "_torchdynamo_orig_callable")
            for sub in denoiser.modules()
        )
    except Exception:  # noqa: BLE001 - unknown: keep the split
        return True


def _halves(samples: int, args: tuple, kwargs: dict) -> Optional[tuple]:
    """``(cond_args, uncond_args, kwargs)`` when this is a guided call of ``2 * samples`` plain samples, else None."""
    if samples < 1 or len(args) != 3 or not set(kwargs) <= _PLAIN_KWARGS:
        return None
    x, t, cap = args
    n = 2 * samples
    if not isinstance(x, list) or not isinstance(cap, list) or len(x) != n or len(cap) != n:
        return None
    # Omni inputs are lists of lists per sample; this splits plain tensors only.
    if not all(hasattr(v, "shape") for v in x) or not all(hasattr(v, "shape") for v in cap):
        return None
    shape = getattr(t, "shape", None)
    if shape is None or len(shape) != 1 or shape[0] != n:
        return None
    return (
        (x[:samples], t[:samples], cap[:samples]),
        (x[samples:], t[samples:], cap[samples:]),
        kwargs,
    )


def _join(a: Any, b: Any) -> Any:
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) and a:
        return (list(a[0]) + list(b[0]),) + tuple(a[1:])
    sample_a, sample_b = getattr(a, "sample", None), getattr(b, "sample", None)
    if isinstance(sample_a, list) and isinstance(sample_b, list):
        return type(a)(sample = sample_a + sample_b)
    raise TypeError(f"unexpected Z-Image output {type(a).__name__}")


def _is_oom(exc: BaseException) -> bool:
    try:
        from .diffusion_batched import is_oom_error
        return bool(is_oom_error(exc))
    except Exception:  # noqa: BLE001
        return "out of memory" in str(exc).lower()


def _drop_tracebacks(exc: BaseException) -> None:
    try:
        from .diffusion_vae_oom import drop_tracebacks
        drop_tracebacks(exc)
    except Exception:  # noqa: BLE001 - best effort
        pass


def _empty_cache() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best effort
        pass


def _router_declines_now() -> bool:
    """A CFG-parallel router runs no pair under a background compile's eager or capture gate."""
    try:
        from .diffusion_multigpu import _background_compile_call
        return bool(_background_compile_call())
    except Exception:  # noqa: BLE001
        return False


def _routed_now(slots: dict) -> bool:
    router = slots.get("_unsloth_cfg_router")
    return (
        router is not None
        and slots.get("forward") is router
        and getattr(router, "disabled_reason", None) is None
        and not _router_declines_now()
    )


def _records_for_compile(denoiser: Any) -> bool:
    try:
        from .diffusion_bg_compile import recording
        return recording(denoiser)
    except Exception:  # noqa: BLE001 - unknown: nothing records
        return False


def _eager_now(pipe: Any, denoiser: Any, slots: dict) -> bool:
    """compiled_only, nothing compiled/graphed/recording and no active router: stays batched (split on OOM)."""
    return (
        bool(slots.get(_COMPILED_ONLY_ATTR))
        and not _graphs_engaged(pipe, denoiser)
        and not _records_for_compile(denoiser)
        and not _routed_now(slots)
    )


def _static_skip_state(slots: dict) -> Optional[tuple]:
    skip = slots.get("_unsloth_static_skip")
    if skip is None or not hasattr(skip, "ordinal"):
        return None
    counters = getattr(skip, "counters", None)
    stats = getattr(skip, "stats", None)
    return (
        skip,
        skip.ordinal,
        dict(counters) if isinstance(counters, dict) else None,
        dict(stats) if isinstance(stats, dict) else None,
    )


def _restore_static_skip(slots: dict, state: Optional[tuple]) -> None:
    if state is None:
        return
    skip, ordinal, counters, stats = state
    if slots.get("_unsloth_static_skip") is not skip:
        return
    skip.ordinal = ordinal
    if counters is not None:
        skip.counters = counters
    if stats is not None:
        skip.stats = stats


def _row_signature(part: tuple) -> tuple:
    """Z-Image pads each caption to a 32-token multiple, so prompts of one bucket share one compiled shape."""
    from .diffusion_sequence_parallel import ZIMAGE_SEQ_MULTIPLE, _padded

    (latent,), _t, (caption,) = part
    tokens = _padded(int(caption.shape[0]), ZIMAGE_SEQ_MULTIPLE)
    return ("z-image row", tuple(latent.shape), latent.dtype, tokens, caption.dtype)


def _make_call(orig_call: Any) -> Any:
    def __call__(self, *args, **kwargs):
        slots = getattr(self, "__dict__", {})
        samples = slots.get(_SAMPLES_ATTR)
        if not samples or not slots.get(_ARMED_ATTR):
            return orig_call(self, *args, **kwargs)
        parts = _halves(int(samples), args, kwargs)
        stats = slots.get(_STATS_ATTR)
        if parts is None:
            return orig_call(self, *args, **kwargs)
        if slots.get(_ROWS_PAIR_ATTR) and _streams_now(self, slots):
            first, second, kw = parts
            return _join(orig_call(self, *first, **kw), orig_call(self, *second, **kw))
        if _declined_now(self) is not None:
            if stats is not None:
                stats["batched"] += 1
            return orig_call(self, *args, **kwargs)
        router = slots.get("_unsloth_cfg_router")
        routed = _routed_now(slots)
        # A CFG-parallel router needs the halves even eager: it cannot pair one batched call.
        if slots.get(_EAGER_ATTR) and not slots.get(_OOM_ATTR) and not routed:
            # Eager: one batched call is faster; two calls at half the activations only when it does not fit.
            skip_state = _static_skip_state(slots)
            try:
                return orig_call(self, *args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - reraised unless an OOM
                if not _is_oom(exc):
                    raise
                _drop_tracebacks(exc)
                # The failed call consumed a static-skip ordinal; the halves must land under this step's keys.
                _restore_static_skip(slots, skip_state)
            # Outside the handler, so the failed call's frames are gone before the split runs.
            self.__dict__[_OOM_ATTR] = True
            _empty_cache()
            if stats is not None:
                stats["oom_split"] = stats.get("oom_split", 0) + 1
        cond, uncond, kw = parts
        rows_pair = bool(slots.get(_ROWS_PAIR_ATTR))
        pair = None
        if routed:
            pair = router.run_pair(
                lambda: orig_call(self, *cond, **kw),
                uncond,
                dict(kw),
                signatures = (_row_signature(cond), _row_signature(uncond)) if rows_pair else None,
            )
            if rows_pair:
                router.note_single_branch()
        if pair is not None:
            out_cond, out_uncond = pair
            if out_uncond is None:
                out_uncond = orig_call(self, *uncond, **kw)
            elif stats is not None:
                stats["parallel"] = stats.get("parallel", 0) + 1
        else:
            out_cond = orig_call(self, *cond, **kw)
            out_uncond = orig_call(self, *uncond, **kw)
        if stats is not None:
            key = "rows_paired" if rows_pair else "split"
            stats[key] = stats.get(key, 0) + 1
        return _join(out_cond, out_uncond)

    __call__.__unsloth_zimage_cfg_split__ = True
    return __call__


def _patch_class(cls: Any) -> bool:
    with _LOCK:
        if cls in _PATCHED:
            return True
        own = cls.__dict__.get("__call__")
        if getattr(own, "__unsloth_zimage_cfg_split__", False):
            return True
        patched = _make_call(cls.__call__)
        cls.__call__ = patched
        _PATCHED[cls] = (own, patched)
        return True


def uninstall_zimage_cfg_split(pipe: Any = None) -> None:
    """Disarm ``pipe.transformer`` and restore the class ``__call__`` (model unload). Idempotent."""
    denoiser = getattr(pipe, "transformer", None) if pipe is not None else None
    slots = getattr(denoiser, "__dict__", None)
    if isinstance(slots, dict):
        for name in (
            _ARMED_ATTR,
            _SAMPLES_ATTR,
            _STATS_ATTR,
            _COMPILED_ONLY_ATTR,
            _EAGER_ATTR,
            _OOM_ATTR,
            _POLICY_ATTR,
            _ROWS_PAIR_ATTR,
        ):
            slots.pop(name, None)
    with _LOCK:
        for cls, (own, patched) in list(_PATCHED.items()):
            if cls.__dict__.get("__call__") is patched:
                if own is None:
                    delattr(cls, "__call__")
                else:
                    cls.__call__ = own
            _PATCHED.pop(cls, None)


def install_zimage_cfg_split(
    pipe: Any,
    *,
    offload_policy: str,
    logger: Any = None,
    compiled_only: bool = False,
) -> Optional[str]:
    """Arm the split on ``pipe.transformer``; the decline reason, or None when armed. Never fails a load.
    ``compiled_only``: a render splits only while the denoiser is compiled or replays CUDA graphs."""
    try:
        denoiser = getattr(pipe, "transformer", None)
        if denoiser is None or not _is_zimage(denoiser):
            return "not a Z-Image denoiser"
        if zimage_cfg_split_disabled():
            reason = f"{ZIMAGE_CFG_SPLIT_ENV}=0"
        elif offload_policy in _STREAMED_POLICIES:
            reason = (
                f"denoiser is streamed ({offload_policy}): two calls would upload it twice per step"
            )
        else:
            reason = None
        if reason is None:
            _patch_class(type(denoiser))
            denoiser.__dict__[_ARMED_ATTR] = True
            denoiser.__dict__[_STATS_ATTR] = {"split": 0, "batched": 0}
            denoiser.__dict__[_COMPILED_ONLY_ATTR] = bool(compiled_only)
            denoiser.__dict__[_POLICY_ATTR] = offload_policy
        else:
            denoiser.__dict__.pop(_ARMED_ATTR, None)
            denoiser.__dict__.pop(_POLICY_ATTR, None)
        if logger is not None:
            logger.info(
                "diffusion.zimage_cfg_split: %s",
                (
                    "armed (guided steps run as two calls at the guidance-off batch"
                    + (
                        ", while every offload group is resident)"
                        if offload_policy == _GROUP_POLICY
                        else ")"
                    )
                )
                if reason is None
                else f"not armed ({reason})",
            )
        return reason
    except Exception as exc:  # noqa: BLE001 - an optional lever
        if logger is not None:
            logger.info("diffusion.zimage_cfg_split: not armed (%s: %s)", type(exc).__name__, exc)
        return f"{type(exc).__name__}: {exc}"


# Workflows whose Z-Image call is the plain one ``_halves`` splits (upscale / hires refine run the img2img pipeline).
SPLIT_PRICED_WORKFLOWS = ("txt2img", "img2img", "inpaint", "upscale")


def split_aware_request_extra(
    pipe: Any,
    cfg: Optional[bool],
    workflow: str,
    price: Any,
    *,
    step_cache: bool = False,
) -> tuple:
    """``(cfg priced, extra MiB)``: guidance-off price only when the split will engage (no AUTO step cache)."""
    if (
        cfg is not False
        and workflow in SPLIT_PRICED_WORKFLOWS
        and not step_cache
        and guided_runs_at_guidance_off_batch(pipe)
    ):
        extra = int(price(False))
        if extra <= 0:
            return False, extra
    return cfg, int(price(cfg))


def guided_runs_at_guidance_off_batch(pipe: Any) -> bool:
    denoiser = getattr(pipe, "transformer", None)
    slots = getattr(denoiser, "__dict__", None)
    if not isinstance(slots, dict) or not slots.get(_ARMED_ATTR) or zimage_cfg_split_disabled():
        return False
    try:
        if _eager_now(pipe, denoiser, slots):
            return False
        return _declined_now(denoiser) is None
    except Exception:  # noqa: BLE001 - unknown: sized as the batched call
        return False


def zimage_cfg_split_status(pipe: Any) -> Optional[dict]:
    denoiser = getattr(pipe, "transformer", None)
    if denoiser is None or not _is_zimage(denoiser):
        return None
    slots = getattr(denoiser, "__dict__", {})
    return {"armed": bool(slots.get(_ARMED_ATTR)), **dict(slots.get(_STATS_ATTR) or {})}


PAIR_KEY = ("z-image pair",)


def is_pair_key(prompt_key: Any) -> bool:
    return prompt_key == PAIR_KEY


def rows_pair_refusal(pipe: Any) -> Optional[str]:
    denoiser = getattr(pipe, "transformer", None)
    slots = getattr(denoiser, "__dict__", None)
    if not isinstance(slots, dict) or not slots.get(_ARMED_ATTR) or zimage_cfg_split_disabled():
        return "the Z-Image call split is not armed"
    if not _routed_now(slots):
        return "the CFG-parallel router does not run this denoiser now"
    return _declined_now(denoiser)


def _own_text_window(pipe: Any, row: dict, kwargs: dict) -> int:
    """The text window this row's single render would take."""
    from .diffusion_text_length import ZIMAGE_DEFAULT_TOKENS, zimage_kwarg

    guided = {"guidance_scale": float(bool(kwargs.get("do_classifier_free_guidance", True)))}
    return zimage_kwarg("z-image", pipe, kwargs, {**row, **guided}) or ZIMAGE_DEFAULT_TOKENS


@contextlib.contextmanager
def _encode_one_by_one(pipe: Any, rows_pair: bool = True):
    """Rows of a call whose text window a long prompt widened encode alone, each in its own window; unguided rows of a
    pair always do."""
    from .diffusion_text_length import ZIMAGE_DEFAULT_TOKENS

    encode = getattr(pipe, "encode_prompt", None)
    if not callable(encode):
        yield
        return

    @functools.wraps(encode)
    def encode_prompt(*args: Any, **kwargs: Any) -> Any:
        prompts = kwargs.get("prompt")
        widened = kwargs.get("max_sequence_length", 0) > ZIMAGE_DEFAULT_TOKENS
        guided = kwargs.get("do_classifier_free_guidance", True)
        if (
            type(prompts) is not list
            or len(prompts) < 2
            or kwargs.get("prompt_embeds") is not None
            or kwargs.get("negative_prompt_embeds") is not None
            or not (widened or (rows_pair and not guided))
        ):
            return encode(*args, **kwargs)
        negatives = kwargs.get("negative_prompt")
        embeds, negative_embeds = [], []
        for i, prompt in enumerate(prompts):
            row = {"prompt": [prompt]}
            if type(negatives) is list:
                row["negative_prompt"] = [negatives[i]]
            if widened:
                row["max_sequence_length"] = _own_text_window(pipe, row, kwargs)
            positive, negative = encode(*args, **{**kwargs, **row})
            embeds += positive
            negative_embeds += negative
        return embeds, negative_embeds

    had_own = "encode_prompt" in getattr(pipe, "__dict__", {})
    pipe.encode_prompt = encode_prompt
    try:
        yield
    finally:
        if had_own:
            pipe.encode_prompt = encode
        else:
            del pipe.encode_prompt


@contextlib.contextmanager
def _sliced_decode(vae: Any):
    if vae is None or getattr(vae, "use_slicing", None) is not False:
        yield
        return
    vae.use_slicing = True
    try:
        yield
    finally:
        vae.use_slicing = False


@contextlib.contextmanager
def render(
    pipe: Any,
    samples: int,
    rows_pair: bool = False,
):
    """``rows_pair``: the two images are two single renders, so every phase runs them at batch 1, one per card."""
    denoiser = getattr(pipe, "transformer", None)
    slots = getattr(denoiser, "__dict__", {}) if denoiser is not None else {}
    several = int(samples) > 1 and _is_zimage(denoiser)
    own_windows = _encode_one_by_one(pipe, False) if several else contextlib.nullcontext()
    armed = bool(slots.get(_ARMED_ATTR))
    if not armed:
        with own_windows:
            yield
        return
    if rows_pair and int(samples) == 2:
        denoiser.__dict__[_SAMPLES_ATTR] = 1
        denoiser.__dict__[_ROWS_PAIR_ATTR] = True
        try:
            with _encode_one_by_one(pipe), _sliced_decode(getattr(pipe, "vae", None)):
                yield
        finally:
            for name in (_SAMPLES_ATTR, _ROWS_PAIR_ATTR):
                denoiser.__dict__.pop(name, None)
        return
    # Decided once per render, matching the guard's price: eager stays batched (split on OOM).
    eager = _eager_now(pipe, denoiser, slots)
    denoiser.__dict__[_SAMPLES_ATTR] = int(samples)
    if eager:
        denoiser.__dict__[_EAGER_ATTR] = True
    try:
        with own_windows:
            yield
    finally:
        for name in (_SAMPLES_ATTR, _EAGER_ATTR, _OOM_ATTR):
            denoiser.__dict__.pop(name, None)
