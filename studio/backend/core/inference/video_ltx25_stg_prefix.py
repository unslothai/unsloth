# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 dev: the STG pass reuses the CFG call's prefix (blocks before the first perturbed block).

Per denoise step diffusers' ``LTX2Pipeline`` (and ``LTX2ConditionPipeline``) runs the CFG call on
``[negative rows, positive rows]`` (``torch.cat([negative_prompt_embeds, prompt_embeds])``), then the STG call on the
positive rows with ``spatio_temporal_guidance_blocks`` perturbed. Blocks below the first perturbed one see the same
inputs in both calls, so the CFG call keeps the positive rows' (video, audio) hidden states at the input of that block
and the STG call starts there: blocks ``< first`` are skipped, the rest run with their own indices, so the
perturbation lands on the same blocks. The STG call is served only when it directly follows the CFG call of the same
render and every input equals the positive rows of that call (latents, timesteps, prompts, masks, coords and every
scalar), which pins the same step and request; anything else runs the stock prefix.

Not bit-identical to the separate call: the prefix rows come from a batch of ``2 * clips`` instead of ``clips``, and
batch-shaped GEMM tiling rounds differently (quality-gated, not bitwise). Declined, with the reason in ``STATS``:
group offloading (a skipped block would not prefetch the next one), a step cache, a compiled whole DiT, another
forward router, gradient checkpointing with grad on.

Installed from ``video_ltx25_fused_guidance.dev_guidance`` as a ``separate`` lever, so it runs only on renders fused
guidance does not take. ``UNSLOTH_LTX25_STG_PREFIX``: ``0`` off (nothing installed, the stock calls), ``1`` on, unset
Auto: on only where ``diffusion_batch_quality`` holds a passing verdict for ``QUALITY_FAMILY`` on the denoiser's card
(no speed race: the reused call runs a strict subset of the stock call's blocks). ``UNSLOTH_LTX25_STG_PREFIX_CHECK=1``
also runs the stock prefix on every reused call and records rel-L2 / max-abs of the reused vs recomputed states (the
reused states still drive the result). Must import nothing heavy at module level."""

from __future__ import annotations

import contextlib
import inspect
import os
from typing import Any, Optional

STG_PREFIX_ENV = "UNSLOTH_LTX25_STG_PREFIX"
STG_PREFIX_CHECK_ENV = "UNSLOTH_LTX25_STG_PREFIX_CHECK"
_OFF = ("0", "off", "false", "no", "disable", "disabled")
_ON = ("1", "on", "true", "yes", "force")
_TRANSFORMER_CLS = "LTX2VideoTransformer3DModel"
_STATE_ATTR = "_unsloth_stg_prefix_state"
_BLOCKS_ATTR = "transformer_blocks"
_GUIDANCE_KEYS = ("spatio_temporal_guidance_blocks", "perturbation_mask")
_CHECK_KEEP = 256

STATS: dict[str, Any] = {
    "renders": 0,  # dev renders the lever was installed on
    "captured": 0,  # CFG calls that kept the positive rows at the first perturbed block
    "reused": 0,  # STG calls that started at the first perturbed block from the kept rows
    "computed": 0,  # STG calls that ran the stock prefix while installed (reason in decline_reasons)
    "declined": 0,  # renders the lever was not installed on, plus STG calls that ran the stock prefix
    "decline_reasons": {},  # reason -> count
    "skipped_blocks": 0,  # transformer blocks not run, summed over reused calls
    "check": [],  # UNSLOTH_LTX25_STG_PREFIX_CHECK=1: one record per reused call (last 256)
    "check_calls": 0,
    "check_max_video_rel_l2": 0.0,
    "check_max_video_max_abs": 0.0,
    "check_max_audio_rel_l2": 0.0,
    "check_max_audio_max_abs": 0.0,
}


QUALITY_FAMILY = "ltx-2.5-dev-stg-prefix"
QUALITY_PATH = "any"


def stg_prefix_mode() -> Optional[bool]:
    """True: forced on (``1``), False: off (``0``), None: Auto (unset or any other value)."""
    raw = (os.environ.get(STG_PREFIX_ENV) or "").strip().lower()
    if raw in _ON:
        return True
    if raw in _OFF:
        return False
    return None


def stg_prefix_enabled() -> bool:
    """Not turned off (forced on or Auto)."""
    return stg_prefix_mode() is not False


def auto_decline(runner: Any) -> Optional[str]:
    """Auto: why the denoiser's card has no passing verdict for this lever, else None."""
    from .diffusion_batch_quality import lookup, passes, pipe_device_class

    device = pipe_device_class(runner)
    if device is None:
        return "Auto: no CUDA card to key a verdict on"
    found = lookup(QUALITY_FAMILY, device, QUALITY_PATH)
    if found is None:
        return f"Auto: no quality verdict for {device}"
    if not passes(found):
        return f"Auto: the quality verdict for {device} does not pass"
    return None


def stg_prefix_check_enabled() -> bool:
    return (os.environ.get(STG_PREFIX_CHECK_ENV) or "").strip().lower() in _ON


def reset_stats() -> None:
    for key, value in list(STATS.items()):
        if isinstance(value, dict):
            STATS[key] = {}
        elif isinstance(value, list):
            STATS[key] = []
        elif isinstance(value, float):
            STATS[key] = 0.0
        else:
            STATS[key] = 0


def _decline(reason: str, *, call: bool = False) -> None:
    STATS["declined"] += 1
    if call:
        STATS["computed"] += 1
    reasons = STATS["decline_reasons"]
    reasons[reason] = reasons.get(reason, 0) + 1


# ── input matching ───────────────────────────────────────────────────────────
def _same(a: Any, b: Any) -> bool:
    import torch

    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            return False
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            return False
        if a.data_ptr() == b.data_ptr() and a.stride() == b.stride():
            return True
        return bool(torch.equal(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 -- uncomparable: not the same call
        return False


def _blocks(value: Any) -> tuple:
    return tuple(sorted({int(b) for b in (value or ())}))


def _rows(kwargs: dict, total: int, rows: slice) -> dict:
    """The inputs the positive rows saw: per-row tensors (leading dim ``total``) sliced, the rest as passed."""
    import torch

    out = {}
    for key, value in kwargs.items():
        if key in _GUIDANCE_KEYS:
            continue
        if isinstance(value, torch.Tensor) and value.ndim >= 1 and int(value.shape[0]) == total:
            out[key] = value[rows]
        else:
            out[key] = value
    return out


def _mismatch(expected: dict, kwargs: dict) -> Optional[str]:
    for key, value in kwargs.items():
        if key in _GUIDANCE_KEYS:
            continue
        if key not in expected:
            return f"input {key} absent from the CFG call"
        if not _same(expected[key], value):
            return f"input {key} differs from the CFG call's positive rows"
    for key in expected:
        if key not in kwargs:
            return f"input {key} absent from the STG call"
    return None


# ── block views (iterated by the DiT forward; never registered as modules) ──
class _Capture:
    """Calls the real block after keeping the positive rows of its (video, audio) inputs."""

    __slots__ = ("block", "state", "rows")

    def __init__(self, block: Any, state: "StgPrefixState", rows: slice):
        self.block = block
        self.state = state
        self.rows = rows

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        video = kwargs.get("hidden_states")
        audio = kwargs.get("audio_hidden_states")
        if args or video is None or audio is None:
            self.state.captured = None
            self.state.capture_failed = "the block was called positionally"
        else:
            # A copy: the block input can be a CUDA-graph output buffer the next replay overwrites.
            self.state.captured = (video[self.rows].clone(), audio[self.rows].clone())
        return self.block(*args, **kwargs)


class _Skip:
    """A skipped prefix block: hands the kept states to the next block without running anything."""

    __slots__ = ("states",)

    def __init__(self, states: tuple):
        self.states = states

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.states


class _Check:
    """CHECK mode, first perturbed block: compare the recomputed prefix with the kept one, then run on the kept one."""

    __slots__ = ("block", "states", "step")

    def __init__(self, block: Any, states: tuple, step: int):
        self.block = block
        self.states = states
        self.step = step

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        _record_check(
            self.step, self.states, (kwargs.get("hidden_states"), kwargs.get("audio_hidden_states"))
        )
        kwargs["hidden_states"], kwargs["audio_hidden_states"] = self.states
        return self.block(*args, **kwargs)


def _record_check(step: int, reused: tuple, computed: tuple) -> None:
    import torch

    rec: dict[str, Any] = {"step": step}
    for name, kept, fresh in zip(("video", "audio"), reused, computed):
        if not isinstance(fresh, torch.Tensor) or fresh.shape != kept.shape:
            rec[f"{name}_rel_l2"] = float("inf")
            rec[f"{name}_max_abs"] = float("inf")
            continue
        diff = kept.float() - fresh.float()
        denom = float(fresh.float().norm())
        rel = float(diff.norm()) / denom if denom > 0 else float(diff.norm())
        mx = float(diff.abs().max()) if diff.numel() else 0.0
        rec[f"{name}_rel_l2"] = rel
        rec[f"{name}_max_abs"] = mx
        STATS[f"check_max_{name}_rel_l2"] = max(STATS[f"check_max_{name}_rel_l2"], rel)
        STATS[f"check_max_{name}_max_abs"] = max(STATS[f"check_max_{name}_max_abs"], mx)
    STATS["check_calls"] += 1
    STATS["check"].append(rec)
    del STATS["check"][:-_CHECK_KEEP]


class _BlocksView:
    """What the DiT forward iterates for one call: same length and indices, some entries replaced."""

    __slots__ = ("_items",)

    def __init__(self, items: list):
        self._items = items

    def __iter__(self):
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: Any) -> Any:
        return self._items[index]


@contextlib.contextmanager
def _blocks_view(module: Any, items: list):
    module.__dict__[_BLOCKS_ATTR] = _BlocksView(items)
    try:
        yield
    finally:
        module.__dict__.pop(_BLOCKS_ATTR, None)


# ── per-render state ─────────────────────────────────────────────────────────
class StgPrefixState:
    """One render: the STG blocks it was called with and the positive rows the last CFG call kept."""

    def __init__(
        self,
        runner: Any,
        stg_blocks: tuple,
        num_blocks: int,
        check: bool,
        logger: Any = None,
    ):
        self.runner = runner
        self.stg_blocks = stg_blocks
        self.first = stg_blocks[0] if stg_blocks else 0
        self.num_blocks = num_blocks
        self.check = check
        self.logger = logger
        self.step = 0
        self.captured: Optional[tuple] = None
        self.capture_failed: Optional[str] = None
        self.expected: Optional[dict] = None

    def _drop(self) -> None:
        self.captured = None
        self.capture_failed = None
        self.expected = None

    def call(self, module: Any, base_call: Any, args: tuple, kwargs: dict) -> Any:
        try:
            kind = self._kind(args, kwargs)
        except Exception:  # noqa: BLE001 -- unreadable flags: not a call this serves
            kind = None
        if kind == "main":
            self._drop()
            if self._stg_on():
                return self._main(module, base_call, kwargs)
            return base_call(module, *args, **kwargs)
        pending = (self.captured, self.expected, self.capture_failed)
        self._drop()
        if kind == "stg":
            served = self._stg(module, base_call, kwargs, *pending)
            if served is not None:
                return served
        return base_call(module, *args, **kwargs)

    def _kind(self, args: tuple, kwargs: dict) -> Optional[str]:
        if args or kwargs.get("return_dict", True):
            return None
        if bool(kwargs.get("isolate_modalities", False)):
            return None
        blocks = _blocks(kwargs.get("spatio_temporal_guidance_blocks"))
        if not blocks:
            return "main" if kwargs.get("perturbation_mask") is None else None
        return "stg" if blocks == self.stg_blocks else None

    def _stg_on(self) -> bool:
        try:
            return bool(self.runner.do_spatio_temporal_guidance)
        except Exception:  # noqa: BLE001 -- not the LTX-2 pipeline's flags
            return False

    def _positive_rows(self, total: int) -> Optional[slice]:
        # LTX2Pipeline / LTX2ConditionPipeline: ``torch.cat([negative_prompt_embeds, prompt_embeds])`` under CFG, so
        # the positive rows are the second half; without CFG every row is positive. The STG call's inputs are then
        # checked against exactly these rows, so a different layout only costs the reuse.
        try:
            cfg = bool(self.runner.do_classifier_free_guidance)
        except Exception:  # noqa: BLE001
            return None
        if not cfg:
            return slice(0, total)
        if total % 2:
            return None
        return slice(total // 2, total)

    def _main(self, module: Any, base_call: Any, kwargs: dict) -> Any:
        import torch

        hs = kwargs.get("hidden_states")
        if not isinstance(hs, torch.Tensor) or hs.ndim < 2:
            return base_call(module, **kwargs)
        total = int(hs.shape[0])
        rows = self._positive_rows(total)
        if rows is None:
            return base_call(module, **kwargs)
        if torch.is_grad_enabled() and getattr(module, "gradient_checkpointing", False):
            return base_call(module, **kwargs)
        blocks = module._modules.get(_BLOCKS_ATTR)
        if blocks is None or len(blocks) != self.num_blocks:
            return base_call(module, **kwargs)
        items = list(blocks)
        items[self.first] = _Capture(items[self.first], self, rows)
        self.step += 1
        with _blocks_view(module, items):
            out = base_call(module, **kwargs)
        if self.captured is not None:
            self.expected = _rows(kwargs, total, rows)
            STATS["captured"] += 1
        return out

    def _stg(
        self,
        module: Any,
        base_call: Any,
        kwargs: dict,
        captured: Optional[tuple],
        expected: Optional[dict],
        capture_failed: Optional[str],
    ) -> Any:
        import torch

        if captured is None or expected is None:
            _decline(
                capture_failed or "no CFG call kept the positive rows before this STG call",
                call = True,
            )
            return None
        try:
            reason = _mismatch(expected, kwargs)
        except Exception as exc:  # noqa: BLE001 -- uncomparable inputs: the stock prefix
            reason = f"input check failed ({type(exc).__name__})"
        if reason is None:
            hs = kwargs.get("hidden_states")
            if not isinstance(hs, torch.Tensor) or int(hs.shape[0]) != int(captured[0].shape[0]):
                reason = "batch rows differ from the kept positive rows"
        if (
            reason is None
            and torch.is_grad_enabled()
            and getattr(module, "gradient_checkpointing", False)
        ):
            reason = "gradient checkpointing with grad enabled"
        blocks = module._modules.get(_BLOCKS_ATTR)
        if reason is None and (blocks is None or len(blocks) != self.num_blocks):
            reason = "the DiT's block list changed during the render"
        if reason is not None:
            _decline(reason, call = True)
            return None
        items = list(blocks)
        if self.check:
            items[self.first] = _Check(items[self.first], captured, self.step)
        else:
            skip = _Skip(captured)
            for index in range(self.first):
                items[index] = skip
        with _blocks_view(module, items):
            out = base_call(module, **kwargs)
        STATS["reused"] += 1
        if not self.check:
            STATS["skipped_blocks"] += self.first
        return out


_ROUTED_CLASSES: dict[type, type] = {}


def _routed_class(base: type) -> type:
    """``base`` whose ``__call__`` consults the render's state first (same name, so name checks still match)."""
    cls = _ROUTED_CLASSES.get(base)
    if cls is not None:
        return cls
    base_call = base.__call__

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        state = self.__dict__.get(_STATE_ATTR)
        if state is None:
            return base_call(self, *args, **kwargs)
        return state.call(self, base_call, args, kwargs)

    cls = type(base.__name__, (base,), {"__call__": __call__, "_unsloth_stg_prefix_cls": True})
    cls.__qualname__ = base.__qualname__
    cls.__module__ = base.__module__
    _ROUTED_CLASSES[base] = cls
    return cls


def _group_offloaded(transformer: Any) -> bool:
    try:
        for sub in transformer.modules():
            hooks = getattr(getattr(sub, "_diffusers_hook", None), "hooks", None) or {}
            if any("group_offloading" in str(key) for key in hooks):
                return True
    except Exception:  # noqa: BLE001 -- unreadable: treat as hooked
        return True
    return False


def _stg_blocks(runner: Any, call: dict) -> tuple:
    if "spatio_temporal_guidance_blocks" in call:
        return _blocks(call["spatio_temporal_guidance_blocks"])
    try:
        param = inspect.signature(type(runner).__call__).parameters.get(
            "spatio_temporal_guidance_blocks"
        )
    except (AttributeError, TypeError, ValueError):
        return ()
    if param is None or param.default is inspect.Parameter.empty:
        return ()
    return _blocks(param.default)


def decline_reason(runner: Any, transformer: Any, stg_blocks: tuple) -> Optional[str]:
    if transformer is None or type(transformer).__name__ != _TRANSFORMER_CLS:
        return f"denoiser is {type(transformer).__name__}, not {_TRANSFORMER_CLS}"
    if getattr(type(transformer), "_unsloth_stg_prefix_cls", False):
        return "already installed"
    for name in ("do_classifier_free_guidance", "do_spatio_temporal_guidance"):
        if not hasattr(type(runner), name):
            return f"the pipeline has no {name}"
    blocks = getattr(transformer, "_modules", {}).get(_BLOCKS_ATTR)
    if blocks is None:
        return "the denoiser has no transformer_blocks"
    if _BLOCKS_ATTR in transformer.__dict__:
        return "transformer_blocks is already overridden"
    if not stg_blocks:
        return "no STG blocks"
    if stg_blocks[0] <= 0:
        return "the first perturbed block is 0 (no prefix)"
    if stg_blocks[0] >= len(blocks):
        return "the first perturbed block is past the last block"
    if getattr(type(transformer), "_unsloth_fused_guidance_cls", False):
        return "fused guidance already routes the STG call"
    if getattr(transformer, "is_cache_enabled", False):
        return "a step cache is on"
    if _group_offloaded(transformer):
        # Diffusers group offloading prefetches the next group from each group's post-forward hook (and learns the
        # order on the first forward): skipped blocks would leave the first perturbed block un-onloaded.
        return "group offloading (streamed denoiser: block prefetch order)"
    if getattr(transformer, "_compiled_call_impl", None) is not None:
        return "the whole DiT is compiled"
    override = transformer.__dict__.get("forward")
    if override is not None and type(override).__name__.endswith("Router"):
        return f"the denoiser forward is routed by {type(override).__name__}"
    return None


@contextlib.contextmanager
def stg_prefix_reuse(
    runner: Any,
    call: dict,
    logger: Any = None,
):
    """Around one dev ``runner(**call)``: the STG call starts from the CFG call's positive rows. A no-op when off or
    declined (Auto without a passing verdict for the card included)."""
    mode = stg_prefix_mode()
    if mode is False:
        yield None
        return
    transformer = getattr(runner, "transformer", None)
    try:
        stg_blocks = _stg_blocks(runner, call)
        reason = decline_reason(runner, transformer, stg_blocks)
        if reason is None and mode is None:
            reason = auto_decline(runner)
    except Exception as exc:  # noqa: BLE001 -- a lever, never a failure
        stg_blocks, reason = (), f"probe failed ({type(exc).__name__}: {exc})"
    if reason is not None:
        _decline(reason)
        if logger is not None:
            logger.info("ltx25.stg_prefix: declined (%s)", reason)
        yield None
        return
    base = type(transformer)
    state = StgPrefixState(
        runner,
        stg_blocks,
        len(transformer._modules[_BLOCKS_ATTR]),
        stg_prefix_check_enabled(),
        logger,
    )
    STATS["renders"] += 1
    transformer.__class__ = _routed_class(base)
    transformer.__dict__[_STATE_ATTR] = state
    try:
        yield state
    finally:
        transformer.__dict__.pop(_STATE_ATTR, None)
        transformer.__dict__.pop(_BLOCKS_ATTR, None)
        state._drop()
        if type(transformer) is _ROUTED_CLASSES.get(base):
            transformer.__class__ = base
