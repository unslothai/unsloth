# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 dev guidance in one denoiser forward per step (opt-in: UNSLOTH_LTX25_FUSED_GUIDANCE=1).

The dev recipe makes three DiT calls per step in diffusers' ``LTX2Pipeline``: the CFG pair (uncond, cond), the STG
pass (cond, self-attention of the ``spatio_temporal_guidance_blocks`` replaced by its value projection) and the
modality-isolation pass (cond, a2v / v2a cross attention skipped). On a streamed load each call uploads the weights
again. Here the CFG call runs the extra rows in the same forward and the two later calls are answered from it:

* STG per row: the transformer's own ``perturbation_mask`` (0 = perturbed), ``lerp(value, attn, mask)`` in
  ``LTX2PerturbedAttnProcessor``, which is exact at 0 and 1.
* Modality isolation per row: ``isolate_modalities`` is one bool for the whole call, so the a2v / v2a processors are
  wrapped to zero the isolated rows' outputs (the block adds ``gate * out``, so the row keeps its input, as when the
  block skips the attention).

A later call is served only when every input equals what the fused rows used (else it runs as before). Rows of a
bigger batch are not bit-identical to the separate calls (batch-shaped kernels), so this is drift-gated, not exact.
Off (the default), nothing here is installed."""

from __future__ import annotations

import contextlib
import inspect
import os
from typing import Any, Optional

FUSED_GUIDANCE_ENV = "UNSLOTH_LTX25_FUSED_GUIDANCE"
_ON = ("1", "on", "true", "yes", "force")
_TRANSFORMER_CLS = "LTX2VideoTransformer3DModel"
_STATE_ATTR = "_unsloth_fused_guidance_state"
_KEEP_ATTR = "_unsloth_row_keep"

# Rows taken from the CFG call's uncond half (the pipeline reuses ``chunk(2)[0]`` for these), the rest from its cond half.
_FIRST_HALF = frozenset(
    {"timestep", "sigma", "audio_timestep", "audio_sigma", "video_coords", "audio_coords"}
)
_GUIDANCE_KEYS = ("isolate_modalities", "spatio_temporal_guidance_blocks", "perturbation_mask")

FUSED_STATS: dict[str, Any] = {
    "renders": 0,
    "fused_calls": 0,
    "fused_rows": 0,
    "served_stg": 0,
    "served_modality": 0,
    "misses": 0,
    "fallbacks": 0,
    "declined": None,
}


def fused_guidance_enabled() -> bool:
    return (os.environ.get(FUSED_GUIDANCE_ENV) or "").strip().lower() in _ON


def reset_stats() -> None:
    for k in FUSED_STATS:
        FUSED_STATS[k] = None if k == "declined" else 0


# ── per-row modality isolation ───────────────────────────────────────────────
_KEEP_CLASSES: dict[type, type] = {}


def _keep_class(base: type) -> type:
    """``base`` with a per-row output keep mask (None = every row, the stock processor)."""
    cls = _KEEP_CLASSES.get(base)
    if cls is not None:
        return cls

    def __call__(
        self,
        attn: Any,
        hidden_states: Any,
        encoder_hidden_states: Any = None,
        attention_mask: Any = None,
        query_rotary_emb: Any = None,
        key_rotary_emb: Any = None,
    ) -> Any:
        out = base.__call__(
            self,
            attn,
            hidden_states,
            encoder_hidden_states,
            attention_mask,
            query_rotary_emb,
            key_rotary_emb,
        )
        keep = getattr(self, _KEEP_ATTR, None)
        if keep is not None and keep.shape[0] == out.shape[0]:
            import torch
            out = torch.where(keep, out, torch.zeros((), dtype = out.dtype, device = out.device))
        return out

    cls = type(
        base.__name__,
        (base,),
        {"__call__": __call__, _KEEP_ATTR: None, "_unsloth_row_keep_cls": True},
    )
    cls.__qualname__ = base.__qualname__
    cls.__module__ = base.__module__
    _KEEP_CLASSES[base] = cls
    return cls


def _cross_modal_attentions(transformer: Any) -> list:
    out = []
    for block in getattr(transformer, "transformer_blocks", None) or ():
        for name in ("audio_to_video_attn", "video_to_audio_attn"):
            attn = getattr(block, name, None)
            if attn is None or getattr(attn, "processor", None) is None:
                return []
            out.append(attn)
    return out


def ensure_row_keep_processors(transformer: Any) -> list:
    """Every a2v / v2a processor of ``transformer`` as its keep-mask subclass (state copied, so a pinned attention
    backend stays); re-wraps one a reset replaced. Empty when the layout is not LTX-2's."""
    attns = _cross_modal_attentions(transformer)
    procs = []
    for attn in attns:
        proc = attn.processor
        if not getattr(type(proc), "_unsloth_row_keep_cls", False):
            new = object.__new__(_keep_class(type(proc)))
            new.__dict__.update(getattr(proc, "__dict__", {}))
            setter = getattr(attn, "set_processor", None)
            if callable(setter):
                setter(new)
            else:
                attn.processor = new
            proc = attn.processor
        procs.append(proc)
    return procs


def _set_keep(procs: list, keep: Any) -> None:
    for proc in procs:
        setattr(proc, _KEEP_ATTR, keep)


# ── the router ───────────────────────────────────────────────────────────────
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
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 -- uncomparable: not the same call
        return False


def _blocks(value: Any) -> tuple:
    return tuple(int(b) for b in (value or ()))


class _Pending:
    __slots__ = ("kind", "inputs", "output")

    def __init__(self, kind: str, inputs: dict, output: tuple):
        self.kind = kind
        self.inputs = inputs
        self.output = output


class FusedGuidanceState:
    """Per render: the pipeline (its guidance flags), the STG blocks it was called with, and the rows owed."""

    def __init__(
        self,
        runner: Any,
        stg_blocks: tuple,
        logger: Any = None,
    ):
        self.runner = runner
        self.stg_blocks = stg_blocks
        self.logger = logger
        self.pending: dict[str, _Pending] = {}
        self.disabled: Optional[str] = None
        self._masks: dict = {}

    # The step's first call (no guidance flag) fuses; the STG and modality calls are answered.
    def call(self, module: Any, base_call: Any, args: tuple, kwargs: dict) -> Any:
        kind = self._kind(args, kwargs)
        if kind == "main":
            self.pending.clear()
            if self.disabled is None:
                fused = self._fused(module, base_call, kwargs)
                if fused is not None:
                    return fused
            return base_call(module, *args, **kwargs)
        if kind in ("stg", "modality"):
            owed = self.pending.pop(kind, None)
            if owed is not None and self._matches(owed.inputs, kwargs):
                FUSED_STATS["served_stg" if kind == "stg" else "served_modality"] += 1
                return owed.output
            if owed is not None:
                FUSED_STATS["misses"] += 1
        return base_call(module, *args, **kwargs)

    def _kind(self, args: tuple, kwargs: dict) -> Optional[str]:
        if args or kwargs.get("return_dict", True):
            return None
        iso = bool(kwargs.get("isolate_modalities", False))
        blocks = _blocks(kwargs.get("spatio_temporal_guidance_blocks"))
        if kwargs.get("perturbation_mask") is not None:
            return None
        if not iso and not blocks:
            return "main"
        if not iso and blocks:
            return "stg" if blocks == self.stg_blocks else None
        if iso and not blocks:
            return "modality"
        return None

    def _passes(self) -> tuple[bool, bool, bool]:
        r = self.runner
        try:
            return (
                bool(r.do_classifier_free_guidance),
                bool(r.do_spatio_temporal_guidance) and bool(self.stg_blocks),
                bool(r.do_modality_isolation_guidance),
            )
        except Exception:  # noqa: BLE001 -- not the LTX-2 pipeline's guidance flags
            return False, False, False

    def _fused(self, module: Any, base_call: Any, kwargs: dict) -> Any:
        import torch

        cfg, stg, mod = self._passes()
        if not (stg or mod):
            return None
        hs = kwargs.get("hidden_states")
        if not isinstance(hs, torch.Tensor) or hs.ndim < 2:
            return None
        rows = int(hs.shape[0])
        if cfg and rows % 2:
            return None
        n = rows // 2 if cfg else rows
        cond = slice(n, rows) if cfg else slice(0, rows)
        first = slice(0, n)
        extra = int(stg) + int(mod)
        # The rows each later pass takes from this call's tensors (per-row: leading dim == rows); the rest pass as is.
        parts: dict = {}
        fused_kwargs: dict = {}
        for key, value in kwargs.items():
            if key in _GUIDANCE_KEYS:
                continue
            if isinstance(value, torch.Tensor) and value.ndim >= 1 and int(value.shape[0]) == rows:
                part = value[first] if (cfg and key in _FIRST_HALF) else value[cond]
                parts[key] = part
                fused_kwargs[key] = torch.cat([value] + [part] * extra, dim = 0)
            else:
                parts[key] = value
                fused_kwargs[key] = value
        total = rows + extra * n
        stg_rows = slice(rows, rows + n) if stg else None
        mod_rows = slice(rows + n * int(stg), total) if mod else None
        procs: list = []
        keep = None
        if mod:
            procs = ensure_row_keep_processors(module)
            if not procs:
                self.disabled = "the denoiser has no a2v / v2a attention processors to mask per row"
                return None
            keep = self._mask("keep", total, mod_rows, hs.device, torch.bool)
        fused_kwargs["isolate_modalities"] = False
        if stg:
            fused_kwargs["spatio_temporal_guidance_blocks"] = list(self.stg_blocks)
            fused_kwargs["perturbation_mask"] = self._mask(
                "stg", total, stg_rows, hs.device, hs.dtype
            )
        else:
            fused_kwargs["spatio_temporal_guidance_blocks"] = None
            fused_kwargs["perturbation_mask"] = None
        _set_keep(procs, keep)
        try:
            out = base_call(module, **fused_kwargs)
        except Exception as exc:  # noqa: BLE001 -- the separate calls still run: a lever, never a failure
            self.disabled = f"{type(exc).__name__}: {exc}"
            FUSED_STATS["fallbacks"] += 1
            if self.logger is not None:
                self.logger.warning(
                    "ltx25.fused_guidance: off for this render (%s)", self.disabled[:300]
                )
            with contextlib.suppress(Exception):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return None
        finally:
            _set_keep(procs, None)
        if not isinstance(out, tuple) or len(out) != 2:
            self.disabled = f"unexpected denoiser output {type(out).__name__}"
            return None
        video, audio = out
        FUSED_STATS["fused_calls"] += 1
        FUSED_STATS["fused_rows"] += total
        if stg:
            self.pending["stg"] = _Pending("stg", parts, (video[stg_rows], audio[stg_rows]))
        if mod:
            self.pending["modality"] = _Pending(
                "modality", parts, (video[mod_rows], audio[mod_rows])
            )
        return (video[:rows], audio[:rows])

    def _mask(self, kind: str, total: int, rows: slice, device: Any, dtype: Any) -> Any:
        import torch

        key = (kind, total, rows.start, rows.stop, str(device), dtype)
        mask = self._masks.get(key)
        if mask is None:
            if kind == "keep":
                mask = torch.ones((total, 1, 1), dtype = torch.bool, device = device)
                mask[rows] = False
            else:
                mask = torch.ones((total,), dtype = dtype, device = device)
                mask[rows] = 0
            self._masks[key] = mask
        return mask

    @staticmethod
    def _matches(expected: dict, kwargs: dict) -> bool:
        for key, value in kwargs.items():
            if key in _GUIDANCE_KEYS:
                continue
            if key not in expected or not _same(expected[key], value):
                return False
        return all(k in kwargs or k in _GUIDANCE_KEYS for k in expected)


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

    cls = type(base.__name__, (base,), {"__call__": __call__, "_unsloth_fused_guidance_cls": True})
    cls.__qualname__ = base.__qualname__
    cls.__module__ = base.__module__
    _ROUTED_CLASSES[base] = cls
    return cls


def decline_reason(runner: Any, transformer: Any) -> Optional[str]:
    if transformer is None or type(transformer).__name__ != _TRANSFORMER_CLS:
        return f"denoiser is {type(transformer).__name__}, not {_TRANSFORMER_CLS}"
    if getattr(type(transformer), "_unsloth_fused_guidance_cls", False):
        return "already routed"
    for name in (
        "do_classifier_free_guidance",
        "do_spatio_temporal_guidance",
        "do_modality_isolation_guidance",
    ):
        if not hasattr(type(runner), name):
            return f"the pipeline has no {name}"
    if getattr(transformer, "is_cache_enabled", False):
        return "a step cache is on (each guidance pass keeps its own cache context)"
    override = transformer.__dict__.get("forward")
    if override is not None and type(override).__name__.endswith("Router"):
        return f"the denoiser forward is routed by {type(override).__name__}"
    return None


def _stg_blocks(runner: Any, call: dict) -> tuple:
    if "spatio_temporal_guidance_blocks" in call:
        return _blocks(call["spatio_temporal_guidance_blocks"])
    try:
        param = inspect.signature(runner.__call__).parameters.get("spatio_temporal_guidance_blocks")
    except (TypeError, ValueError):
        return ()
    if param is None or param.default is inspect.Parameter.empty:
        return ()
    return _blocks(param.default)


@contextlib.contextmanager
def fused_guidance(
    runner: Any,
    call: dict,
    logger: Any = None,
):
    """Around one dev ``runner(**call)``: the guidance passes ride the CFG call. Nothing happens unless the env is on."""
    if not fused_guidance_enabled():
        yield None
        return
    transformer = getattr(runner, "transformer", None)
    reason = decline_reason(runner, transformer)
    if reason is not None:
        FUSED_STATS["declined"] = reason
        if logger is not None:
            logger.info("ltx25.fused_guidance: declined (%s)", reason)
        yield None
        return
    base = type(transformer)
    state = FusedGuidanceState(runner, _stg_blocks(runner, call), logger)
    FUSED_STATS["renders"] += 1
    transformer.__class__ = _routed_class(base)
    transformer.__dict__[_STATE_ATTR] = state
    try:
        yield state
    finally:
        transformer.__dict__.pop(_STATE_ATTR, None)
        state.pending.clear()
        if type(transformer) is _ROUTED_CLASSES.get(base):
            transformer.__class__ = base
