# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tensorwise fp8 GEMM at scale 1, then row/column scales in fp32; UNSLOTH_DIFFUSION_FP8_UNIT_SCALE=0 is off."""

from __future__ import annotations

import os
import time
from typing import Any, Optional
from .diffusion_compiling import is_compiling as _thread_compiling

UNIT_SCALE_ENV = "UNSLOTH_DIFFUSION_FP8_UNIT_SCALE"
MIN_ROWS_ENV = "UNSLOTH_DIFFUSION_FP8_UNIT_SCALE_MIN_ROWS"
# On sm_89, row-wise scaling is slower than unit-scale from about this many rows.
_DEFAULT_MIN_ROWS = 256
_TRITON_RETRY_S = 30.0
_EAGER_EPILOGUE_ELEMS = 1 << 24
_OFF_WORDS = ("0", "off", "false", "no", "none")
_ON_WORDS = ("1", "on", "true", "yes", "force")
FALLBACK_WORD = "fallback"
_ADA_CAPS = ((8, 9),)
_FP8_MIN_CAP = (8, 9)

_COUNTS = {"unit_scale": 0, "rowwise": 0, "triton_gemm": 0}
_STATE: dict = {
    "installed": False,
    "orig": None,
    "caps": {},
    "qualifying": frozenset(),
    "fallback": frozenset(),
    "fp32_acc": frozenset(),
    "acc_deferred": frozenset(),
    "forced_fallback": False,
    "triton_eager": frozenset(),
    "triton_compiled": frozenset(),
    # (card, output dtype, fast accumulate) that traced calls send to the kernel; frozen at install.
    "triton_kinds": frozenset(),
    "triton_pending": None,
}
# device index -> True (row-wise runs), False (only tensorwise runs), None (neither / unknown).
_ROWWISE: dict = {}
# Set only in the scheme probe child: skips the fused GEMM self-check; serving still runs it.
_PROBE_CHILD = False


def _mode() -> str:
    v = (os.environ.get(UNIT_SCALE_ENV) or "").strip().lower()
    if v in _OFF_WORDS:
        return "off"
    if v in _ON_WORDS:
        return "force"
    if v == FALLBACK_WORD:
        return FALLBACK_WORD
    return "auto"


def _min_rows() -> int:
    try:
        return max(1, int(os.environ.get(MIN_ROWS_ENV, "") or _DEFAULT_MIN_ROWS))
    except ValueError:
        return _DEFAULT_MIN_ROWS


def _compiling() -> bool:
    # A module global mutated inside a traced region makes Dynamo guard on it and recompile.
    try:
        return _thread_compiling()
    except Exception:  # noqa: BLE001 - no torch.compiler: nothing is being traced
        return False


def _traced(t: Any) -> bool:
    """Also True under AOTAutograd tracing, which is_compiling() misses; never trace the eager chunk loop."""
    if _compiling():
        return True
    try:
        from torch._subclasses.fake_tensor import is_fake
        return bool(is_fake(t))
    except Exception:  # noqa: BLE001 - no fake-tensor API: nothing traces at dispatch level
        return False


_ONES: dict = {}


def unit_scale(t: Any) -> Any:
    """The 1.0 of a tensorwise GEMM on t's device, kept: a DGX Spark (CPU and GPU share memory) reads a scalar scale
    when the product is called, so a scalar the GPU has yet to fill gives garbage."""
    import torch

    device = t.device
    if _traced(t):
        return torch.ones((), device = device, dtype = torch.float32)
    one = _ONES.get(device)
    if one is None:
        # A normal tensor even when first asked for in inference mode: training saves it for backward.
        with torch.inference_mode(False):
            one = torch.ones((), device = device, dtype = torch.float32)
        if one.is_cuda:
            from .diffusion_fp8_act_quant import capturing
            if capturing(
                device
            ):  # no host sync inside a CUDA graph, and its memory pool is not ours to keep
                return one
            torch.cuda.synchronize(device)
        _ONES[device] = one
    return one


def _scale_epilogue(
    acc: Any, a_scale: Any, b_scale: Any, bias: Optional[Any], output_dtype: Any
) -> Any:
    """fp32 math, rounded once to output_dtype; eager row chunks are bitwise identical and bound peak memory."""
    import torch

    if _traced(acc):
        out = acc * a_scale.float()
        out.mul_(b_scale.float())
        if bias is not None:
            out.add_(bias.float())
        return out.to(output_dtype)
    sa, sb = a_scale.float(), b_scale.float()
    bf = bias.float() if bias is not None else None
    rows = int(acc.shape[0])
    step = max(1, _EAGER_EPILOGUE_ELEMS // max(1, int(acc.shape[1])))
    out = acc if acc.dtype == output_dtype else torch.empty_like(acc, dtype = output_dtype)
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        tmp = acc[start:stop] * sa[start:stop]
        tmp.mul_(sb)
        if bf is not None:
            tmp.add_(bf)
        out[start:stop].copy_(tmp)
        del tmp
    return out


def can_engage(fast_accum: Optional[bool]) -> bool:
    return _mode() in ("force", FALLBACK_WORD) or fast_accum is not True


def stats() -> dict:
    return {**_COUNTS, "installed": bool(_STATE["installed"])}


_UNSUPPORTED_WORDS = (
    "not currently supported",
    "not supported",
    "unsupported",
    "is only supported",
    # torch 2.10 sends sm_12x row-wise scales to cuBLASLt, which refuses them.
    "cublas_status_not_supported",
)


def _is_unsupported(exc: BaseException) -> bool:
    if _is_oom(exc):
        return False
    return isinstance(exc, (RuntimeError, NotImplementedError)) and any(
        w in str(exc).lower() for w in _UNSUPPORTED_WORDS
    )


def _is_oom(exc: BaseException) -> bool:
    try:
        import torch
        named = tuple(
            t
            for t in (
                getattr(torch, "OutOfMemoryError", None),
                getattr(torch.cuda, "OutOfMemoryError", None),
            )
            if isinstance(t, type)
        )
        if named and isinstance(exc, named):
            return True
    except Exception:  # noqa: BLE001
        pass
    return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()


def _probe_rowwise(index: int) -> Optional[bool]:
    import torch

    if not torch.cuda.is_available() or not hasattr(torch, "_scaled_mm"):
        return None

    def gemm(scale_a: Any, scale_b: Any) -> bool:
        out = torch._scaled_mm(a, a.t(), scale_a = scale_a, scale_b = scale_b, out_dtype = torch.bfloat16)
        out = out[0] if isinstance(out, tuple) else out  # torch < 2.5 returns (out, amax)
        return bool(torch.isfinite(out).all().item()) and float(out[0, 0]) == 32.0

    dev = f"cuda:{index}"
    try:
        a = torch.ones((16, 32), device = dev).to(torch.float8_e4m3fn)
        one = torch.ones((), device = dev, dtype = torch.float32)
        if not gemm(one, one):
            return None
    except Exception:  # noqa: BLE001 - no tensorwise fp8 GEMM, or no memory for it: nothing proven
        return None
    try:
        rows = torch.ones((16, 1), device = dev, dtype = torch.float32)
        cols = torch.ones((1, 16), device = dev, dtype = torch.float32)
        return True if gemm(rows, cols) else None
    except Exception as exc:  # noqa: BLE001
        return False if _is_unsupported(exc) else None


_PERSIST: list = []


def _namespace() -> Any:
    if not _PERSIST:
        try:
            from .diffusion_probe_cache import Namespace
            _PERSIST.append(
                Namespace(
                    "fp8_rowwise", ("diffusion_fp8_unit_scale.py", "diffusion_modelopt_fp8.py")
                )
            )
        except Exception:  # noqa: BLE001 - no cache: probe per process
            _PERSIST.append(None)
    return _PERSIST[0]


def _persisted_rowwise(index: int) -> Optional[bool]:
    ns = _namespace()
    try:
        found = ns.get(f"cuda:{index}", "rowwise") if ns is not None else None
    except Exception:  # noqa: BLE001 - a miss, never an error
        return None
    return found if isinstance(found, bool) else None


def _persist_rowwise(index: int, verdict: bool) -> None:
    ns = _namespace()
    try:
        if ns is not None:
            ns.put(f"cuda:{index}", "rowwise", bool(verdict))
    except Exception:  # noqa: BLE001 - a cache write never fails a load
        pass


def _has_context(index: int) -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available() and torch._C._cuda_hasPrimaryContext(index))
    except Exception:  # noqa: BLE001
        return False


def _probe_refused() -> bool:
    """An fp8 GEMM on ROCm or a stubbed torchao proves nothing and may not fail cleanly."""
    try:
        from core._torchao_stub import is_stubbed, torch_is_rocm
        return bool(torch_is_rocm() or is_stubbed("torchao"))
    except Exception:  # noqa: BLE001 - cannot tell: do not probe
        return True


def _current_device() -> Optional[int]:
    try:
        import torch
        return int(torch.cuda.current_device())
    except Exception:  # noqa: BLE001
        return None


def rowwise_verdicts(caps: dict) -> dict:
    """Probes only cards in use, so no CUDA context opens on an untouched card."""
    out: dict = {}
    if _probe_refused():
        return out
    unknown = []
    for index, cap in caps.items():
        if tuple(cap) < _FP8_MIN_CAP:
            continue
        if index in _ROWWISE:
            out[index] = _ROWWISE[index]
            continue
        persisted = _persisted_rowwise(index)
        if persisted is not None:
            out[index] = _ROWWISE[index] = persisted
            continue
        unknown.append(index)
    probe = [i for i in unknown if _has_context(i)]
    if not probe and not any(_has_context(i) for i in caps):
        current = _current_device()
        probe = [current] if current in unknown else []
    for index in probe:
        try:
            verdict = _probe_rowwise(index)
        except Exception:  # noqa: BLE001 - an unprobeable card keeps torchao's own path
            verdict = None
        out[index] = verdict
        if verdict is not None:
            _ROWWISE[index] = verdict
            _persist_rowwise(index, verdict)
    return out


_FP32_OUT: dict = {}


def _fp32_out_runs(index: int) -> bool:
    """An OOM answers False uncached: it says nothing about the card."""
    if index not in _FP32_OUT:
        ok = False
        try:
            import torch

            dev = f"cuda:{index}"
            a = torch.ones((16, 32), device = dev).to(torch.float8_e4m3fn)
            one = torch.ones((), device = dev, dtype = torch.float32)
            out = torch._scaled_mm(a, a.t(), scale_a = one, scale_b = one, out_dtype = torch.float32)
            out = out[0] if isinstance(out, tuple) else out
            ok = out.dtype == torch.float32 and float(out[0, 0]) == 32.0
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                return False
            ok = False
        _FP32_OUT[index] = ok
    return _FP32_OUT[index]


def fallback_cards() -> frozenset:
    return frozenset(_STATE["fallback"]) if _STATE["installed"] else frozenset()


def gemm_path(device_index: Optional[int] = None) -> dict:
    try:
        cards = fallback_cards()
        index = device_index if device_index is not None else (min(cards) if cards else None)
        rowwise = _ROWWISE.get(index) if index is not None else None
        if index is not None and index in cards:
            path = "unit_scale_fallback"
            reason = (
                f"{UNIT_SCALE_ENV}=fallback"
                if _STATE.get("forced_fallback")
                else "this torch build has no row-wise fp8 _scaled_mm on this card: tensorwise GEMM + row/column "
                "scale epilogue"
            )
        elif _STATE["installed"] and index is not None and index in _STATE["qualifying"]:
            path = "unit_scale_or_rowwise"
            reason = "precise accumulate runs the unit-scale GEMM from the row threshold; fast accumulate stays row-wise"
        else:
            path = "torchao_rowwise"
            reason = "torchao row-wise _scaled_mm"
        return {
            "path": path,
            "reason": reason,
            "device_index": index,
            "rowwise_kernel": rowwise,
            "accumulator": (
                ("fp32" if index in _STATE["fp32_acc"] else "bf16")
                if path != "torchao_rowwise"
                else None
            ),
            "calls": dict(_COUNTS),
            "triton_gemm": _triton_status(index) if path == "unit_scale_fallback" else None,
        }
    except Exception:  # noqa: BLE001 - status must never fail
        return {"path": None}


_CACHE_TAG_PREFIX = "unsloth_fp8_unit_scale="


def _triton_status(index: Any) -> dict:
    eager = index in _STATE["triton_eager"]
    fast = precise = False
    if eager:
        from . import diffusion_fp8_triton_gemm as tg
        import torch

        fast = tg.accurate(index, torch.bfloat16, True)
        precise = tg.accurate(index, torch.bfloat16, False)
    return {
        "eager": eager,
        "compiled": index in _STATE["triton_compiled"],
        "fast_accumulate": bool(fast),
        "precise_accumulate": bool(precise),
        "compiled_kinds": _kind_names(k for k in _STATE["triton_kinds"] if k[0] == index),
    }


def _kind_names(kinds: Any) -> list:
    out = []
    for index, dtype, fast in kinds:
        short = {"bfloat16": "bf16", "float16": "fp16"}.get(
            str(dtype).replace("torch.", ""), str(dtype)
        )
        out.append(f"{index}{short}{'f' if fast else 'p'}")
    return sorted(out)


def _set_compile_cache_tag(tag: Optional[str]) -> None:
    """The patch leaves the Dynamo graph identical, so untagged caches would be reused across it."""
    try:
        import torch.compiler.config as _cc
    except Exception:  # noqa: BLE001 - torch without compiler config: no persistent compile cache to split
        return
    if not isinstance(getattr(_cc, "cache_key_tag", None), str):
        return
    from .diffusion_compile_config import set_compile_cache_tag

    try:
        set_compile_cache_tag(_CACHE_TAG_PREFIX, tag)
    except Exception:  # noqa: BLE001
        pass


def _device_caps() -> dict:
    import torch

    caps = {}
    try:
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                caps[i] = tuple(torch.cuda.get_device_capability(i))
    except Exception:  # noqa: BLE001 - no CUDA runtime: nothing qualifies
        return {}
    return caps


def _triton_cards(
    in_use: frozenset,
    caps: dict,
    logger: Any = None,
) -> tuple:
    """Compiled kinds hold self-checked dtypes only: no check can run inside a trace."""
    none = (frozenset(), frozenset(), frozenset(), None)
    if not in_use or _PROBE_CHILD:
        return none
    try:
        from core._torchao_stub import torch_is_rocm
        if torch_is_rocm():
            return none
        from . import diffusion_fp8_triton_gemm as tg
    except Exception:  # noqa: BLE001 - cannot tell / no module: the tensorwise fallback
        return none
    if not tg.enabled() or not tg.available():
        return none
    import torch

    eager, kinds = set(), set()
    for index in sorted(in_use):
        run_eager, run_compiled = tg.card_paths(caps.get(index, ()))
        if not run_eager or not tg.verify(index, torch.bfloat16):
            continue
        eager.add(index)
        tg.verify_accuracy(index)
        if run_compiled and tg.traced_available():
            for dtype in (torch.bfloat16, torch.float16):
                for fast in (True, False):
                    if tg.verified(index, dtype) and tg.accurate(index, dtype, fast):
                        kinds.add((index, dtype, fast))
    compiled = {k[0] for k in kinds}
    failed = tg.describe()["failed"]
    if logger is not None and (eager or failed):
        try:
            logger.info(
                "fp8: fused Triton row-wise GEMM on cuda:%s (compiled: %s; accuracy-checked kinds: %s; %s=0 "
                "disables)%s",
                ",".join(str(i) for i in sorted(eager)) or "-",
                ",".join(_kind_names(kinds)) or "-",
                {i: _triton_status_kinds(tg, i) for i in sorted(eager)},
                tg.ENV,
                f"; kept the tensorwise fallback: {failed}" if failed else "",
            )
        except Exception:  # noqa: BLE001
            pass
    return frozenset(eager), frozenset(compiled), frozenset(kinds), tg


def _triton_status_kinds(tg: Any, index: Any) -> str:
    import torch
    names = [
        f"{short}:{'fast' if fast else 'precise'}"
        for dtype, short in ((torch.bfloat16, "bf16"), (torch.float16, "fp16"))
        for fast in (True, False)
        if tg.accurate(index, dtype, fast)
    ]
    return "+".join(names) or "none"


def shift_weights_for_short_sums(pipe: Any, logger: Any = None) -> int:
    """Host-copied weights are skipped: a later pin restores their unshifted codes."""
    cards = _STATE.get("triton_acc16") or ()
    if not cards:
        return 0
    try:
        from . import diffusion_fp8_triton_gemm as tg

        parts = [
            c
            for c in dict(getattr(pipe, "components", None) or {}).values()
            if hasattr(c, "modules")
        ]
        from .diffusion_memory import host_copied_ids

        n = tg.shift_weights((m for c in parts for m in c.modules()), cards, host_copied_ids(parts))
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning("fp8: weights not prepared for short sums: %s", exc)
        return 0
    if logger is not None:
        logger.info("fp8: %d weight(s) prepared for short fp16 sums", n)
    return n


def install(logger: Any = None, *, fast_accum: Optional[bool] = None) -> bool:
    if _STATE["installed"]:
        # A card first used after install may need a dispatcher rebuild.
        if _STATE["orig"] is not None:
            pending = _STATE["triton_pending"]
            if any(_has_context(i) for i in _STATE["acc_deferred"]):
                uninstall()
            elif pending is not None and (
                pending["eager"] or pending["accuracy"] or pending["resolved"]
            ):
                uninstall()
            elif _mode() == "auto" and not _STATE["forced_fallback"]:
                caps_now = _device_caps()
                missing = {i for i, ok in rowwise_verdicts(caps_now).items() if ok is False}
                if missing - set(_STATE["fallback"]):
                    uninstall()
        if _STATE["installed"]:
            from .diffusion_compile_config import apply
            apply()
            return True
    mode = _mode()
    if mode == "off":
        return False
    caps = _device_caps()
    forced_fallback = mode == FALLBACK_WORD
    if forced_fallback:
        fallback = frozenset(i for i, c in caps.items() if tuple(c) >= _FP8_MIN_CAP)
    else:
        fallback = frozenset(i for i, ok in rowwise_verdicts(caps).items() if ok is False)
    if not fallback and not can_engage(fast_accum):
        return False
    if mode == "auto" and not fallback and not any(c in _ADA_CAPS for c in caps.values()):
        return False
    try:
        from torchao.quantization.quantize_.workflows.float8 import float8_tensor as _f8t
    except Exception:  # noqa: BLE001 - torchao absent / stubbed / moved
        return False
    orig = getattr(_f8t, "addmm_float8_unwrapped_inference", None)
    if (
        orig is None or not callable(orig) or isinstance(orig, type)
    ):  # a torchao stub's sentinel class
        return False
    if getattr(orig, "_unsloth_unit_scale", False):
        _STATE.update(installed = True)
        return True
    min_rows = _min_rows()
    force = mode == "force"
    qualifying = frozenset(i for i, c in caps.items() if force or c in _ADA_CAPS) | fallback

    import torch

    unit_out_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    # Fallback cards use fp32 GEMM output, avoiding bf16 rounding before the scales; sm_89 keeps bf16.
    in_use = frozenset(i for i in fallback if _has_context(i))
    if not in_use and not any(_has_context(i) for i in caps):
        in_use = fallback & {_current_device()}
    fp32_acc = frozenset(i for i in sorted(in_use) if _fp32_out_runs(i))
    acc_deferred = fallback - in_use
    try:
        triton_eager, triton_compiled, triton_kinds, tg = _triton_cards(in_use, caps, logger)
    except Exception:  # noqa: BLE001 - the fused kernel is optional: the tensorwise route stays
        triton_eager, triton_compiled, triton_kinds, tg = (
            frozenset(),
            frozenset(),
            frozenset(),
            None,
        )
    triton_acc16 = frozenset()
    if tg is not None:
        triton_acc16 = frozenset(i for i in sorted(triton_compiled) if tg.verify_acc16(i))
        if logger is not None and triton_acc16:
            logger.info(
                "fp8: short fp16 sums on cuda:%s (%s=0 disables)",
                ",".join(str(i) for i in sorted(triton_acc16)),
                tg.ACC16_ENV,
            )
    # Eager calls read this set live; traced calls read only the install-time kinds.
    live_eager = set(triton_eager)
    pending = {"eager": set(), "accuracy": set(), "next": {}, "resolved": False}
    if tg is not None:
        try:
            for index in sorted(in_use):
                if index not in triton_eager:
                    if tg.card_paths(caps.get(index, ()))[0] and tg.check_pending(
                        index, torch.bfloat16
                    ):
                        pending["eager"].add(index)
                elif tg.accuracy_pending(index):
                    pending["accuracy"].add(index)
        except Exception:  # noqa: BLE001 - nothing to retry then
            pending["eager"].clear()
            pending["accuracy"].clear()

    def retry_pending(index: Any, device: Any) -> None:
        # Never inside a CUDA graph capture: the checks sync the host.
        now = time.monotonic()
        if now < pending["next"].get(index, 0.0) or tg._capturing(device):
            return
        pending["next"][index] = now + _TRITON_RETRY_S
        try:
            if index in pending["eager"]:
                if tg.verify(index, torch.bfloat16):
                    pending["eager"].discard(index)
                    live_eager.add(index)
                    pending["resolved"] = True
                    if tg.accuracy_pending(index):
                        pending["accuracy"].add(index)
                elif not tg.check_pending(index, torch.bfloat16):
                    pending["eager"].discard(index)
            if index in pending["accuracy"]:
                if tg.verify_accuracy(index):
                    pending["accuracy"].discard(index)
                    pending["resolved"] = True
                elif not tg.accuracy_pending(index):
                    pending["accuracy"].discard(index)
        except Exception:  # noqa: BLE001 - the retry is optional: the tensorwise route stays
            pending["eager"].discard(index)
            pending["accuracy"].discard(index)
        if logger is not None and pending["resolved"]:
            try:
                logger.info(
                    "fp8: deferred fused Triton GEMM check passed on cuda:%s (eager now; accuracy-checked kinds: "
                    "%s); compiled graphs take it from the next load",
                    index,
                    _triton_status_kinds(tg, index),
                )
            except Exception:  # noqa: BLE001
                pass

    def addmm_float8_unwrapped_inference(
        a_data: Any,
        a_scale: Any,
        b_data: Any,
        b_scale: Any,
        output_dtype: Any,
        output_scale: Optional[Any] = None,
        bias: Optional[Any] = None,
        use_fast_accum: bool = False,
    ) -> Any:
        missing = a_data.device.type == "cuda" and a_data.device.index in fallback
        if missing and output_scale is None and tg is not None:
            index = a_data.device.index
            if _traced(a_data):
                if (
                    (index, output_dtype, bool(use_fast_accum)) in triton_kinds
                    and tg.eligible(a_data, a_scale, b_data, b_scale, bias, output_dtype)
                    and not tg.card_failed(index)
                ):
                    short = (
                        {"acc16": True}
                        if index in triton_acc16
                        and output_dtype == torch.bfloat16
                        and tg.acc16_eligible(a_data)
                        else {}
                    )
                    return tg.traced_gemm(
                        a_data,
                        a_scale,
                        b_data,
                        b_scale,
                        bias,
                        output_dtype,
                        fast_accum = bool(use_fast_accum),
                        acc_fp32 = index in fp32_acc,
                        **short,
                    )
            else:
                if index in pending["eager"] or index in pending["accuracy"]:
                    retry_pending(index, a_data.device)
                if (
                    index in live_eager
                    and tg.accurate(index, output_dtype, use_fast_accum)
                    and tg.eligible(a_data, a_scale, b_data, b_scale, bias, output_dtype)
                ):
                    short = (
                        {"acc16": True}
                        if index in triton_acc16
                        and output_dtype == torch.bfloat16
                        and tg.acc16_eligible(a_data)
                        and tg.acc16_ready(a_data, b_data.t())
                        else {}
                    )
                    out = tg.eager_gemm(
                        a_data, a_scale, b_data, b_scale, bias, output_dtype, **short
                    )
                    if out is not None:
                        _COUNTS["triton_gemm"] += 1
                        return out
        if (
            (missing or force or not use_fast_accum)
            and output_scale is None
            and (output_dtype in unit_out_dtypes if missing else output_dtype == torch.bfloat16)
            and a_data.device.type == "cuda"
            and a_data.device.index in qualifying
            and a_data.dim() == 2
            and b_data.dim() == 2
            and a_scale.dim() == 2
            and b_scale.dim() == 2
            and a_scale.shape[1] == 1
            and b_scale.shape[0] == 1
            and a_scale.shape[0] == a_data.shape[0]
            and b_scale.shape[1] == b_data.shape[1]
            and (missing or a_data.shape[0] >= min_rows)
        ):
            if not _compiling():
                _COUNTS["unit_scale"] += 1
            one = unit_scale(a_data)
            acc = torch._scaled_mm(
                a_data,
                b_data,
                scale_a = one,
                scale_b = one,
                out_dtype = torch.float32 if a_data.device.index in fp32_acc else torch.bfloat16,
                use_fast_accum = use_fast_accum,
            )
            if isinstance(acc, tuple):
                acc = acc[0]
            return _scale_epilogue(acc, a_scale, b_scale, bias, output_dtype)
        if not _compiling():
            _COUNTS["rowwise"] += 1
        return orig(
            a_data,
            a_scale,
            b_data,
            b_scale,
            output_dtype,
            output_scale = output_scale,
            bias = bias,
            use_fast_accum = use_fast_accum,
        )

    addmm_float8_unwrapped_inference._unsloth_unit_scale = True  # type: ignore[attr-defined]
    addmm_float8_unwrapped_inference._unsloth_orig = orig  # type: ignore[attr-defined]
    _f8t.addmm_float8_unwrapped_inference = addmm_float8_unwrapped_inference
    _STATE.update(
        installed = True,
        orig = orig,
        caps = caps,
        qualifying = qualifying,
        fallback = fallback,
        fp32_acc = fp32_acc,
        acc_deferred = acc_deferred,
        forced_fallback = forced_fallback,
        triton_eager = live_eager,
        triton_compiled = triton_compiled,
        triton_kinds = triton_kinds,
        triton_acc16 = triton_acc16,
        triton_pending = pending,
    )
    # "+" between cards: "," and ";" separate whole tags in cache_key_tag.
    missing_tag = (
        f":rowwise-missing={'+'.join(str(i) for i in sorted(fallback))}"
        f":acc32={'+'.join(str(i) for i in sorted(fp32_acc))}"
        if fallback
        else ""
    )
    # FX / AOT caches key the fused kernel's op by name, not source.
    if triton_compiled:
        missing_tag += (
            f":gemm=triton-{'+'.join(str(i) for i in sorted(triton_compiled))}-{tg.source_digest()}"
        )
        missing_tag += f":kinds={'+'.join(_kind_names(triton_kinds))}"
        if triton_acc16:
            missing_tag += f":shortw={'+'.join(str(i) for i in sorted(triton_acc16))}-{tg._ACC16_K}"
    _set_compile_cache_tag(f"{min_rows}{':force' if force else ''}{missing_tag}")
    if logger is not None:
        try:
            if fallback:
                logger.warning(
                    "fp8: no row-wise fp8 _scaled_mm on cuda:%s (%s); running fp8 as a tensorwise GEMM + row/column "
                    "scale epilogue there (every row count, fast accumulate allowed)",
                    ",".join(str(i) for i in sorted(fallback)),
                    f"{UNIT_SCALE_ENV}=fallback" if forced_fallback else "probe",
                )
            if force or qualifying - fallback:
                logger.info(
                    "fp8: unit-scale GEMM + row/column scale epilogue on %s (rows >= %d, %s=0 disables)",
                    "every CUDA device" if force else "sm_89 precise accumulate",
                    min_rows,
                    UNIT_SCALE_ENV,
                )
        except Exception:  # noqa: BLE001
            pass
    return True


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    try:
        from torchao.quantization.quantize_.workflows.float8 import float8_tensor as _f8t
        if _STATE["orig"] is not None:
            _f8t.addmm_float8_unwrapped_inference = _STATE["orig"]
    finally:
        _STATE.update(
            installed = False,
            orig = None,
            caps = {},
            qualifying = frozenset(),
            fallback = frozenset(),
            fp32_acc = frozenset(),
            acc_deferred = frozenset(),
            forced_fallback = False,
            triton_eager = frozenset(),
            triton_compiled = frozenset(),
            triton_kinds = frozenset(),
            triton_acc16 = frozenset(),
            triton_pending = None,
        )
        _set_compile_cache_tag(None)
