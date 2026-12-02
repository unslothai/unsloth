# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Measured per-card denoiser precision for Auto.

Nothing here runs on a load or a request. After an Auto pipeline load, while Studio is idle (no generation or load
running or queued, no render, no deferred CUTLASS race; the same signals the settle-GC and deferred CUTLASS checks
use), a low-priority thread times the model's own dense GEMM shapes in bf16 and in the formats Auto could pick on this
card (int8 with the family's ConvRot rotation and Studio's int8 GEMM, fp8; native int8 vs fp16 on Turing), each built
through the same ``quantize_transformer`` call a runtime load makes and compiled as the denoiser runs. A request
arriving aborts the arm in flight, which re-runs in the next idle spell. The verdict is persisted per card, driver,
toolchain, kernel sources and shape set (``diffusion_probe_cache.Namespace``); the NEXT load reads it before planning
(a lookup, never a measurement), so a first load keeps today's pick and pays nothing.

What a verdict decides, and only under Auto:
  - bf16 is kept (when it fits resident, through the existing bf16-when-resident rule) if every quantized format
    measured slower than bf16 by more than the margin;
  - fp8 moves ahead of int8 if it measured well ahead and the family's fp8 output passed the accuracy gate;
  - otherwise the ladder's own order stands, so int8 stays first wherever it is not measured slower.
Explicit picks never read it. ``UNSLOTH_DIFFUSION_PRECISION_RACE=0`` turns it off (``force`` re-measures)."""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

RACE_ENV = "UNSLOTH_DIFFUSION_PRECISION_RACE"
BUDGET_ENV = "UNSLOTH_DIFFUSION_PRECISION_RACE_BUDGET_MS"
# Force eager arms (diagnostic); unset, the arms are compiled whenever the load's denoiser would be.
EAGER_ENV = "UNSLOTH_DIFFUSION_PRECISION_RACE_EAGER"
# Wall clock for the whole race (build, quantize, compile, first-call kernel JIT, timing). Paid once per card,
# toolchain and model (the verdict is persisted); every later load reads it in well under a millisecond.
DEFAULT_BUDGET_MS = 30000.0
# A format must beat the incumbent by this fraction: inside it the ladder's order stands.
MARGIN = 0.05
# fp8 over int8 needs a wider lead: the race times single Linears, and int8's block-level fusions (ConvRot producer,
# SwiGLU, CUTLASS step races) only show in a whole step, so a thin per-GEMM fp8 lead is not enough to change format.
FP8_OVER_INT8_MARGIN = 0.15
# Rows per GEMM: the 4096 latent tokens of a 1024x1024 image (8x VAE, 2x2 patches).
DEFAULT_TOKENS = 4096
# Distinct (name, shape) groups timed, heaviest first; the rest of the step is scaled from them.
MAX_GROUPS = 8
TIMED_REPS = 7
# Text-stream Linears (dual-stream DiTs) run on the prompt's rows, not the image's.
TEXT_TOKENS = 512
_TEXT_STREAM_NAME_TOKENS = (
    "context",
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
    "txt",
)

BF16 = "bf16"
INT8 = "int8"
FP8 = "fp8"
RACED_FORMATS = (INT8, FP8)

# Families whose int8 runtime runs a family-specific fused kernel the per-GEMM race does not model, measured faster
# than bf16 end to end where the generic int8 GEMM loses (Qwen-Image-2.1's fused int8 SwiGLU MLP on B200: int8 0.0431
# vs bf16 ~0.058 s/step): no race, the ladder stands.
_UNMODELLED_FUSED_FAMILIES = frozenset({"qwen-image-2.1"})

# Capabilities where the race is measured and reported (``resolved.transformer_quant.measured``) but does not change
# Auto's pick yet: no GPU run has checked it there (A100 / sm_80: Colab had no A100 for the validation run).
_ADVISORY_CAPS = frozenset({(8, 0)})


class RaceAborted(Exception):
    """A request arrived: the arm in flight is dropped and re-run in a later idle spell."""


STATUS_MEASURED = "measured"
STATUS_BUDGET = "budget"
STATUS_ERROR = "error"

# Verdict sources: any of these changing re-measures (diffusion_probe_cache adds card, driver, torch, triton, env).
_SOURCES = (
    "diffusion_precision_race.py",
    "diffusion_transformer_quant.py",
    "diffusion_int8_gemm.py",
    "diffusion_int8_cutlass.py",
    "diffusion_convrot.py",
    "diffusion_convrot_quant.py",
    "diffusion_fp8_unit_scale.py",
    "diffusion_fp8_triton_gemm.py",
    "diffusion_native_quant.py",
)
_FORMAT_VERSION = 2
_NAMESPACE: Any = None
_LOCK = threading.Lock()
# (card, family) -> PrecisionVerdict of the latest load on that card: the non-allocating readers ask this.
_ACTIVE: dict[tuple[str, str], "PrecisionVerdict"] = {}


def race_mode() -> str:
    """'off', 'force' (ignore the persisted verdict) or 'auto'."""
    raw = (os.environ.get(RACE_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "off"
    if raw == "force":
        return "force"
    return "auto"


def race_enabled() -> bool:
    return race_mode() != "off"


def budget_ms() -> float:
    try:
        value = float(os.environ.get(BUDGET_ENV) or DEFAULT_BUDGET_MS)
    except ValueError:
        return DEFAULT_BUDGET_MS
    return value if value > 0 else DEFAULT_BUDGET_MS


@dataclass(frozen = True)
class GemmGroup:
    """Linears sharing a name pattern and shape: one is timed, ``count`` of them run per step."""

    fqn: str
    in_features: int
    out_features: int
    count: int
    bias: bool = False
    text: bool = False

    def rows(self, tokens: int) -> int:
        return min(int(tokens), TEXT_TOKENS) if self.text else int(tokens)

    @property
    def flops(self) -> int:
        # Relative weight only: text-stream rows are a fixed fraction of the image's.
        share = TEXT_TOKENS / DEFAULT_TOKENS if self.text else 1.0
        return int(int(self.in_features) * int(self.out_features) * int(self.count) * share)


@dataclass
class PrecisionVerdict:
    status: str
    times_ms: dict[str, float] = field(default_factory = dict)
    tokens: int = DEFAULT_TOKENS
    coverage: float = 1.0
    elapsed_ms: float = 0.0
    card_name: str = ""
    error: Optional[str] = None
    cached: bool = False
    # Measured and reported, but not applied: this card class has no GPU evidence for the race yet.
    advisory: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "times_ms": {k: round(float(v), 4) for k, v in self.times_ms.items()},
            "tokens": int(self.tokens),
            "coverage": round(float(self.coverage), 4),
            "elapsed_ms": round(float(self.elapsed_ms), 1),
            "card_name": self.card_name,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Optional["PrecisionVerdict"]:
        if not isinstance(data, dict) or data.get("status") != STATUS_MEASURED:
            return None
        times = data.get("times_ms")
        if not isinstance(times, dict):
            return None
        try:
            parsed = {str(k): float(v) for k, v in times.items() if float(v) > 0}
        except (TypeError, ValueError):
            return None
        if BF16 not in parsed:
            return None
        return cls(
            status = STATUS_MEASURED,
            times_ms = parsed,
            tokens = int(data.get("tokens") or DEFAULT_TOKENS),
            coverage = float(data.get("coverage") or 1.0),
            elapsed_ms = float(data.get("elapsed_ms") or 0.0),
            card_name = str(data.get("card_name") or ""),
            cached = True,
        )


@dataclass(frozen = True)
class PrecisionDecision:
    """``keep_bf16``: Auto keeps bf16 (when it fits); ``first``: the scheme moved to the head of the ladder."""

    keep_bf16: bool = False
    first: Optional[str] = None
    reason: Optional[str] = None


def _fmt_ms(value: float) -> str:
    return f"{value:.2f} ms"


def decide(
    times_ms: dict[str, float],
    order: tuple[str, ...],
    *,
    fp8_gate: bool,
    margin: float = MARGIN,
    card: str = "this GPU",
    dense: str = BF16,
) -> PrecisionDecision:
    """Pure: the Auto change a measured verdict justifies, or an empty decision (the ladder's order stands).

    ``order`` is the ladder's auto order on this card (smoke probe already applied); its head is the incumbent.
    bf16 wins only when it beats EVERY raced format the ladder offers by ``margin``; fp8 jumps int8 only when the
    family's fp8 output passed the accuracy gate and fp8 beats int8 by ``margin``. ``dense`` names the unquantized
    arm in the reason (fp16 on a Turing card); its timing is always filed under ``bf16``."""
    # An unraced head (a gated nvfp4 row) was chosen on other evidence: the race does not overrule it.
    if not order or order[0] not in RACED_FORMATS:
        return PrecisionDecision()
    order = tuple(s for s in order if s in RACED_FORMATS)
    head = order[0]
    bf16 = times_ms.get(BF16)
    head_ms = times_ms.get(head)
    if bf16 is None or head_ms is None or bf16 <= 0 or head_ms <= 0:
        return PrecisionDecision()
    measured = {s: times_ms[s] for s in order if times_ms.get(s, 0) > 0}
    if measured and all(bf16 * (1.0 + margin) < t for t in measured.values()):
        parts = ", ".join(f"{s} {_fmt_ms(t)}" for s, t in measured.items())
        return PrecisionDecision(
            keep_bf16 = True,
            reason = (
                f"{dense} kept: measured faster than {'/'.join(measured)} on {card} "
                f"({dense} {_fmt_ms(bf16)} vs {parts} per step of this model's GEMMs)"
            ),
        )
    fp8_ms = times_ms.get(FP8)
    if (
        head == INT8
        and FP8 in order
        and fp8_gate
        and fp8_ms is not None
        and fp8_ms > 0
        and fp8_ms * (1.0 + max(margin, FP8_OVER_INT8_MARGIN)) < head_ms
        and fp8_ms <= bf16
    ):
        return PrecisionDecision(
            first = FP8,
            reason = (
                f"fp8 picked: measured faster than int8 on {card} "
                f"(fp8 {_fmt_ms(fp8_ms)} vs int8 {_fmt_ms(head_ms)}, bf16 {_fmt_ms(bf16)})"
            ),
        )
    return PrecisionDecision()


# --- the active verdict (non-allocating readers) -------------------------------------------------------------------


def _family_key(family: Optional[str]) -> str:
    return str(family or "").strip().lower()


def set_active(card: str, family: Optional[str], verdict: Optional[PrecisionVerdict]) -> None:
    with _LOCK:
        if verdict is None or verdict.status != STATUS_MEASURED:
            _ACTIVE.pop((str(card), _family_key(family)), None)
        else:
            _ACTIVE[(str(card), _family_key(family))] = verdict


def active_verdict(card: str, family: Optional[str]) -> Optional[PrecisionVerdict]:
    if not race_enabled():
        return None
    with _LOCK:
        return _ACTIVE.get((str(card), _family_key(family)))


def clear_active() -> None:
    with _LOCK:
        _ACTIVE.clear()


# --- shapes ---------------------------------------------------------------------------------------------------------

_INDEX_PART = re.compile(r"^\d+$")


def _pattern(fqn: str) -> str:
    return ".".join("#" if _INDEX_PART.match(p) else p for p in str(fqn).split("."))


def gemm_groups(model: Any, min_features: int) -> tuple[GemmGroup, ...]:
    """The dense Linears a quantized load would touch (both sides >= ``min_features``), grouped by name pattern and
    shape, heaviest first. Works on a meta-device model: only names and shapes are read. Modulation / embedding
    Linears (one row per sample, kept bf16 by int8 anyway) are left out; text-stream ones run on the prompt's rows."""
    import torch

    from .diffusion_transformer_quant import _INT8_EXCLUDE_NAME_TOKENS

    found: dict[tuple, list] = {}
    for name, module in model.named_modules():
        if not name or not isinstance(module, torch.nn.Linear):
            continue
        n_in, n_out = int(module.in_features), int(module.out_features)
        if n_in < min_features or n_out < min_features:
            continue
        lname = name.lower()
        if "lora_" in lname or any(t in lname for t in _INT8_EXCLUDE_NAME_TOKENS):
            continue
        text = any(t in lname for t in _TEXT_STREAM_NAME_TOKENS)
        key = (_pattern(name), n_in, n_out, module.bias is not None, text)
        slot = found.setdefault(key, [name, 0])
        slot[1] += 1
    groups = [
        GemmGroup(
            fqn = v[0],
            in_features = k[1],
            out_features = k[2],
            count = v[1],
            bias = k[3],
            text = k[4],
        )
        for k, v in found.items()
    ]
    groups.sort(key = lambda g: (-g.flops, g.fqn))
    return tuple(groups)


def shape_signature(groups: tuple[GemmGroup, ...], tokens: int) -> str:
    import hashlib

    h = hashlib.sha256(f"v{_FORMAT_VERSION}|m={int(tokens)}".encode())
    for g in groups:
        h.update(
            f"|{g.fqn}:{g.in_features}x{g.out_features}x{g.count}:{int(g.bias)}{int(g.text)}".encode()
        )
    return h.hexdigest()[:20]


def _meta_model(transformer_cls: Any, config: Any) -> Any:
    from accelerate import init_empty_weights
    with init_empty_weights(include_buffers = False):
        return transformer_cls.from_config(config)


def meta_groups_from_config(transformer_cls: Any, config: Any, min_features: int) -> tuple:
    """``gemm_groups`` of an empty-weights instance built from ``config``."""
    return gemm_groups(_meta_model(transformer_cls, config), min_features)


def _unmodelled_fusion(family: Optional[str], model: Any) -> Optional[str]:
    """Why the per-GEMM race would misjudge this denoiser's int8 path (a family-fused kernel), or None."""
    if _family_key(family) in _UNMODELLED_FUSED_FAMILIES:
        return "its int8 path runs a family-fused kernel the GEMM race does not model"
    try:
        from .diffusion_int8_gemm import _SWIGLU_FF_CLASSES
        for module in model.modules():
            if type(module).__name__ in _SWIGLU_FF_CLASSES:
                return f"its {type(module).__name__} runs a fused int8 SwiGLU the GEMM race does not model"
    except Exception:  # noqa: BLE001
        pass
    return None


# --- timing ---------------------------------------------------------------------------------------------------------


def _build_module(groups: tuple[GemmGroup, ...], device: Any, dtype: Any) -> Any:
    """One Linear per group at its real name (so exclusion and ConvRot name rules match), random weights."""
    import torch

    root = torch.nn.Module()
    for g in groups:
        parent = root
        parts = g.fqn.split(".")
        for part in parts[:-1]:
            child = getattr(parent, part, None) if part in parent._modules else None
            if child is None:
                child = torch.nn.Module()
                parent.add_module(part, child)
            parent = child
        linear = torch.nn.Linear(
            g.in_features, g.out_features, bias = g.bias, device = device, dtype = dtype
        )
        with torch.no_grad():
            linear.weight.normal_(0.0, 0.02)
            if linear.bias is not None:
                linear.bias.zero_()
        parent.add_module(parts[-1], linear)
    return root


def _time_calls(fn: Callable[[], Any], reps: int) -> float:
    """Median ms of ``fn`` on the current stream: replayed from a CUDA graph when capture works (launch overhead
    removed, as Studio's captured steps run), else timed eagerly."""
    import torch

    stream = torch.cuda.current_stream()
    graph = None
    try:
        side = torch.cuda.Stream()
        side.wait_stream(stream)
        with torch.cuda.stream(side):
            fn()
        stream.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        # thread_local: a load thread must not fail another thread's CUDA calls during the capture.
        with torch.cuda.graph(graph, capture_error_mode = "thread_local"):
            fn()
        run = graph.replay
    except Exception:  # noqa: BLE001 - a forward that cannot be captured is timed eagerly
        graph = None
        run = fn
    run()
    samples = []
    start, end = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    for _ in range(max(1, int(reps))):
        start.record()
        run()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    del graph
    samples.sort()
    return samples[len(samples) // 2]


def _arm_ms(
    fmt: str,
    groups: tuple[GemmGroup, ...],
    target: Any,
    family: Optional[str],
    tokens: int,
    deadline: float,
    abort: Optional[Callable[[], bool]] = None,
) -> Optional[float]:
    """Weighted per-step ms of ``groups`` in ``fmt`` (None: the format does not build here). Raises TimeoutError, or
    RaceAborted as soon as ``abort()`` turns true (checked around every compile and timing)."""

    def check() -> None:
        if abort is not None and abort():
            raise RaceAborted

    import torch

    from .diffusion_transformer_quant import DEFAULT_MIN_LINEAR_FEATURES, quantize_transformer

    device = getattr(target, "torch_device", None) or torch.device(
        "cuda", int(getattr(target, "ordinal", None) or torch.cuda.current_device())
    )
    # The load's compute dtype: bf16, or fp16 on a Turing card (its int8 arm is the native fp16-compute W8A8 build).
    dtype = getattr(target, "dtype", None)
    if not isinstance(dtype, torch.dtype) or dtype not in (torch.bfloat16, torch.float16):
        dtype = torch.bfloat16
    module = _build_module(groups, device, dtype)
    try:
        if fmt != BF16:
            holder = type("_Pipe", (), {})()
            holder.transformer = module
            scheme = quantize_transformer(
                holder,
                target,
                mode = fmt,
                family = family,
                min_features = DEFAULT_MIN_LINEAR_FEATURES,
            )
            if scheme != fmt:
                return None
            if fmt == INT8:
                try:
                    from .diffusion_int8_gemm import install
                    install(module, None)
                except Exception:  # noqa: BLE001 - torchao's path is then what runs
                    pass
        total = 0.0
        compiled = _compiled_arms(target)
        with torch.inference_mode(), _compile_scope(compiled):
            for g in groups:
                check()
                if time.perf_counter() > deadline:
                    raise TimeoutError
                linear = module.get_submodule(g.fqn)
                x = torch.randn(g.rows(tokens), g.in_features, device = device, dtype = dtype)
                fn = _compiled_call(linear) if compiled else linear
                fn(x)  # first call: compile / kernel JIT / tile probes, outside the timing
                check()
                total += g.count * _time_calls(lambda: fn(x), TIMED_REPS)
                # A request that arrived during the timing shared the GPU with it: the sample is void.
                check()
                del x, fn
        return total
    finally:
        if fmt == INT8:
            try:
                from .diffusion_int8_gemm import uninstall
                uninstall(module)
            except Exception:  # noqa: BLE001
                pass
        del module


def _compiled_arms(target: Any) -> bool:
    """Time each arm compiled when the load's denoiser would be compiled: eager torchao int8 / fp8 Linears run
    unfused quantize / dequantize kernels the compiled block fuses (on an RTX PRO 6000 the eager arms tie bf16
    while compiled int8 / fp8 run ~1.6x faster), so an eager race would misjudge a compiled load."""
    if (os.environ.get(EAGER_ENV) or "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    try:
        from .diffusion_speed import compile_eligible
        return bool(compile_eligible(target, is_gguf = False, family = None, probe = False))
    except Exception:  # noqa: BLE001 - unknown: eager, as an uncompiled load runs
        return False


def _compile_scope(on: bool) -> Any:
    """Room for one compiled frame per timed shape (all on this module's own code object, never a Studio frame)."""
    import contextlib

    if not on:
        return contextlib.nullcontext()
    import torch

    return torch._dynamo.config.patch(cache_size_limit = 64)


def _run_linear(linear: Any, x: Any) -> Any:
    return linear(x)


def _compiled_call(linear: Any) -> Any:
    import torch
    compiled = torch.compile(_run_linear, dynamic = False)
    return lambda x: compiled(linear, x)


def _bytes_needed(groups: tuple[GemmGroup, ...], tokens: int) -> int:
    weights = sum(g.in_features * g.out_features for g in groups) * 2
    acts = max((g.in_features + g.out_features) for g in groups) * int(tokens) * 2 * 4
    # bf16 weights + a quantized copy during quantize_ + the largest in/out activations and their workspaces.
    return int(weights * 2 + acts)


def _room_for_race(
    target: Any, groups: tuple[GemmGroup, ...], tokens: int
) -> tuple[str, Optional[str]]:
    """(card name, None) when the card has room for the race's tensors beside what is resident, else a reason."""
    try:
        import torch

        ordinal = getattr(target, "ordinal", None)
        index = int(ordinal) if ordinal is not None else torch.cuda.current_device()
        name = str(torch.cuda.get_device_name(index))
        free, _total = torch.cuda.mem_get_info(index)
    except Exception as exc:  # noqa: BLE001 - an unreadable card is not raced
        return "", f"card unreadable: {exc!r}"[:200]
    if int(free) < _bytes_needed(groups, tokens) + (512 << 20):
        return name, "not enough free VRAM for the race"
    return name, None


def run_race(
    target: Any,
    family: Optional[str],
    groups: tuple[GemmGroup, ...],
    formats: tuple[str, ...],
    *,
    tokens: int = DEFAULT_TOKENS,
    budget: Optional[float] = None,
    timer: Optional[Callable[..., Optional[float]]] = None,
) -> PrecisionVerdict:
    """Time bf16 and ``formats`` on ``groups`` (the heaviest MAX_GROUPS of them). Never raises."""
    t0 = time.perf_counter()
    budget = budget_ms() if budget is None else float(budget)
    deadline = t0 + budget / 1000.0
    timer = timer or _arm_ms
    timed = tuple(groups[:MAX_GROUPS])
    total_flops = sum(g.flops for g in groups) or 1
    coverage = sum(g.flops for g in timed) / total_flops
    card_name, problem = _room_for_race(target, timed, tokens)
    if problem is not None:
        return PrecisionVerdict(
            status = STATUS_ERROR,
            card_name = card_name,
            error = problem,
            elapsed_ms = (time.perf_counter() - t0) * 1000.0,
        )
    times: dict[str, float] = {}
    try:
        for fmt in (BF16,) + tuple(f for f in formats if f != BF16):
            if time.perf_counter() > deadline:
                raise TimeoutError
            ms = timer(fmt, timed, target, family, tokens, deadline)
            if ms is not None and ms > 0:
                # Scaled to the whole step: the untimed tail runs at the timed groups' rate.
                times[fmt] = float(ms) / max(coverage, 1e-6)
            if fmt == BF16 and BF16 not in times:
                raise RuntimeError("bf16 arm did not run")
    except TimeoutError:
        return PrecisionVerdict(
            status = STATUS_BUDGET,
            times_ms = times,
            tokens = tokens,
            coverage = coverage,
            card_name = card_name,
            elapsed_ms = (time.perf_counter() - t0) * 1000.0,
        )
    except Exception as exc:  # noqa: BLE001 - an error is no verdict; Auto keeps the ladder
        return PrecisionVerdict(
            status = STATUS_ERROR,
            times_ms = times,
            tokens = tokens,
            coverage = coverage,
            card_name = card_name,
            error = repr(exc)[:200],
            elapsed_ms = (time.perf_counter() - t0) * 1000.0,
        )
    finally:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return PrecisionVerdict(
        status = STATUS_MEASURED,
        times_ms = times,
        tokens = tokens,
        coverage = coverage,
        card_name = card_name,
        elapsed_ms = (time.perf_counter() - t0) * 1000.0,
    )


# --- persistence ----------------------------------------------------------------------------------------------------


def _namespace() -> Any:
    global _NAMESPACE
    if _NAMESPACE is None:
        from .diffusion_probe_cache import Namespace
        _NAMESPACE = Namespace("precision_race", _SOURCES)
    return _NAMESPACE


def config_signature(config: Any, tokens: int = DEFAULT_TOKENS) -> str:
    """The shape set's key, from the transformer config that fixes it (readable at load without building a model)."""
    import hashlib
    import json

    try:
        body = json.dumps(dict(config), sort_keys = True, default = str)
    except Exception:  # noqa: BLE001
        body = repr(config)
    return hashlib.sha256(f"v{_FORMAT_VERSION}|m={int(tokens)}|{body}".encode()).hexdigest()[:20]


def _entry_key(
    family: Optional[str],
    formats: tuple[str, ...],
    sig: str,
    arm: str = "eager",
) -> str:
    return f"{_family_key(family)}|{'+'.join(sorted(formats))}|{arm}|{sig}"


def lookup_verdict(card: str, key: str) -> Optional[PrecisionVerdict]:
    """The persisted verdict, never a measurement."""
    try:
        return PrecisionVerdict.from_dict(_namespace().get(card, key))
    except Exception:  # noqa: BLE001
        return None


def store_verdict(card: str, key: str, verdict: PrecisionVerdict) -> bool:
    try:
        return bool(_namespace().put(card, key, verdict.as_dict()))
    except Exception:  # noqa: BLE001 - persistence is best effort
        return False


# --- Auto readers ---------------------------------------------------------------------------------------------------


def _card_label(verdict: PrecisionVerdict) -> str:
    return verdict.card_name or "this GPU"


def measured_decision(
    card: str,
    family: Optional[str],
    order: tuple[str, ...],
    *,
    fp8_gate: bool,
    dense: str = BF16,
) -> PrecisionDecision:
    """The decision the active verdict justifies for ``order`` (empty when none is active)."""
    verdict = active_verdict(card, family)
    if verdict is None or verdict.advisory:
        return PrecisionDecision()
    return decide(
        verdict.times_ms, order, fp8_gate = fp8_gate, card = _card_label(verdict), dense = dense
    )


def resolved_entry(card: str, family: Optional[str]) -> Optional[dict[str, Any]]:
    """What ``resolved.transformer_quant.measured`` shows: the verdict this load read, else the idle race's state."""
    verdict = active_verdict(card, family)
    if verdict is not None:
        entry = verdict.as_dict()
        entry["state"] = "advisory" if verdict.advisory else "in use"
        entry["cached"] = bool(verdict.cached)
        entry["advisory"] = bool(verdict.advisory)
        return entry
    with _LOCK:
        job = _JOB[0]
        if job is None or job.family != _family_key(family):
            return None
        return dict(job.status)


# --- the load: read a saved verdict, never measure -----------------------------------------------------------------


@dataclass
class _Plan:
    card: str
    family: str
    cap: tuple
    order: tuple
    formats: tuple
    config: Any
    key: str
    advisory: bool


def _plan_for_load(
    fam: Any,
    target: Any,
    base: Optional[str],
    transformer_cls: Any,
    *,
    hf_token: Optional[str] = None,
) -> Optional[_Plan]:
    """What a verdict for this load is keyed on, from the cached config only (no download, no model, no GPU work);
    None when the load is not one the race decides for."""
    from .diffusion_transformer_quant import (
        _ladder_order,
        _smoke_cache_device_key,
        _target_capability,
        dense_transformer_supported,
    )

    family = getattr(fam, "name", None)
    if not race_enabled() or getattr(target, "backend", None) != "cuda":
        return None
    if _family_key(family) in _UNMODELLED_FUSED_FAMILIES:
        return None
    cap = _target_capability(target)
    if cap is None:
        return None
    if dense_transformer_supported(target):
        order = _ladder_order(family, str(getattr(target, "device", "cuda")), cap)
    else:
        # A Turing fp16 card: Auto takes int8 only for its measured families (turing_auto_int8).
        from .diffusion_transformer_quant import turing_auto_int8_reason
        order = (INT8,) if turing_auto_int8_reason(target, family, measured = False) else ()
    # Nothing to decide unless the ladder's head is a raced format.
    if not order or order[0] not in RACED_FORMATS:
        return None
    formats = tuple(s for s in order if s in RACED_FORMATS)
    from .diffusion_families import pinned_revision_kwargs

    config = transformer_cls.load_config(
        base,
        subfolder = "transformer",
        token = hf_token or None,
        local_files_only = True,
        **pinned_revision_kwargs(base),
    )
    card = _smoke_cache_device_key(
        str(getattr(target, "device", "cuda")), getattr(target, "ordinal", None)
    )
    arm = "compiled" if _compiled_arms(target) else "eager"
    return _Plan(
        card = card,
        family = _family_key(family),
        cap = tuple(cap),
        order = tuple(order),
        formats = formats,
        config = config,
        key = _entry_key(family, formats, config_signature(config), arm),
        advisory = tuple(cap) in _ADVISORY_CAPS,
    )


def prepare_for_load(
    fam: Any,
    target: Any,
    base: Optional[str],
    transformer_cls: Any,
    *,
    hf_token: Optional[str] = None,
    logger: Any = None,
) -> Optional[PrecisionVerdict]:
    """Before the denoiser scheme is planned: make a verdict saved by an earlier idle race the one Auto reads. Never
    times, compiles or allocates; a first load (no verdict yet) keeps today's pick. Never raises."""
    family = getattr(fam, "name", None)
    plan = None
    try:
        plan = _plan_for_load(fam, target, base, transformer_cls, hf_token = hf_token)
    except Exception as exc:  # noqa: BLE001 - an uncached config is a first load
        if logger is not None:
            logger.debug("diffusion.precision_race: no saved verdict read (%r)", exc)
    if plan is None:
        _clear_family(family)
        return None
    verdict = None if race_mode() == "force" else lookup_verdict(plan.card, plan.key)
    if verdict is not None:
        verdict.advisory = plan.advisory
    set_active(plan.card, family, verdict)
    return verdict


def _clear_family(family: Optional[str]) -> None:
    with _LOCK:
        for key in [k for k in _ACTIVE if k[1] == _family_key(family)]:
            _ACTIVE.pop(key, None)


# --- the idle race: after the load, between requests -----------------------------------------------------------------

# Seconds Studio must stay idle before an arm starts. Long on purpose: a request landing mid compile-step waits on
# torch.compile's lock for that one step (up to ~1.7 s seen on a B200), so the race starts only after a real lull.
IDLE_S = 10.0
_POLL_S = 0.25
# The one queued idle race (the latest load's).
_JOB: list = [None]


class _IdleJob:
    def __init__(self, plan: _Plan, target: Any, transformer_cls: Any, logger: Any) -> None:
        self.plan = plan
        self.family = plan.family
        self.target = target
        self.transformer_cls = transformer_cls
        self.logger = logger
        self.cancelled = False
        self.times: dict[str, Optional[float]] = {}
        self.aborts = 0
        self.overruns = 0
        self.spent_ms = 0.0
        self.card_name = ""
        self.status: dict[str, Any] = {
            "state": "pending",
            "detail": "measures while Studio is idle",
        }
        self.thread: Optional[threading.Thread] = None


def studio_busy() -> bool:
    """A generation or load is running or queued, a render is under way, or the deferred CUTLASS race has work."""
    try:
        from . import diffusion_gc_settle
        if diffusion_gc_settle._busy():
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import diffusion_int8_cutlass_defer as defer
        if (
            defer.render_active()
            or defer.background_busy()
            or defer.pending()
            or defer.status().get("running")
        ):
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _wait_idle(job: _IdleJob) -> bool:
    """Blocks until Studio has been idle for ``IDLE_S``; False when the job was cancelled."""
    quiet_since: Optional[float] = None
    while not job.cancelled:
        if studio_busy():
            quiet_since = None
        elif quiet_since is None:
            quiet_since = time.perf_counter()
        elif time.perf_counter() - quiet_since >= IDLE_S:
            return True
        time.sleep(_POLL_S)
    return False


def _lower_thread_priority() -> None:
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except Exception:  # noqa: BLE001 - best effort (not on every OS)
        pass


def _use_card(target: Any) -> None:
    """This thread's current CUDA device is the load's card (a new thread starts on device 0)."""
    ordinal = getattr(target, "ordinal", None)
    if ordinal is None:
        return
    try:
        import torch
        torch.cuda.set_device(int(ordinal))
    except Exception:  # noqa: BLE001
        pass


def _set_status(job: _IdleJob, **fields: Any) -> None:
    with _LOCK:
        job.status = {**fields}


def run_idle_job(job: _IdleJob) -> None:
    """The idle worker: one format arm per idle spell step; a request arriving aborts the arm in flight, which
    re-runs in the next idle spell. The finished verdict is persisted for the NEXT load (this one keeps its pick)."""
    _lower_thread_priority()
    _use_card(job.target)
    plan = job.plan
    groups: Optional[tuple] = None
    timed: tuple = ()
    coverage = 1.0
    try:
        while not job.cancelled:
            left = [f for f in (BF16,) + plan.formats if f not in job.times]
            if not left:
                break
            if not _wait_idle(job):
                return
            if groups is None:
                model = _meta_model(job.transformer_cls, plan.config)
                fused = _unmodelled_fusion(plan.family, model)
                if fused is not None:
                    _set_status(job, state = "skipped", detail = fused)
                    return
                from .diffusion_transformer_quant import DEFAULT_MIN_LINEAR_FEATURES

                groups = gemm_groups(model, DEFAULT_MIN_LINEAR_FEATURES)
                del model
                if not groups:
                    _set_status(job, state = "skipped", detail = "no dense GEMMs to time")
                    return
                timed = tuple(groups[:MAX_GROUPS])
                coverage = sum(g.flops for g in timed) / (sum(g.flops for g in groups) or 1)
                continue
            card_name, problem = _room_for_race(job.target, timed, DEFAULT_TOKENS)
            if problem is not None:
                _set_status(job, state = "skipped", detail = problem)
                return
            fmt = left[0]
            _set_status(job, state = "measuring", detail = f"{fmt} arm", done = sorted(job.times))
            t0 = time.perf_counter()
            try:
                ms = _arm_ms(
                    fmt,
                    timed,
                    job.target,
                    plan.family,
                    DEFAULT_TOKENS,
                    t0 + budget_ms() / 1000.0,
                    abort = lambda: job.cancelled or studio_busy(),
                )
            except RaceAborted:
                job.aborts += 1
                _set_status(
                    job,
                    state = "pending",
                    detail = "a request arrived; resumes when idle",
                    aborts = job.aborts,
                )
                continue
            except TimeoutError:
                job.overruns += 1
                if job.overruns >= 2:
                    _set_status(job, state = "skipped", detail = "over its time budget twice")
                    return
                continue
            finally:
                job.spent_ms += (time.perf_counter() - t0) * 1000.0
                _empty_cache()
            if fmt == BF16 and not ms:
                _set_status(job, state = "skipped", detail = "the bf16 arm did not run")
                return
            job.times[fmt] = (float(ms) / max(coverage, 1e-6)) if ms else None
            job.card_name = card_name
        if job.cancelled:
            return
        verdict = PrecisionVerdict(
            status = STATUS_MEASURED,
            times_ms = {k: v for k, v in job.times.items() if v},
            coverage = coverage,
            elapsed_ms = job.spent_ms,
            card_name = job.card_name,
        )
        stored = store_verdict(plan.card, plan.key, verdict)
        _set_status(
            job,
            **verdict.as_dict(),
            state = "measured, applies next load",
            stored = stored,
            aborts = job.aborts,
            advisory = plan.advisory,
        )
        if job.logger is not None:
            job.logger.info(
                "diffusion.precision_race: %s on %s measured while idle in %.0f ms (%d abort(s)): %s; applies from "
                "the next load",
                plan.family,
                verdict.card_name or plan.card,
                job.spent_ms,
                job.aborts,
                {k: round(v, 3) for k, v in verdict.times_ms.items()},
            )
    except Exception as exc:  # noqa: BLE001 - no verdict: Auto keeps its ladder
        _set_status(job, state = "skipped", detail = repr(exc)[:200])


def _empty_cache() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def queue_after_load(
    fam: Any,
    target: Any,
    base: Optional[str],
    transformer_cls: Any,
    *,
    hf_token: Optional[str] = None,
    logger: Any = None,
    start: bool = True,
) -> Optional[_IdleJob]:
    """After a load finished: queue the idle race when no verdict is saved for it yet. Never raises."""
    try:
        plan = _plan_for_load(fam, target, base, transformer_cls, hf_token = hf_token)
        if plan is None:
            return None
        if race_mode() != "force" and lookup_verdict(plan.card, plan.key) is not None:
            return None
        job = _IdleJob(plan, target, transformer_cls, logger)
        cancel_idle()
        with _LOCK:
            _JOB[0] = job
        if start:
            job.thread = threading.Thread(
                target = run_idle_job, args = (job,), name = "unsloth-precision-race", daemon = True
            )
            job.thread.start()
        return job
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.debug("diffusion.precision_race: not queued (%r)", exc)
        return None


def cancel_idle(timeout: float = 0.0) -> None:
    """Stop the idle race (unload / a new load). The arm in flight sees the flag at its next check; ``timeout`` > 0
    also waits that long for the thread to leave (tests)."""
    with _LOCK:
        job, _JOB[0] = _JOB[0], None
    if job is None:
        return
    job.cancelled = True
    thread = job.thread
    if timeout > 0 and thread is not None and thread is not threading.current_thread():
        thread.join(timeout)
