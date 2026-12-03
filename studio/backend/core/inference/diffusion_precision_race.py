# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-card precision for Auto: raced only in an idle child process; a load just reads the saved verdict."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

RACE_ENV = "UNSLOTH_DIFFUSION_PRECISION_RACE"
BUDGET_ENV = "UNSLOTH_DIFFUSION_PRECISION_RACE_BUDGET_MS"
EAGER_ENV = "UNSLOTH_DIFFUSION_PRECISION_RACE_EAGER"
DEFAULT_BUDGET_MS = 30000.0
MARGIN = 0.05
# fp8 needs a wider lead: single-Linear timings miss int8's whole-step block fusions.
FP8_OVER_INT8_MARGIN = 0.15
DEFAULT_TOKENS = 4096
MAX_GROUPS = 8
TIMED_REPS = 7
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

_UNMODELLED_FUSED_FAMILIES = frozenset({"qwen-image-2.1"})

# Reported, never applied: no GPU run has validated sm_80 yet.
_ADVISORY_CAPS = frozenset({(8, 0)})


STATUS_MEASURED = "measured"
STATUS_BUDGET = "budget"
STATUS_ERROR = "error"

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
_ACTIVE: dict[tuple[str, str], "PrecisionVerdict"] = {}


def race_mode() -> str:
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
    """Pure: the change a measured verdict justifies, else an empty decision. The dense arm is filed under bf16."""
    # An unraced head (a gated nvfp4 row) is never overruled.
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


_INDEX_PART = re.compile(r"^\d+$")


def _pattern(fqn: str) -> str:
    return ".".join("#" if _INDEX_PART.match(p) else p for p in str(fqn).split("."))


def gemm_groups(model: Any, min_features: int) -> tuple[GemmGroup, ...]:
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
    return gemm_groups(_meta_model(transformer_cls, config), min_features)


def _unmodelled_fusion(family: Optional[str], model: Any) -> Optional[str]:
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


_SIDE_STREAMS: dict = {}


def _time_calls(fn: Callable[[], Any], reps: int, index: int) -> float:
    import torch

    from .diffusion_cuda_graph import _capturing, card_graph

    stream = torch.cuda.current_stream()
    graph = None
    try:
        side = _SIDE_STREAMS.get(index)
        if side is None:
            side = _SIDE_STREAMS[index] = torch.cuda.Stream(index)
        side.wait_stream(stream)
        with torch.cuda.stream(side):
            fn()
        stream.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with _capturing(index), card_graph(graph, index):
            fn()
        run = graph.replay
    except Exception:  # noqa: BLE001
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
    fast_accum: bool = True,
    compiled: Optional[bool] = None,
) -> Optional[float]:
    import torch

    from .diffusion_transformer_quant import DEFAULT_MIN_LINEAR_FEATURES, quantize_transformer

    device = getattr(target, "torch_device", None) or torch.device(
        "cuda", int(getattr(target, "ordinal", None) or torch.cuda.current_device())
    )
    dtype = getattr(target, "dtype", None)
    if not isinstance(dtype, torch.dtype) or dtype not in (torch.bfloat16, torch.float16):
        dtype = torch.bfloat16
    dev = torch.device(device)
    index = None
    if dev.type == "cuda":
        index = int(torch.cuda.current_device() if dev.index is None else dev.index)
    module = None
    try:
        module = _build_module(groups, device, dtype)
        if fmt != BF16:
            holder = type("_Pipe", (), {})()
            holder.transformer = module
            scheme = quantize_transformer(
                holder,
                target,
                mode = fmt,
                family = family,
                min_features = DEFAULT_MIN_LINEAR_FEATURES,
                fast_accum = fast_accum,
            )
            if scheme != fmt:
                return None
            if fmt == INT8:
                from .diffusion_int8_gemm import install
                try:
                    install(module, None)
                except Exception:  # noqa: BLE001
                    pass
        total = 0.0
        if compiled is None:
            compiled = _compiled_arms(target)
        with torch.inference_mode(), _compile_scope(compiled):
            for g in groups:
                if time.perf_counter() > deadline:
                    raise TimeoutError
                linear = module.get_submodule(g.fqn)
                x = torch.randn(g.rows(tokens), g.in_features, device = device, dtype = dtype)
                fn = _compiled_call(linear) if compiled else linear
                fn(x)
                total += g.count * _time_calls(lambda: fn(x), TIMED_REPS, index)
                del x, fn
        return total
    finally:
        if fmt == INT8 and module is not None:
            try:
                from .diffusion_int8_gemm import uninstall
                uninstall(module)
            except Exception:  # noqa: BLE001
                pass
        del module


def _compiled_arms(target: Any) -> bool:
    """Compiled like the load's denoiser: eager int8/fp8 ties bf16 where compiled is ~1.6x faster (RTX PRO 6000)."""
    if (os.environ.get(EAGER_ENV) or "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    try:
        from .diffusion_speed import compile_eligible
        return bool(compile_eligible(target, is_gguf = False, family = None, probe = False))
    except Exception:  # noqa: BLE001
        return False


def _compile_scope(on: bool) -> Any:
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
    acts = max((g.in_features + g.out_features for g in groups), default = 0) * int(tokens) * 2 * 4
    return int(weights * 2 + acts)


_CHILD_CONTEXT_BYTES = 1 << 30


def _room_for_race(
    target: Any, groups: tuple[GemmGroup, ...], tokens: int
) -> tuple[str, Optional[str]]:
    try:
        import torch

        ordinal = getattr(target, "ordinal", None)
        index = int(ordinal) if ordinal is not None else torch.cuda.current_device()
        name = str(torch.cuda.get_device_name(index))
        free, _total = torch.cuda.mem_get_info(index)
    except Exception as exc:  # noqa: BLE001
        return "", f"card unreadable: {exc!r}"[:200]
    if int(free) < _bytes_needed(groups, tokens) + _CHILD_CONTEXT_BYTES:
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
    except Exception as exc:  # noqa: BLE001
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
        _empty_cache()
    return PrecisionVerdict(
        status = STATUS_MEASURED,
        times_ms = times,
        tokens = tokens,
        coverage = coverage,
        card_name = card_name,
        elapsed_ms = (time.perf_counter() - t0) * 1000.0,
    )


def _namespace() -> Any:
    global _NAMESPACE
    if _NAMESPACE is None:
        from .diffusion_probe_cache import Namespace
        _NAMESPACE = Namespace("precision_race", _SOURCES)
    return _NAMESPACE


def config_signature(config: Any, tokens: int = DEFAULT_TOKENS) -> str:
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
    try:
        return PrecisionVerdict.from_dict(_namespace().get(card, key))
    except Exception:  # noqa: BLE001
        return None


def store_verdict(card: str, key: str, verdict: PrecisionVerdict) -> bool:
    try:
        return bool(_namespace().put(card, key, verdict.as_dict()))
    except Exception:  # noqa: BLE001
        return False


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
    verdict = active_verdict(card, family)
    if verdict is None or verdict.advisory:
        return PrecisionDecision()
    return decide(
        verdict.times_ms, order, fp8_gate = fp8_gate, card = _card_label(verdict), dense = dense
    )


def resolved_entry(card: str, family: Optional[str]) -> Optional[dict[str, Any]]:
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
    fast_accum: bool = True
    compiled: bool = True


def _plan_for_load(
    fam: Any,
    target: Any,
    base: Optional[str],
    transformer_cls: Any,
    *,
    hf_token: Optional[str] = None,
    fast_accum: Optional[bool] = None,
    speed_mode: Optional[str] = None,
) -> Optional[_Plan]:
    """The verdict key for this load from the cached config only: no download, model or GPU work."""
    from .diffusion_transformer_quant import (
        _ladder_order,
        _resolve_fast_accum,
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
        from .diffusion_transformer_quant import turing_auto_int8_reason
        order = (INT8,) if turing_auto_int8_reason(target, family, measured = False) else ()
    if not order or order[0] not in RACED_FORMATS:
        return None
    formats = tuple(s for s in order if s in RACED_FORMATS)
    from .diffusion_families import pinned_revision_kwargs, prefer_ungated_mirror

    # A gated upstream id loads through its ungated mirror, which may be the only cached copy.
    sources = [base]
    try:
        mirror = prefer_ungated_mirror(base, hf_token)
    except Exception:  # noqa: BLE001
        mirror = None
    if mirror and mirror != base:
        sources.append(mirror)
    try:
        from utils.hf_cache_settings import active_hf_hub_cache

        # The live Models folder, as the pipeline loader pins it, not diffusers' import-time root.
        cache_kw = {"cache_dir": active_hf_hub_cache()}
    except Exception:  # noqa: BLE001
        cache_kw = {}
    config = None
    for i, source in enumerate(sources):
        try:
            config = transformer_cls.load_config(
                source,
                subfolder = "transformer",
                token = hf_token or None,
                local_files_only = True,
                **cache_kw,
                **pinned_revision_kwargs(source),
            )
            break
        except Exception:  # noqa: BLE001
            if i == len(sources) - 1:
                raise
    card = _smoke_cache_device_key(
        str(getattr(target, "device", "cuda")), getattr(target, "ordinal", None)
    )
    # An explicit `eager` load never compiles its denoiser; unset / default / max do.
    compiled = _compiled_arms(target) and str(speed_mode or "").strip().lower() != "eager"
    arm = "compiled" if compiled else "eager"
    fast = _resolve_fast_accum(fast_accum)
    sig = config_signature(config) + (f"|fa{int(fast)}" if FP8 in formats else "")
    return _Plan(
        card = card,
        family = _family_key(family),
        cap = tuple(cap),
        order = tuple(order),
        formats = formats,
        config = config,
        key = _entry_key(family, formats, sig, arm),
        advisory = tuple(cap) in _ADVISORY_CAPS,
        fast_accum = fast,
        compiled = compiled,
    )


def prepare_for_load(
    fam: Any,
    target: Any,
    base: Optional[str],
    transformer_cls: Any,
    *,
    hf_token: Optional[str] = None,
    fast_accum: Optional[bool] = None,
    speed_mode: Optional[str] = None,
    logger: Any = None,
) -> Optional[PrecisionVerdict]:
    """Lookup only (no timing, compiling or allocation): sets the active verdict from the saved one. Never raises."""
    family = getattr(fam, "name", None)
    plan = None
    try:
        plan = _plan_for_load(
            fam,
            target,
            base,
            transformer_cls,
            hf_token = hf_token,
            fast_accum = fast_accum,
            speed_mode = speed_mode,
        )
    except Exception as exc:  # noqa: BLE001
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


IDLE_S = 10.0
_POLL_S = 0.25
CHILD_POLL_S = 0.05
CHILD_TIMEOUT_S = 900.0
_CHILD_FAILURES = 2
_CHILD_TARGET = (__name__, "_child_entry")
_OWNER = "precision_race"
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
        self.failures = 0
        self.children = 0
        self.spent_ms = 0.0
        self.card_name = ""
        self.status: dict[str, Any] = {
            "state": "pending",
            "detail": "measures while Studio is idle",
        }
        self.thread: Optional[threading.Thread] = None
        self.proc: Any = None
        self.yielded_at: Optional[float] = None


def studio_busy() -> bool:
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
    # Video renders after its POST returns, so the settle check never sees it.
    video = sys.modules.get(f"{__package__}.video")
    if video is not None:
        try:
            if video.generation_in_flight():
                return True
            loading = getattr(getattr(video, "_backend", None), "_loading", None)
            if loading is not None and getattr(loading, "error", None) is None:
                return True
        except Exception:  # noqa: BLE001 - unknown state: treat as busy
            return True
    # The VAE fold race times on the same card: let it finish its shapes first.
    fold = sys.modules.get(f"{__package__}.diffusion_vae_fold_race")
    if fold is not None:
        try:
            fold_job = fold._JOB[0]
            if fold_job is not None and not fold_job.cancelled and fold_job.left:
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _wait_idle(job: _IdleJob) -> bool:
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
    except Exception:  # noqa: BLE001
        pass


def _set_status(job: _IdleJob, **fields: Any) -> None:
    with _LOCK:
        job.status = {**fields}


def _kill(proc: Any) -> None:
    if proc is None:
        return
    try:
        proc.kill()
    except Exception:  # noqa: BLE001
        pass


def yield_now() -> bool:
    """A request arrived: kill the measuring child at once (its arm re-runs when idle). Never blocks, never raises."""
    with _LOCK:
        job = _JOB[0]
        proc = None if job is None else job.proc
        if job is not None and proc is not None and job.yielded_at is None:
            job.yielded_at = time.time()
    _kill(proc)
    return proc is not None


def _card_index(target: Any) -> int:
    ordinal = getattr(target, "ordinal", None)
    if ordinal is not None:
        return int(ordinal)
    import torch

    return int(torch.cuda.current_device())


def _card_identity(index: int) -> tuple[str, str]:
    import torch
    props = torch.cuda.get_device_properties(index)
    return str(props.name), str(getattr(props, "uuid", "") or "")


def _target_fields(target: Any, index: int) -> dict[str, Any]:
    from .diffusion_device import DiffusionDeviceTarget

    fields = {
        name: getattr(target, name)
        for name in DiffusionDeviceTarget.__dataclass_fields__
        if hasattr(target, name)
    }
    fields["dtype"] = str(fields.get("dtype") or "torch.bfloat16").replace("torch.", "")
    fields["ordinal"] = int(index)
    return fields


def _group_row(g: GemmGroup) -> list:
    return [g.fqn, g.in_features, g.out_features, g.count, g.bias, g.text]


def _child_job(job: _IdleJob, formats: list, timed: tuple, index: int, out: str) -> dict[str, Any]:
    name, uuid = _card_identity(index)
    cls = job.transformer_cls
    return {
        "name": "precision race",
        "owner": _OWNER,
        "device": int(index),
        "card": name,
        "uuid": uuid,
        "target": _target_fields(job.target, index),
        "family": job.plan.family,
        "formats": list(formats),
        # None: the child builds its meta model itself; init_empty_weights patches torch process-wide.
        "groups": [_group_row(g) for g in timed] if timed else None,
        "transformer": cls.__name__,
        "config": dict(job.plan.config),
        "tokens": DEFAULT_TOKENS,
        "budget_ms": budget_ms(),
        "fast_accum": bool(job.plan.fast_accum),
        "compiled": bool(job.plan.compiled),
        "out": out,
    }


def _spawn_child(child: dict, on_start: Callable[[Any], None]) -> bool:
    from . import diffusion_vae_prebuild
    return bool(
        diffusion_vae_prebuild._spawn(
            child,
            None,
            target = _CHILD_TARGET,
            timeout = CHILD_TIMEOUT_S,
            on_start = on_start,
        )
    )


def _read_rows(path: str) -> list[dict]:
    rows = []
    try:
        with open(path, encoding = "utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a line cut by the kill
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        pass
    return rows


def _run_child(job: _IdleJob, formats: list, timed: tuple, index: int) -> tuple[str, list]:
    import tempfile

    fd, out = tempfile.mkstemp(prefix = "unsloth_precision_race_", suffix = ".jsonl")
    os.close(fd)
    started: list = []

    def on_start(proc: Any) -> None:
        with _LOCK:
            job.proc = proc
            job.yielded_at = None
        started.append(proc)

    try:
        try:
            ok = _spawn_child(_child_job(job, formats, timed, index, out), on_start)
        except Exception as exc:  # noqa: BLE001
            ok = False
            if job.logger is not None:
                job.logger.info("diffusion.precision_race: child not started (%r)", exc)
        if not ok or not started:
            return "failed", []
        proc = started[0]
        job.children += 1
        if job.logger is not None:
            job.logger.info(
                "diffusion.precision_race: measuring %s for %s in a child (pid %s)",
                "/".join(formats),
                job.plan.family,
                proc.pid,
            )
        # Timed rows that ended after idle_at may have shared the GPU with a request: void.
        idle_at = time.time()
        aborted = False
        while True:
            if job.cancelled or job.yielded_at is not None or studio_busy():
                _kill(proc)
                aborted = True
                break
            idle_at = time.time()
            if not proc.is_alive():
                break
            time.sleep(CHILD_POLL_S)
        if not aborted:
            if job.cancelled or job.yielded_at is not None or studio_busy():
                aborted = True
            else:
                idle_at = time.time()
        if job.yielded_at is not None:
            idle_at = min(idle_at, job.yielded_at)
        try:
            proc.join(5.0)
        except Exception:  # noqa: BLE001
            pass
        rows = [
            r for r in _read_rows(out) if "shapes" in r or float(r.get("end") or 0.0) <= idle_at
        ]
        return ("aborted" if aborted else "exited"), rows
    finally:
        with _LOCK:
            job.proc = None
            job.yielded_at = None
        try:
            os.unlink(out)
        except OSError:
            pass


def run_idle_job(job: _IdleJob) -> None:
    """Idle spells only: each spell hands the unmeasured formats to a fresh child. Never compiles or times here."""
    _lower_thread_priority()
    plan = job.plan
    timed: tuple = ()
    coverage = 1.0
    try:
        while not job.cancelled:
            left = [f for f in (BF16,) + plan.formats if f not in job.times]
            if not left:
                break
            if not _wait_idle(job):
                return
            card_name, problem = _room_for_race(job.target, timed, DEFAULT_TOKENS)
            if problem is not None:
                _set_status(job, state = "skipped", detail = problem)
                return
            _set_status(
                job, state = "measuring", detail = f"{left[0]} arm in a child", done = sorted(job.times)
            )
            t0 = time.perf_counter()
            outcome, rows = _run_child(job, left, timed, _card_index(job.target))
            job.spent_ms += (time.perf_counter() - t0) * 1000.0
            if job.cancelled:
                return
            progressed = False
            for row in rows:
                fmt = row.get("fmt")
                if "shapes" in row:
                    if row.get("fused"):
                        _set_status(job, state = "skipped", detail = str(row["fused"])[:200])
                        return
                    groups = tuple(GemmGroup(*g) for g in row["shapes"])
                    if not groups:
                        _set_status(job, state = "skipped", detail = "no dense GEMMs to time")
                        return
                    timed = tuple(groups[:MAX_GROUPS])
                    coverage = sum(g.flops for g in timed) / (sum(g.flops for g in groups) or 1)
                    continue
                if "skip" in row:
                    _set_status(job, state = "skipped", detail = str(row["skip"])[:200])
                    return
                if "error" in row:
                    _set_status(job, state = "skipped", detail = str(row["error"])[:200])
                    return
                if row.get("timeout"):
                    progressed = True
                    job.overruns += 1
                    if job.overruns >= 2:
                        _set_status(job, state = "skipped", detail = "over its time budget twice")
                        return
                    continue
                if fmt not in left or fmt in job.times:
                    continue
                ms = row.get("ms")
                if fmt == BF16 and not ms:
                    _set_status(job, state = "skipped", detail = "the bf16 arm did not run")
                    return
                job.times[fmt] = (float(ms) / max(coverage, 1e-6)) if ms else None
                job.card_name = card_name
                progressed = True
            if outcome != "aborted" and not progressed:
                job.failures += 1
            if job.failures >= _CHILD_FAILURES:
                _set_status(
                    job,
                    state = "skipped",
                    detail = "the measuring child failed twice; a later load retries",
                )
                return
            if outcome == "aborted":
                job.aborts += 1
                _set_status(
                    job,
                    state = "pending",
                    detail = "a request arrived; resumes when idle",
                    aborts = job.aborts,
                    done = sorted(job.times),
                )
        if job.cancelled:
            return
        if not any(job.times.get(f) for f in plan.formats):
            _set_status(job, state = "skipped", detail = "no quantized format built here")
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
                "diffusion.precision_race: %s on %s measured while idle in %.0f ms (%d abort(s), %d child(ren)): "
                "%s; applies from the next load",
                plan.family,
                verdict.card_name or plan.card,
                job.spent_ms,
                job.aborts,
                job.children,
                {k: round(v, 3) for k, v in verdict.times_ms.items()},
            )
    except Exception as exc:  # noqa: BLE001
        _set_status(job, state = "skipped", detail = repr(exc)[:200])


@contextlib.contextmanager
def _race_cutlass_cache():
    """Child only: reads shared and private CUTLASS caches, writes the private one so a load's plan never changes."""
    from pathlib import Path

    from . import diffusion_int8_gemm as g

    shared = g._cut_cache_path()
    if shared is None:
        yield
        return
    shared = Path(shared)
    private = shared.with_name(f"diffusion_precision_race_{shared.name}")
    saved = g._cut_cache_path, g._cut_cache_read

    def read() -> dict:
        table: dict = {}
        for path in (shared, private):
            try:
                part = json.loads(path.read_text(encoding = "utf-8")) if path.is_file() else {}
            except Exception:  # noqa: BLE001
                part = {}
            if isinstance(part, dict):
                table.update(part)
        return table

    g._cut_cache_path, g._cut_cache_read = (lambda: private), read
    try:
        yield
    finally:
        g._cut_cache_path, g._cut_cache_read = saved


def _transformer_class(name: str) -> Any:
    """The denoiser class by its written-out name, as ``diffusion._family_model_class`` resolves it."""
    if name == "MOSSImageTransformer":
        from .diffusion_moss_image import in_tree_class
        return in_tree_class(name)
    if name == "MiniMaxH3ImageTransformer2DModel":
        from .diffusion_minimax_h3_image import in_tree_class
        return in_tree_class(name)
    import diffusers

    return getattr(diffusers, name)


def _child_shapes(job: dict, emit: Callable[..., None]) -> Optional[dict]:
    """``job`` with its timed groups, reading them off a meta model when the parent sent none (first child)."""
    if job.get("groups") is not None:
        return job
    from .diffusion_transformer_quant import DEFAULT_MIN_LINEAR_FEATURES

    cls = _transformer_class(str(job["transformer"]))
    model = _meta_model(cls, job["config"])
    fused = _unmodelled_fusion(job["family"], model)
    groups = () if fused else gemm_groups(model, DEFAULT_MIN_LINEAR_FEATURES)
    emit(shapes = [_group_row(g) for g in groups], fused = fused)
    if fused or not groups:
        return None
    return {**job, "groups": [_group_row(g) for g in groups[:MAX_GROUPS]], "check_room": True}


def _child_measure(job: dict, target: Any, emit: Callable[..., None]) -> None:
    groups = tuple(GemmGroup(*g) for g in job["groups"])
    for fmt in job["formats"]:
        t0 = time.perf_counter()
        try:
            ms = _arm_ms(
                fmt,
                groups,
                target,
                job["family"],
                int(job["tokens"]),
                t0 + float(job["budget_ms"]) / 1000.0,
                fast_accum = bool(job["fast_accum"]),
                compiled = bool(job["compiled"]),
            )
        except TimeoutError:
            emit(fmt = fmt, timeout = True)
            return
        emit(fmt = fmt, ms = ms, spent_ms = (time.perf_counter() - t0) * 1000.0)


def _child_emitter(out: str) -> Callable[..., None]:
    def emit(**row: Any) -> None:
        row["end"] = time.time()
        with open(out, "a", encoding = "utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()

    return emit


def _child_entry(job: dict) -> None:
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    try:
        os.nice(10)
    except Exception:  # noqa: BLE001
        pass
    emit = _child_emitter(job["out"])
    try:
        import torch

        from .diffusion_device import DiffusionDeviceTarget

        job = _child_shapes(job, emit)
        if job is None:
            return
        index = int(job["device"])
        torch.cuda.set_device(index)
        name, uuid = _card_identity(index)
        if name != job.get("card") or (uuid and job.get("uuid") and uuid != job["uuid"]):
            emit(
                error = f"the child saw {name!r} at cuda:{index}, not the load's {job.get('card')!r}"
            )
            return
        if job.get("check_room"):
            timed = tuple(GemmGroup(*g) for g in job["groups"])
            if int(torch.cuda.mem_get_info(index)[0]) < _bytes_needed(timed, int(job["tokens"])):
                emit(skip = "not enough free VRAM for the race")
                return
        spec = dict(job["target"])
        spec["dtype"] = getattr(torch, spec["dtype"])
        with _race_cutlass_cache():
            _child_measure(job, DiffusionDeviceTarget(**spec), emit)
    except Exception as exc:  # noqa: BLE001
        emit(error = repr(exc)[:200])


def _empty_cache() -> None:
    """Through the capture gate: a render recording now keeps the blocks cached (owed to its next capture)."""
    try:
        import torch
        if torch.cuda.is_available():
            from .diffusion_cuda_graph import release_cached_outside_capture
            release_cached_outside_capture()
    except Exception:  # noqa: BLE001
        pass


def queue_after_load(
    fam: Any,
    target: Any,
    base: Optional[str],
    transformer_cls: Any,
    *,
    hf_token: Optional[str] = None,
    fast_accum: Optional[bool] = None,
    speed_mode: Optional[str] = None,
    logger: Any = None,
    start: bool = True,
) -> Optional[_IdleJob]:
    try:
        plan = _plan_for_load(
            fam,
            target,
            base,
            transformer_cls,
            hf_token = hf_token,
            fast_accum = fast_accum,
            speed_mode = speed_mode,
        )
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
    with _LOCK:
        job, _JOB[0] = _JOB[0], None
        proc = None if job is None else job.proc
    if job is None:
        return
    job.cancelled = True
    _kill(proc)
    thread = job.thread
    if timeout > 0 and thread is not None and thread is not threading.current_thread():
        thread.join(timeout)
