# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The quality gate on a measured batching win: a race (diffusion_batch_race) only times a shared call and checks it
bit for bit against a rerun; it cannot tell whether a batched row drifts from the image that request renders alone.
That is an offline G2c verdict: held-out prompts x seeds rendered batched and alone on one execution path, scored with
LPIPS against an eager reference, paired upper bound of (batched - solo) at most ``EPS`` over at least ``MIN_PAIRS``.

Verdicts are keyed by (family, device class, execution path): the device class is the card's name (one verdict covers
every card of that model), the path is ``eager`` or ``graph`` (what the race's winning arm really ran, persisted as
``path``), or ``any``. A verdict that records the load it was measured on (``precision``: the denoiser's quant scheme,
``gguf`` or ``dense``; ``memory_mode``: the memory mode it loaded under) admits only a load that matches both. A measured
win is served only where a PASS verdict exists for its family, card, path and load; a missing or failing
verdict keeps today's serial rules. ``SHIPPED`` holds the verdicts measured for releases; a local file
(``<cache>/batch_quality.json``, written by ``record``) adds this machine's own.

Two race results need no offline verdict, on any card:

- Bit-exact (``bit_exact``): the race saw every batched row equal, byte for byte, the image its request renders alone,
  in three row orders and a rerun, and row 0 unchanged under other neighbours (the race's ``seeded_join_ok``). Paired
  LPIPS is zero by construction, so ``gate`` lets it serve with ``quality_gate: "bit-exact"``. Off with
  ``UNSLOTH_STUDIO_IMAGE_BATCH_BIT_EXACT=0``.
- On-device (``ON_DEVICE_RULE``): a neighbour-exact win that is not bit-exact is checked inside the owner's race (never
  on a request) on ``MIN_PAIRS`` held-out prompt x seed pairs, each row rendered batched on the winning path and alone
  on the default path; a PASS needs every pair at ``PSNR_MIN`` dB or closer. Only a PASS is written, under a key
  scoped to the load (``record(..., config=)``), and it never admits a seeded join. Off with
  ``UNSLOTH_STUDIO_IMAGE_BATCH_ON_DEVICE_CHECK=0`` (stops both the check and serving what it recorded); its time
  budget is ``UNSLOTH_STUDIO_IMAGE_BATCH_ON_DEVICE_BUDGET_S`` seconds."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

EPS = 0.01
MIN_PAIRS = 24
PATHS = ("eager", "graph", "any")
FILE_NAME = "batch_quality.json"

BIT_EXACT_ENV = "UNSLOTH_STUDIO_IMAGE_BATCH_BIT_EXACT"
ON_DEVICE_ENV = "UNSLOTH_STUDIO_IMAGE_BATCH_ON_DEVICE_CHECK"
ON_DEVICE_BUDGET_ENV = "UNSLOTH_STUDIO_IMAGE_BATCH_ON_DEVICE_BUDGET_S"
ON_DEVICE_BUDGET_S = 240.0
ON_DEVICE_RULE = "on_device_psnr"
# Every held-out pair at this PSNR (dB, RGB 8-bit) or closer: kernel-tiling noise only, no visible change. A moved
# detail or a different composition scores far below it.
PSNR_MIN = 40.0
# An identical pair has no finite PSNR; JSON stores this instead.
PSNR_CAP = 99.0

# (family name, device class, path) -> verdict. Only PASS verdicts measured on a release build belong here.
SHIPPED: dict[tuple[str, str, str], dict] = {}

# FLUX.3 klein, RTX PRO 6000 (G4), Low VRAM int8, 16 steps, batch 2, 8 prompts x 3 seeds vs eager bf16.
_KLEIN_G4 = {
    "verdict": "PASS",
    "n": 24,
    "upper": 0.0061,
    "mean": 0.0024,
    "eps": EPS,
    "size": 2,
    "steps": 16,
    "precision": "int8",
    "memory_mode": "low_vram",
    "source": "lfl_klein_g4 (studio-batch-flux3-anima, #19837 e5b8e3838 base)",
}
for _path in ("eager", "graph"):
    SHIPPED[("flux.3-klein", "NVIDIA RTX PRO 6000 Blackwell Server Edition", _path)] = dict(
        _KLEIN_G4, path = _path
    )

# FLUX.3 klein A100-40 Auto int8, 16 steps, 1024 px, batch 2, 24 prompts x 2 seeds vs eager bf16 + fp32 attention; G2a exact.
SHIPPED[("flux.3-klein", "NVIDIA A100-SXM4-40GB", "eager")] = {
    "verdict": "PASS",
    "n": 48,
    "upper": 0.0052,
    "mean": -0.0001,
    "eps": EPS,
    "size": 2,
    "steps": 16,
    "path": "eager",
    "neighbour_exact": True,
    "precision": "int8",
    "memory_mode": "auto",
    "source": "batch_regate_nov28 (main f585e816d9)",
}

# Anima A100-40 Auto bf16, 30 steps, same gate. Only a card listed here fuses Anima rows.
SHIPPED[("anima", "NVIDIA A100-SXM4-40GB", "any")] = {
    "verdict": "PASS",
    "n": 48,
    "upper": 0.0028,
    "mean": 0.0001,
    "eps": EPS,
    "size": 2,
    "steps": 30,
    "path": "any",
    "neighbour_exact": True,
    "precision": "dense",
    "memory_mode": "auto",
    "source": "batch_regate_nov28 (main f585e816d9)",
}
SHIPPED[("anima", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "any")] = dict(
    SHIPPED[("anima", "NVIDIA A100-SXM4-40GB", "any")], upper = 0.0003, mean = -0.0014
)

SHIPPED[("flux.3-klein", "NVIDIA L4", "eager")] = dict(
    SHIPPED[("flux.3-klein", "NVIDIA A100-SXM4-40GB", "eager")], upper = 0.0008, mean = -0.0011
)

# SDXL L4 Low VRAM, 25 steps, same gate. ``seeded``: a seeded request may join although its row is not batch-exact.
SHIPPED[("sdxl", "NVIDIA L4", "eager")] = {
    "verdict": "PASS",
    "n": 48,
    "upper": 0.0047,
    "mean": 0.0015,
    "eps": EPS,
    "size": 2,
    "steps": 25,
    "path": "eager",
    "neighbour_exact": True,
    "seeded": True,
    "precision": "dense",
    "memory_mode": "low_vram",
    "source": "batch_regate_nov28 (main f585e816d9)",
}

# LTX-2.5 dev fused guidance, UD-Q4_K_XL 768x512x49, 30 steps, n=48 vs an fp32-activation reference. Batch shape
# only (IEEE-class): the mean diff is zero but the bound exceeds EPS, so it is judged against main's own kernel-swap
# floor (LTX-2 full-mask drop off): within that floor and within EPS of it on both metrics.
_LTX25_FUSED_A100 = {
    "verdict": "PASS",
    "rule": "kernel_floor",
    "n": 48,
    "upper": 0.0149,
    "mean": -0.0000,
    "worst_upper": 0.0204,
    "worst_mean": 0.0026,
    "kernel_floor_upper": 0.0311,
    "kernel_floor_worst_upper": 0.0359,
    "vs_kernel_floor_upper": -0.0006,
    "vs_kernel_floor_worst_upper": 0.0025,
    "eps": EPS,
    "steps": 30,
    "path": "any",
    "metric": "mean-frame LPIPS (alex) to an fp32-activation reference",
    "source": "ltx25_fg_regate a100_40 + a100_n48 (base d54ebcaab7)",
}
for _ltx_card in ("NVIDIA A100-SXM4-40GB", "NVIDIA A100-SXM4-80GB"):
    SHIPPED[("ltx-2.5-dev-fused-guidance", _ltx_card, "any")] = dict(_LTX25_FUSED_A100)

# LTX-2.5 dev STG prefix reuse (fused guidance off), A100-80 resident, same canvas, weights and reference, n=24
# (paired over the same seeds on the same VM). Batch-2 vs batch-1 GEMM tiling only; the reuse sits closer to the
# reference than main, inside main's kernel-swap floor (LTX-2 full-mask drop off) on both LPIPS metrics.
SHIPPED[("ltx-2.5-dev-stg-prefix", "NVIDIA A100-SXM4-80GB", "any")] = {
    "verdict": "PASS",
    "n": 24,
    "upper": -0.0069,
    "mean": -0.0202,
    "worst_upper": -0.0110,
    "worst_mean": -0.0250,
    "audio_upper": 0.0004,
    "kernel_floor_upper": 0.0007,
    "kernel_floor_worst_upper": -0.0002,
    "vs_kernel_floor_upper": 0.0003,
    "vs_kernel_floor_worst_upper": 0.0002,
    "eps": EPS,
    "steps": 30,
    "path": "any",
    "metric": "mean-frame LPIPS (alex) to an fp32-activation reference",
    "source": "ltx25_stgp vm1 + vm2 (base 489962ada6)",
}

_LOCK = threading.Lock()
_DEVICE_CLASS: dict[str, Optional[str]] = {}


def _file() -> Optional[Path]:
    try:
        from utils.paths.storage_roots import cache_root
        return cache_root() / FILE_NAME
    except Exception:  # noqa: BLE001 - no Studio home: shipped verdicts only
        return None


def _enabled(name: str) -> bool:
    """A kill switch: on unless set to 0 / false / no / off."""
    return os.environ.get(name, "").strip().lower() not in ("0", "false", "no", "off")


def bit_exact_enabled() -> bool:
    return _enabled(BIT_EXACT_ENV)


def on_device_enabled() -> bool:
    return _enabled(ON_DEVICE_ENV)


def on_device_budget_s() -> float:
    try:
        value = float(os.environ.get(ON_DEVICE_BUDGET_ENV, "") or ON_DEVICE_BUDGET_S)
    except ValueError:
        return ON_DEVICE_BUDGET_S
    return max(0.0, value)


def _key(
    family: str,
    device: str,
    path: str,
    config: Optional[dict] = None,
) -> str:
    """``family|device|path``; with a load ``config`` the key also names its ``LOAD_FIELDS``, so verdicts of two loads
    of one family on one card do not overwrite each other (an older file only has unscoped keys, which still read)."""
    base = f"{family}|{device}|{path}"
    if not isinstance(config, dict):
        return base
    return base + "|" + ",".join(f"{name}={config.get(name)}" for name in LOAD_FIELDS)


def _read() -> dict:
    path = _file()
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding = "utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - an unreadable file is no verdict
        return {}


def path_of(verdict: Any) -> str:
    """The execution path a race verdict served on: its recorded ``path``, else (a verdict from before it was recorded)
    the arm name, which is a guess for a load without graph handles."""
    if isinstance(verdict, dict):
        if verdict.get("path") in ("eager", "graph"):
            return verdict["path"]
        return "eager" if verdict.get("arm") == "batched_eager" else "graph"
    return "eager" if verdict == "batched_eager" else "graph"


def device_class(state: Any) -> Optional[str]:
    """The card's model name (``NVIDIA A100-SXM4-40GB``), None off CUDA / ROCm or when it cannot be read."""
    named = getattr(state, "device_name", None)
    if isinstance(named, str) and named:
        return named
    from .diffusion_batch_race import card_of

    card = card_of(state)
    if card is None:
        return None
    if card not in _DEVICE_CLASS:
        try:
            import torch
            _DEVICE_CLASS[card] = str(torch.cuda.get_device_name(int(card.split(":")[1])))
        except Exception:  # noqa: BLE001
            _DEVICE_CLASS[card] = None
    return _DEVICE_CLASS[card]


def pipe_device_class(pipe: Any) -> Optional[str]:
    """Card of the pipe's first CUDA weight, else its execution device, else the current device; None without CUDA."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        index = None
        model = getattr(pipe, "transformer", None)
        if model is not None and hasattr(model, "parameters"):
            for param in model.parameters():
                if param.device.type == "cuda":
                    index = param.device.index
                    break
        if index is None:
            try:
                execution = getattr(pipe, "_execution_device", None)
            except Exception:  # noqa: BLE001 - a pipe that cannot say: the current device
                execution = None
            if getattr(execution, "type", None) == "cuda" and execution.index is not None:
                index = execution.index
        card = f"cuda:{torch.cuda.current_device() if index is None else int(index)}"
        if card not in _DEVICE_CLASS:
            _DEVICE_CLASS[card] = str(torch.cuda.get_device_name(int(card.split(":")[1])))
        return _DEVICE_CLASS[card]
    except Exception:  # noqa: BLE001 - unreadable: no card, no verdict
        return None


def family_card_ok(family: Optional[str], pipe: Any) -> bool:
    """Whether a PASS verdict for any path covers this family on the pipe's card and the load serving it."""
    device = pipe_device_class(pipe) if pipe is not None else None
    config = pipe_config(pipe) if pipe is not None else None
    return passes(lookup(family, device, "any", config)) or any(
        passes(lookup(family, device, p, config)) for p in ("eager", "graph")
    )


def _within_kernel_floor(verdict: dict) -> bool:
    """Each bound is inside the kernel-swap floor's bound, and the change minus that control is within ``EPS``."""
    pairs = (("upper", "kernel_floor_upper", "vs_kernel_floor_upper"),)
    if "worst_upper" in verdict:
        pairs += (("worst_upper", "kernel_floor_worst_upper", "vs_kernel_floor_worst_upper"),)
    return all(
        float(verdict[own]) <= float(verdict[floor]) and float(verdict[vs]) <= EPS
        for own, floor, vs in pairs
    )


def passes(verdict: Any) -> bool:
    """A stored verdict that lets a measured win serve: PASS, enough pairs, upper bound within ``EPS`` (or the
    kernel-swap floor for a ``kernel_floor`` verdict)."""
    if not isinstance(verdict, dict) or verdict.get("verdict") != "PASS":
        return False
    try:
        if int(verdict.get("n", 0)) < MIN_PAIRS:
            return False
        if verdict.get("rule") == ON_DEVICE_RULE:
            return (
                on_device_enabled()
                and verdict.get("neighbour_exact") is True
                and float(verdict.get("worst_psnr")) >= PSNR_MIN
            )
        if verdict.get("rule") == "kernel_floor":
            return _within_kernel_floor(verdict)
        return float(verdict.get("upper")) <= EPS
    except (KeyError, TypeError, ValueError):
        return False


_UNSET = object()
# What a verdict may record about the load it was measured on; each one recorded must match the load's own.
LOAD_FIELDS = ("precision", "memory_mode")


def load_config(state: Any) -> Optional[dict]:
    if state is None:
        return None
    quant = getattr(state, "transformer_quant", None)
    if quant is None:
        try:
            from .diffusion import _reported_transformer_quant
            quant = _reported_transformer_quant(state)
        except Exception:  # noqa: BLE001 - unreadable: the engaged scheme only
            quant = None
    if quant:
        precision = str(quant).lower()
    elif getattr(state, "gguf_filename", None):
        precision = "gguf"
    else:
        precision = "dense"
    return {
        "precision": precision,
        "memory_mode": str(getattr(state, "memory_mode", None) or "auto").lower(),
    }


def _state_of_pipe(pipe: Any) -> Optional[Any]:
    """The loaded state serving ``pipe`` (or a workflow pipe sharing its denoiser), None when no backend holds it."""
    if pipe is None:
        return None
    try:
        from .diffusion_minimax_h3_image_batch_race import _BACKENDS
    except Exception:  # noqa: BLE001
        return None
    denoiser = getattr(pipe, "transformer", None)
    for backend in list(_BACKENDS):
        state = getattr(backend, "_state", None)
        held = getattr(state, "pipe", None)
        if held is None:
            continue
        if held is pipe or (
            denoiser is not None and getattr(held, "transformer", None) is denoiser
        ):
            return state
    return None


def pipe_config(pipe: Any) -> Optional[dict]:
    return load_config(_state_of_pipe(pipe))


def covers(verdict: Any, config: Optional[dict]) -> bool:
    """Every ``LOAD_FIELDS`` entry the verdict records matches ``config``; a verdict recording none keeps its scope."""
    if not isinstance(verdict, dict):
        return False
    for name in LOAD_FIELDS:
        if name in verdict:
            if not isinstance(config, dict) or str(config.get(name)) != str(verdict[name]):
                return False
    return True


def lookup(
    family: Optional[str],
    device: Optional[str],
    path: str,
    config: Any = _UNSET,
) -> Optional[dict]:
    """This path's verdict, else ``any``; local over shipped; with ``config`` only one that ``covers`` it."""
    if not family or not device:
        return None
    local = _read()
    for p in (path, "any"):
        scoped = local.get(_key(family, device, p, config)) if isinstance(config, dict) else None
        for found in (scoped, local.get(_key(family, device, p)), SHIPPED.get((family, device, p))):
            if isinstance(found, dict) and (config is _UNSET or covers(found, config)):
                return found
    return None


def _family(state: Any) -> Optional[str]:
    return getattr(getattr(state, "family", None), "name", None)


def _lookup_state(state: Any, path: str) -> Optional[dict]:
    return lookup(_family(state), device_class(state), path, load_config(state))


def quality_ok(state: Any, path: str) -> bool:
    return passes(_lookup_state(state, path))


def seeded_quality_ok(state: Any, path: str) -> bool:
    found = _lookup_state(state, path)
    return (
        passes(found)
        and found.get("rule") != ON_DEVICE_RULE
        and found.get("seeded") is True
        and found.get("neighbour_exact") is True
    )


def any_quality_ok(state: Any) -> bool:
    return any(passes(_lookup_state(state, p)) for p in ("eager", "graph"))


def bit_exact(verdict: Any) -> bool:
    """A promoted race verdict whose batched rows equal their solo renders byte for byte (every row, three orders and
    a rerun) and whose row 0 does not move with its neighbours: the race's own seeded-join rule."""
    if not bit_exact_enabled():
        return False
    from .diffusion_batch_race import seeded_join_ok

    return bool(seeded_join_ok(verdict)) and verdict.get("rows_exact") is True


def any_bit_exact(state: Any) -> bool:
    """Whether some measured shape of this load has a bit-exact win (status reports the measured mode)."""
    if not bit_exact_enabled():
        return False
    try:
        from .diffusion_batch_race import promoted_verdicts
        return any(bit_exact(v) for v in promoted_verdicts(state))
    except Exception:  # noqa: BLE001 - an unreadable store is no verdict
        return False


def needs_on_device_check(verdict: Any, state: Any) -> bool:
    """Whether the owner's race should check this promoted win on held-out pairs: neighbour-exact and repeatable, not
    bit-exact, and no verdict (offline or local) already decides its family, card, path and load."""
    if not on_device_enabled() or not isinstance(verdict, dict) or not verdict.get("promoted"):
        return False
    if verdict.get("neighbour_exact") is not True or verdict.get("aa_exact") is not True:
        return False
    if bit_exact(verdict):
        return False
    if not _family(state) or not device_class(state):
        return False
    return _lookup_state(state, path_of(verdict)) is None


def psnr(a: Any, b: Any) -> Optional[float]:
    """PSNR (dB) of two RGB 8-bit arrays, ``PSNR_CAP`` when identical; None when either is missing or shapes differ."""
    if a is None or b is None or getattr(a, "shape", None) != getattr(b, "shape", None):
        return None
    import numpy as np

    mse = float(np.mean((a.astype("float64") - b.astype("float64")) ** 2))
    if mse == 0.0:
        return PSNR_CAP
    return min(PSNR_CAP, 10.0 * float(np.log10(255.0 * 255.0 / mse)))


def on_device_verdict(
    scores: list,
    *,
    size: int,
    path: str,
    steps: Any = None,
) -> dict:
    """``scores``: one dict per held-out pair (``psnr``, ``max_abs``). PASS needs ``MIN_PAIRS`` scored pairs, each at
    ``PSNR_MIN`` or closer; a missing score fails the pair."""
    values = [s.get("psnr") for s in scores]
    scored = [float(v) for v in values if v is not None]
    worst = min(scored) if scored and len(scored) == len(values) else None
    ok = worst is not None and len(scored) >= MIN_PAIRS and worst >= PSNR_MIN
    abs_values = [int(s["max_abs"]) for s in scores if s.get("max_abs") is not None]
    return {
        "verdict": "PASS" if ok else "FAIL",
        "rule": ON_DEVICE_RULE,
        "n": len(scored),
        "worst_psnr": None if worst is None else round(worst, 2),
        "mean_psnr": round(sum(scored) / len(scored), 2) if scored else None,
        "psnr_min": PSNR_MIN,
        "exact_pairs": sum(1 for v in scored if v >= PSNR_CAP),
        "worst_max_abs": max(abs_values) if abs_values else None,
        "neighbour_exact": True,
        "size": int(size),
        "steps": steps,
        "path": path,
        "metric": "per-pair PSNR (RGB 8-bit), batched row vs the same request rendered alone",
        "source": "on-device check in the owner's batch race",
    }


def record_on_device(state: Any, verdict: dict) -> bool:
    """Persist a PASS from the owner's race for this load only (scoped key, its ``LOAD_FIELDS`` recorded)."""
    if not on_device_enabled() or not passes(verdict):
        return False
    family, device, config = _family(state), device_class(state), load_config(state)
    path = verdict.get("path")
    if not family or not device or path not in ("eager", "graph") or config is None:
        return False
    return record(family, device, path, dict(verdict, **config), config = config)


def gate(verdict: Any, state: Any) -> Any:
    """Demote a promoted verdict lacking a PASS for its family, card, path and load, unless the race proved its rows
    bit-exact (``quality_gate: "bit-exact"``)."""
    if not isinstance(verdict, dict) or not verdict.get("promoted"):
        return verdict
    path = path_of(verdict)
    found = _lookup_state(state, path)
    if quality_ok(state, path) and (
        not isinstance(found, dict)
        or found.get("rule") != ON_DEVICE_RULE
        or verdict.get("neighbour_exact") is True
    ):
        # An on-device PASS vouches only for wins whose rows ignore their neighbours.
        return verdict
    if bit_exact(verdict):
        return dict(verdict, quality_gate = "bit-exact")
    family, device = _family(state), device_class(state)
    reason = (
        f"no G2c verdict for {family} on {device} ({path}) measured on this load"
        if found is None
        else f"G2c verdict for {family} on {device} ({path}) does not pass"
        if not passes(found)
        else "the on-device check admits only wins whose rows ignore their neighbours"
    )
    return dict(verdict, promoted = False, quality_gate = reason)


def record(
    family: str,
    device: str,
    path: str,
    verdict: dict,
    config: Optional[dict] = None,
) -> bool:
    """Persist an offline G2c verdict (``verdict``, ``n``, ``upper`` and whatever else the harness reports); with a
    load ``config``, under that load's own key."""
    if path not in PATHS:
        raise ValueError(f"path must be one of {PATHS}")
    target = _file()
    if target is None:
        return False
    with _LOCK:
        data = _read()
        data[_key(family, device, path, config)] = dict(verdict, t = verdict.get("t", time.time()))
        target.parent.mkdir(parents = True, exist_ok = True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, indent = 1, sort_keys = True), encoding = "utf-8")
        os.replace(tmp, target)
    return True
