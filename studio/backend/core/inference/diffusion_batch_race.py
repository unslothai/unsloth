# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Measured verdicts on whether concurrent image requests should share one call on this load, card and shape.

A race times k requests served one at a time against the same k requests in one call (each arm including encode,
denoise and decode), interleaved over several repeats, on an idle engine only. A batch size is promoted only when the
lower one-sided 95% bound of the per-repeat speedup is at least ``PROMOTE_LB`` and the batched p95 request latency is at
most ``P95_SLACK`` times the serial one. Winners and losers are both persisted (a capacity failure is not), keyed by
the probe fingerprint (torch, driver, card, env) plus the load's model, variant, precision, attention, placement, graph and compile state, canvas,
guidance and batch size. A (load, shape, size) without a verdict keeps today's rules."""

from __future__ import annotations

import hashlib
import math
import random
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional, Sequence

PROMOTE_LB = 1.05
P95_SLACK = 1.03
MIN_REPEATS = 3
# 3: a burst of four from idle runs one request, then three batched.
RACE_SIZES = (2, 3, 4)
_N_BOOT = 4000
# One-sided 95% Student t quantiles by degrees of freedom (a df between rows uses the smaller df: more conservative).
_T95 = (
    (1, 6.314),
    (2, 2.920),
    (3, 2.353),
    (4, 2.132),
    (5, 2.015),
    (6, 1.943),
    (7, 1.895),
    (8, 1.860),
    (9, 1.833),
    (10, 1.812),
    (12, 1.782),
    (15, 1.753),
    (20, 1.725),
    (30, 1.697),
    (60, 1.671),
)

# Generic prompts of similar length, so a T5-bucket family keys them alike.
RACE_PROMPTS = (
    "a red fox sitting in fresh snow, photograph",
    "a blue sports car on a desert highway at noon",
    "a bowl of ramen with a soft boiled egg, top view",
    "a lighthouse on a rocky cliff at sunset, painting",
    "a green parrot on a branch in the rain forest",
    "a wooden cabin beside a frozen lake at night",
    "a bicycle leaning on a brick wall in the city",
    "a cup of coffee on a table by a sunny window",
)
NEIGHBOUR_PROMPTS = (
    "an old steam train crossing a stone bridge",
    "a field of sunflowers under a stormy sky",
    "a robot reading a newspaper in a diner",
    "a jellyfish glowing in a dark blue ocean",
    "a stack of pancakes with berries and syrup",
    "a snowy mountain peak above the clouds",
    "a cat sleeping on a pile of old books",
)

UNGRAPHED_ENV = "UNSLOTH_STUDIO_IMAGE_BATCH_UNGRAPHED_SIZES"


def ungraphed_enabled() -> bool:
    import os
    return os.environ.get(UNGRAPHED_ENV, "").strip().lower() not in ("0", "false", "no", "off")


# The largest batch a race can run: every row needs its own race prompt, and the neighbour check needs size - 1 others.
MAX_RACE_SIZE = min(len(RACE_PROMPTS), len(NEIGHBOUR_PROMPTS) + 1)

# Unseen by the race and its neighbour check; similar length, so a T5-bucket family keys them alike.
HELD_OUT_PROMPTS = (
    "a hot air balloon over green hills at dawn",
    "a plate of sushi on a black slate board",
    "a small sailboat on a calm sea at dusk",
    "a fox cub peeking out of a hollow log",
    "a vintage typewriter on a cluttered desk",
    "a waterfall in a misty pine forest, photo",
    "a red tram on a narrow street in the rain",
    "a glass of orange juice on a picnic table",
)

# Qwen-Image-2.1 splits calls by token length: these extras are 31 tokens under its template, so no size lacks a layout.
EXTRA_RACE_PROMPTS = (
    "a stone castle on a hill under the moon",
    "a tiger resting in the tall grass, photo",
    "a goldfish swimming in a round glass bowl",
    "a penguin standing on a block of ice",
    "a teapot and two cups on a tray",
    "a desert cactus blooming after the rain",
)
EXTRA_NEIGHBOUR_PROMPTS = (
    "a yellow taxi waiting at a busy street corner",
    "a pair of leather boots by a warm fireplace",
    "a city skyline reflected in a calm blue river",
    "a basket of red apples on a farm table",
    "a puppy chasing a ball across the green lawn",
)
EXTRA_HELD_OUT_PROMPTS = (
    "a mountain road winding through autumn trees, photo",
    "a market stall full of fresh fruit and flowers",
    "a stone bridge over a quiet canal in spring",
    "a sheep grazing on a green hill under clouds",
)


def _row_layout(pipe: Any, prompt: str, rows: int) -> Any:
    """What a prompt must share with the other rows of one call to run in it (``()``: anything); None = unknown."""
    try:
        from .diffusion_qwenimage21 import layout_key
    except Exception:  # noqa: BLE001
        return ()
    try:
        return layout_key(pipe, prompt, rows)
    except Exception:  # noqa: BLE001
        return None


def race_prompts(state: Any, size: int) -> Optional[tuple[list, list, list]]:
    """(race, neighbour, held-out) prompts whose batched calls run ``size`` rows; None when no layout has enough."""
    size = int(size)
    defaults = (
        list(RACE_PROMPTS[:size]),
        list(NEIGHBOUR_PROMPTS[: size - 1]),
        list(HELD_OUT_PROMPTS),
    )
    pipe = getattr(state, "pipe", None)
    if pipe is None:
        return defaults
    pools = (
        RACE_PROMPTS + EXTRA_RACE_PROMPTS,
        NEIGHBOUR_PROMPTS + EXTRA_NEIGHBOUR_PROMPTS,
        HELD_OUT_PROMPTS + EXTRA_HELD_OUT_PROMPTS,
    )
    keys: dict = {}
    for pool in pools:
        for prompt in pool:
            if prompt not in keys:
                keys[prompt] = _row_layout(pipe, prompt, size)
    shared = {keys[p] for group in defaults for p in group}
    if len(shared) == 1 and None not in shared:
        return defaults
    candidates = list(dict.fromkeys(k for k in keys.values() if k is not None))
    candidates.sort(key = lambda k: -sum(1 for v in keys.values() if v == k))
    for key in candidates:
        race, neighbours, held = ([p for p in pool if keys[p] == key] for pool in pools)
        if len(race) >= size and len(neighbours) >= size - 1:
            return race[:size], neighbours[: size - 1], held
    return None


class _Split(Exception):
    def __init__(self, rows: dict) -> None:
        super().__init__(rows)
        self.rows = rows


def _pipe_rows() -> dict:
    try:
        from .diffusion_batch_trace import snapshot
        return dict(snapshot().get("pipe_rows") or {})
    except Exception:  # noqa: BLE001
        return {}


def _rows_since(before: dict) -> dict:
    after = _pipe_rows()
    out = {}
    for rows, n in after.items():
        grew = int(n) - int(before.get(rows, 0))
        if grew > 0:
            out[int(rows)] = grew
    return out


def invalid_race_sizes(sizes: Optional[Sequence[Any]]) -> Optional[str]:
    """Why these batch sizes cannot be raced (None when they all can): each must be an integer in 2..MAX_RACE_SIZE."""
    if sizes is None:
        return None
    bad = [
        k
        for k in sizes
        if isinstance(k, bool) or not isinstance(k, int) or not 2 <= k <= MAX_RACE_SIZE
    ]
    if not bad:
        return None
    return f"batch sizes must be integers from 2 to {MAX_RACE_SIZE}; got {bad}"


def _pick_arm(verdicts: dict) -> str:
    """The arm a size is decided by: among the arms that pass every requirement, the highest speedup bound; when none
    passes, the highest bound (whose loss is recorded). Arm order breaks ties (``batched`` first)."""
    arms = list(verdicts)
    passing = [arm for arm in arms if verdicts[arm].get("promoted")]
    return max(passing or arms, key = lambda arm: verdicts[arm].get("speedup_lb") or 0.0)


_STORE: list = []
# Cards with no fingerprint (no driver identity, no CUDA, unknown Mac): status polls must not re-probe them every call.
_UNIDENTIFIED: dict = {}
_UNIDENTIFIED_RETRY_S = 300.0


def _store() -> Any:
    if not _STORE:
        from .diffusion_probe_cache import Namespace
        _STORE.append(
            Namespace(
                "batch_race",
                sources = (
                    "diffusion_batch_race.py",
                    "diffusion_batch_adapters.py",
                    "diffusion_batched.py",
                    "diffusion_cuda_graph.py",
                    "diffusion_prompt_cache.py",
                ),
            )
        )
    return _STORE[0]


def t95(df: int) -> float:
    if df < 1:
        return float("inf")
    best = _T95[0][1]
    for row_df, value in _T95:
        if row_df <= df:
            best = value
    return best


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100)."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


def speedup_lower_bound(ratios: Sequence[float], *, seed: int = 0) -> float:
    """One-sided 95% lower bound of the geometric-mean speedup: the smaller of a Student t bound on the log ratios
    and a seeded percentile bootstrap bound (the bootstrap under-covers at small n). 0 when fewer than two."""
    logs = [math.log(r) for r in ratios if r and r > 0 and math.isfinite(r)]
    n = len(logs)
    if n < 2:
        return 0.0
    mean = sum(logs) / n
    var = sum((x - mean) ** 2 for x in logs) / (n - 1)
    t_bound = mean - t95(n - 1) * math.sqrt(var / n)
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(logs) for _ in range(n)) / n for _ in range(_N_BOOT))
    boot_bound = means[int(0.05 * _N_BOOT)]
    return math.exp(min(t_bound, boot_bound))


def burst_latencies(serial_times: Sequence[float], batched_time: float) -> tuple[list, list]:
    """Request latencies of one burst of k: served one at a time (each waits for those before it) vs in one call."""
    out, total = [], 0.0
    for t in serial_times:
        total += t
        out.append(total)
    return out, [float(batched_time)] * len(serial_times)


def judge(repeats: Sequence[tuple[Sequence[float], float]], *, seed: int = 0) -> dict:
    """``repeats``: per repeat (the k serial render times, the one batched call time). The verdict for this size."""
    ratios, serial_lat, batched_lat = [], [], []
    for serial, batched in repeats:
        if not serial or batched <= 0:
            continue
        ratios.append(sum(serial) / batched)
        s, b = burst_latencies(serial, batched)
        serial_lat.extend(s)
        batched_lat.extend(b)
    lb = speedup_lower_bound(ratios, seed = seed)
    p95_s, p95_b = percentile(serial_lat, 95), percentile(batched_lat, 95)
    p50_s, p50_b = percentile(serial_lat, 50), percentile(batched_lat, 50)
    enough = len(ratios) >= MIN_REPEATS
    fast = lb >= PROMOTE_LB
    tail = bool(serial_lat) and p95_b <= P95_SLACK * p95_s
    if not enough:
        reason = f"{len(ratios)} repeats, fewer than {MIN_REPEATS}"
    elif not fast:
        reason = f"speedup lower bound {lb:.3f} below {PROMOTE_LB}"
    elif not tail:
        reason = f"batched p95 {p95_b:.2f}s above {P95_SLACK} x serial p95 {p95_s:.2f}s"
    else:
        reason = f"speedup lower bound {lb:.3f}, p95 {p95_b:.2f}s vs {p95_s:.2f}s"
    ordered = sorted(ratios)
    return {
        "promoted": bool(enough and fast and tail),
        "reason": reason,
        "repeats": len(ratios),
        "speedup_lb": round(lb, 4),
        "speedup_median": round(ordered[len(ordered) // 2], 4) if ordered else None,
        "ratios": [round(r, 4) for r in ratios],
        "p50_serial_s": round(p50_s, 3) if serial_lat else None,
        "p50_batched_s": round(p50_b, 3) if serial_lat else None,
        "p95_serial_s": round(p95_s, 3) if serial_lat else None,
        "p95_batched_s": round(p95_b, 3) if serial_lat else None,
    }


# ------------------------------------------------------------------------------------------------ keys


def _compile_state(state: Any) -> str:
    optims = tuple(getattr(state, "speed_optims", ()) or ())
    if "compiled" not in optims:
        return "eager"
    try:
        from .diffusion import compiled_shapes_are_static
        static = compiled_shapes_are_static(
            getattr(state, "pipe", None), getattr(state, "speed_mode", None)
        )
    except Exception:  # noqa: BLE001
        static = True
    return "static" if static else "dynamic"


def topology(state: Any) -> str:
    """Cards the host shows and how this load spans them (component split, CFG replica, layer split): a verdict on one
    topology says nothing about another (Kaggle 2xT4: per-card replicas beat the split only from 2 users up)."""
    try:
        import torch
        count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:  # noqa: BLE001
        count = 0
    pipe = getattr(state, "pipe", None)
    parts = [f"cards{count}"]
    # A tensor-parallel denoiser (diffusion_tp2) runs every block on both cards: a one-card verdict says nothing of it.
    tp = getattr(getattr(pipe, "transformer", None), "_unsloth_tp2", None)
    if tp is None:
        tp = getattr(pipe, "_unsloth_tp2", None)
    if tp is not None:
        devices = tp.get("devices") if isinstance(tp, dict) else None
        parts.append("tp2:" + ",".join(str(d) for d in devices or ()) if devices else "tp2")
    try:
        from . import diffusion_multigpu as mg

        info = mg._PLACEMENTS.get(pipe) if pipe is not None else None
        if info:
            moved = ",".join(sorted(str(m) for m in info.get("moved") or ()))
            parts.append(f"split:{info.get('primary')}>{info.get('secondary')}:{moved}")
        if pipe is not None and mg._CFG_ROUTERS.get(pipe) is not None:
            parts.append("cfg_replica")
        from .diffusion_layer_split_plan import layer_split_status

        if pipe is not None and layer_split_status(pipe):
            parts.append("layer_split")
    except Exception:  # noqa: BLE001 - unreadable placement: its own key, never another load's verdict
        parts.append("placement?")
    return "+".join(parts)


def load_key(state: Any) -> str:
    """Everything about the load a verdict depends on (the card side comes from the probe fingerprint)."""
    from .diffusion import _denoiser_streams_from_host

    family = getattr(state, "family", None)
    pipe = getattr(state, "pipe", None)
    resolved = getattr(state, "resolved", None) or {}
    revision = ""
    if isinstance(resolved, dict):
        revision = str(
            resolved.get("revision") or resolved.get("sha") or resolved.get("commit") or ""
        )
    try:
        streamed = bool(_denoiser_streams_from_host(state))
    except Exception:  # noqa: BLE001
        streamed = True
    parts = (
        str(getattr(state, "repo_id", None) or ""),
        revision,
        str(getattr(state, "gguf_filename", None) or ""),
        str(getattr(family, "name", None) or ""),
        type(getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)).__name__,
        str(getattr(state, "transformer_quant", None) or "bf16"),
        str(getattr(state, "dtype", None) or ""),
        str(getattr(state, "speed_mode", None) or ""),
        ",".join(sorted(str(o) for o in (getattr(state, "speed_optims", ()) or ()))),
        str(getattr(state, "attention_backend", None) or ""),
        str(getattr(state, "offload_policy", None) or ""),
        "streamed" if streamed else "resident",
        "graphs" if getattr(state, "cuda_graphs", ()) else "nographs",
        _compile_state(state),
        str(getattr(state, "transformer_cache", None) or ""),
        "te:" + str(getattr(state, "text_encoder_quant", None) or "bf16"),
        "int8attn:" + _int8_attention_token(state),
        "lora:" + _baked_lora_token(pipe),
        topology(state),
    )
    return "|".join(parts)


def _int8_attention_token(state: Any) -> str:
    """The load's INT8 attention policy (``force`` / ``off`` / the env-resolved mode); unreadable is its own token."""
    policy = getattr(state, "int8_policy", None)
    if policy is None:
        return ""
    try:
        return str(policy.mode)
    except Exception:  # noqa: BLE001
        return "policy?"


def _baked_lora_token(pipe: Any) -> str:
    """Adapters baked into the weights at load (a baked adapter is part of the build, even at scale 0)."""
    try:
        from .diffusion import _baked_lora_names
        return ",".join(sorted(_baked_lora_names(pipe))) if pipe is not None else ""
    except Exception:  # noqa: BLE001 - unreadable: its own key, never another load's verdict
        return "lora?"


def shape_key(
    width: Any,
    height: Any,
    guidance: Any,
    steps: Any = None,
) -> str:
    """Canvas, guidance and step count: the fixed per-call cost (encode, decode) weighs more at few steps, so a win at
    one step count says little about another (one engine's own FLUX.3 batching: 2.00x at 512 / 8 steps, 1.03x at
    1024 / 50)."""
    try:
        g = "" if guidance is None else f"{float(guidance):.3g}"
    except (TypeError, ValueError):
        g = str(guidance)
    try:
        n = "" if steps is None else str(int(steps))
    except (TypeError, ValueError):
        n = str(steps)
    return f"{int(width or 0)}x{int(height or 0)}|g{g}|s{n}|default"


def card_of(state: Any) -> Optional[str]:
    device = str(getattr(state, "device", "") or "")
    if device.startswith("mps"):
        card = "mps:0"
    elif device.startswith("cuda"):
        ordinal = getattr(state, "placed_ordinal", None)
        if ordinal is None:
            ordinal = getattr(state, "gpu_ordinal", None)
        card = f"cuda:{int(ordinal)}" if ordinal is not None else device
    else:
        return None
    seen = _UNIDENTIFIED.get(card)
    if seen is not None and time.monotonic() - seen < _UNIDENTIFIED_RETRY_S:
        return None
    return card


def _slot(card: str) -> Optional[tuple]:
    slot = _store()._slot(card)
    if slot is None:
        _UNIDENTIFIED[card] = time.monotonic()
    else:
        _UNIDENTIFIED.pop(card, None)
    return slot


def verdict_key(
    state: Any,
    width: Any,
    height: Any,
    guidance: Any,
    size: int,
    steps: Any = None,
) -> str:
    return f"{load_key(state)}#{shape_key(width, height, guidance, steps)}#k{int(size)}"


def lookup(
    state: Any,
    width: Any,
    height: Any,
    guidance: Any,
    sizes: Sequence[int],
    steps: Any = None,
) -> dict[int, dict]:
    """Persisted verdicts for this load and shape by batch size; {} when there are none or no card identity."""
    card = card_of(state)
    if card is None:
        return {}
    try:
        slot = _slot(card)
        if slot is None:
            return {}
        base = f"{load_key(state)}#{shape_key(width, height, guidance, steps)}#k"
        out = {}
        for size in sizes:
            found = slot[2].get(f"{base}{int(size)}")
            if isinstance(found, dict):
                out[int(size)] = found
        return out
    except Exception:  # noqa: BLE001 - an unreadable store is no verdict
        return {}


def promoted_verdicts(state: Any) -> list:
    card = card_of(state)
    if card is None:
        return []
    try:
        slot = _slot(card)
        if slot is None:
            return []
        prefix = f"{load_key(state)}#"
        return [
            v
            for k, v in slot[2].items()
            if k.startswith(prefix) and isinstance(v, dict) and v.get("promoted")
        ]
    except Exception:  # noqa: BLE001
        return []


def any_promoted(state: Any) -> bool:
    """Whether some shape of this load has a promoted batch size (status reports the measured mode)."""
    card = card_of(state)
    if card is None:
        return False
    try:
        slot = _slot(card)
        if slot is None:
            return False
        prefix = f"{load_key(state)}#"
        return any(
            k.startswith(prefix) and isinstance(v, dict) and v.get("promoted")
            for k, v in slot[2].items()
        )
    except Exception:  # noqa: BLE001
        return False


def record(
    state: Any,
    width: Any,
    height: Any,
    guidance: Any,
    size: int,
    verdict: dict,
    steps: Any = None,
) -> bool:
    card = card_of(state)
    if card is None:
        return False
    try:
        return bool(
            _store().put(
                card, verdict_key(state, width, height, guidance, size, steps), dict(verdict)
            )
        )
    except Exception:  # noqa: BLE001 - a cache write never fails the race
        return False


# ------------------------------------------------------------------------------------------------ runner


class RaceRefused(RuntimeError):
    """The engine is not idle (or nothing is loaded): no race runs on a user's request."""


class WouldRecord(RuntimeError):
    """Raised before an idle-race step runs if it would record or warm a CUDA graph; that size is skipped."""


class StanceOverridden(WouldRecord):
    """An idle-race step ran while another render held a stronger stance (force_eager / eager_on_recompile): it ran
    eager and could not raise its recompile, so that size is skipped and nothing is stored."""


def _block_misses() -> int:
    try:
        from .diffusion_block_graph import race_misses
        return race_misses()
    except Exception:  # noqa: BLE001
        return 0


def _refuse_block_misses(before: int) -> None:
    """Block / segment graphs ran eager in this idle-race render where a user's render would warm or record one."""
    if _block_misses() != before:
        raise WouldRecord("its render would warm up or record a block CUDA graph")


def would_compile(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}"
    return "fail_on_recompile" in text or "RecompileError" in text


class MemoryRefused(ValueError):
    """The idle race's batch call would stream resident weights, release CUDA graphs or tile the VAE
    (diffusion_batch_idle_race): this size is not raced, and nothing is stored for it."""


def _pixels(images: Sequence[Any]) -> list:
    out = []
    for image in images:
        try:
            import numpy as np
            out.append(np.asarray(image.convert("RGB")).copy())
        except Exception:  # noqa: BLE001
            out.append(None)
    return out


def _same(a: Any, b: Any) -> Optional[bool]:
    if a is None or b is None:
        return None
    try:
        return bool(a.shape == b.shape and (a == b).all())
    except Exception:  # noqa: BLE001
        return None


def _digest(image: Any) -> Optional[str]:
    if image is None:
        return None
    try:
        import numpy as np

        # An RGBA output (Qwen-Image-2.1) can differ only in alpha.
        alpha = getattr(image, "mode", None) in ("RGBA", "LA", "PA") or "transparency" in (
            getattr(image, "info", None) or {}
        )
        pixels = np.ascontiguousarray(np.asarray(image.convert("RGBA" if alpha else "RGB")))
        h = hashlib.blake2b(digest_size = 16)
        h.update(f"{getattr(image, 'mode', None)}|{pixels.shape}|{pixels.dtype}".encode())
        h.update(memoryview(pixels).cast("B"))
        return h.hexdigest()
    except Exception:  # noqa: BLE001
        return None


def _max_abs(a: Any, b: Any) -> Optional[int]:
    if a is None or b is None or a.shape != b.shape:
        return None
    return int(abs(a.astype("int16") - b.astype("int16")).max())


@contextmanager
def _graphs_bypassed(handles: Sequence[Any]) -> Iterator[None]:
    """The batched-eager arm: every graph handle runs eager (``set_bypass``) and keeps its graphs."""
    flipped = []
    try:
        for handle in handles:
            if callable(getattr(handle, "set_bypass", None)):
                handle.set_bypass(True)
                flipped.append(handle)
        yield
    finally:
        for handle in flipped:
            try:
                handle.set_bypass(False)
            except Exception:  # noqa: BLE001
                pass


def run_race(
    generate: Callable[..., dict],
    state: Any,
    *,
    idle: Callable[[], bool],
    width: int,
    height: int,
    steps: Optional[int] = None,
    guidance: Optional[float] = None,
    sizes: Sequence[int] = RACE_SIZES,
    repeats: int = 5,
    accuracy: bool = True,
    allowed_sizes: Optional[Callable[[int], bool]] = None,
    layout: Any = None,
    seed: int = 0,
    persist: bool = True,
    clock: Callable[[], float] = time.perf_counter,
    held_out: Optional[Callable[[dict], bool]] = None,
    held_out_budget_s: float = 0.0,
    idle_safe: bool = False,
    finished: Optional[dict] = None,
) -> dict:
    """Race serial against batched at each size on an idle engine; persist each size's verdict (losers too).

    ``idle_safe`` (Studio's own idle race, diffusion_batch_idle_race): no render's first step may compile or record a
    CUDA graph, since a request arriving then waits for it. A graph arm runs only at a size this process already
    captured, a compiled arm only at a size it already compiled; otherwise the size races its eager arm alone, with
    dynamo off when the load is compiled (``dynamo: "off"``, served the same way), and the verdict says which arm
    stayed unraced (``unraced``) so a later race can measure it once that size is ready.

    ``generate`` is the backend's generate. ``idle`` is checked before every render: a request that starts waiting
    aborts the race (nothing is persisted for the size under way). ``allowed_sizes`` (static compile) skips a size
    that would compile. ``finished`` (the caller's dict, one per load) keeps an aborted size's finished repeats: each
    times serial and batched side by side, so the next call goes on from them unless the load runs differently now."""
    from . import diffusion_cuda_graph as cuda_graph
    from . import diffusion_prompt_cache as prompt_cache
    from .diffusion_batched import no_oom_split

    bad = invalid_race_sizes(list(sizes))
    if bad:
        raise ValueError(bad)
    if not idle():
        raise RaceRefused("a request holds or waits for the generation slot")
    rng = random.Random(seed)
    common = {"width": int(width), "height": int(height), "live_preview": False}
    if steps is not None:
        common["steps"] = int(steps)
    if guidance is not None:
        common["guidance"] = float(guidance)
    handles = tuple(getattr(state, "cuda_graphs", ()) or ())
    configuration = _execution_configuration(state)
    canvas = canvas_token(width, height, guidance, steps, layout)
    report: dict = {"width": int(width), "height": int(height), "guidance": guidance, "sizes": {}}
    checked_paths: set = set()
    card = card_of(state)
    if card is not None:
        report["card"] = card
        if card.startswith("mps"):
            from .diffusion_probe_cache import mps_label
            report["card_label"] = mps_label()

    class _Aborted(Exception):
        pass

    compiled_load = _compiled(state)
    path_dynamo_off = [False]
    verified = [0]

    def solo(
        prompt: str,
        seed_: int,
        *,
        eager: bool = False,
    ) -> tuple[float, Any]:
        if not idle():
            raise _Aborted()
        misses = _block_misses()
        start = clock()
        # ``eager``: the solo render on the batched-eager arm's own path, so a replay check compares like for like.
        with (
            _graphs_bypassed(handles) if eager else _nullctx(),
            cuda_graph.forced_eager() if eager else _nullctx(),
            dynamo_eager() if eager and path_dynamo_off[0] else _nullctx(),
            # A one-image OOM must reach the capacity rule, not retry inside this arm's clock.
            no_oom_split(),
            _abort_on_request(idle, _Aborted),
            prompt_cache.fresh_encodes(),
        ):
            out = generate(prompt = prompt, seed = seed_, **common)
        elapsed = clock() - start
        _refuse_block_misses(misses)
        return elapsed, (out.get("images") or [None])[0]

    def batch(
        prompts: list,
        seeds: list,
        *,
        eager: bool = False,
        capture: bool = False,
        dynamo_off: Optional[bool] = None,
    ) -> tuple[float, list]:
        if not idle():
            raise _Aborted()
        if dynamo_off is None:
            dynamo_off = path_dynamo_off[0]
        before = _pipe_rows()
        misses = _block_misses()
        start = clock()
        with (
            dynamo_eager() if dynamo_off else _nullctx(),
            # The engine's OOM backoff would time a split call as this size: let the OOM reach the capacity rule.
            no_oom_split(),
            cuda_graph.batch_rows(len(prompts), capture = capture, canvas = canvas),
            _graphs_bypassed(handles) if eager else _nullctx(),
            # generate() re-arms the graphs before every chunk; this scope keeps them bypassed through it.
            cuda_graph.forced_eager() if eager else _nullctx(),
            _abort_on_request(idle, _Aborted),
            prompt_cache.fresh_encodes(),
        ):
            out = generate(
                prompt = prompts[0],
                prompts = list(prompts),
                seeds = list(seeds),
                batch_size = len(prompts),
                **common,
            )
        elapsed = clock() - start
        _refuse_block_misses(misses)
        # A split call is not measured; a generate that records no pipe call makes no claim either way.
        rows = _rows_since(before)
        if rows and rows != {len(prompts): 1}:
            raise _Split(rows)
        if rows:
            verified[0] += 1
        if compiled_load and not dynamo_off:
            _mark_compiled(state, len(prompts), canvas)
        return elapsed, list(out.get("images") or [])

    for size in sorted({int(k) for k in sizes}, reverse = True):
        if size < 2:
            continue
        if allowed_sizes is not None and not allowed_sizes(size):
            report["sizes"][str(size)] = {
                "skipped": "static compile has no graph for this batch size"
            }
            continue
        picked = race_prompts(state, size)
        if picked is None:
            report["sizes"][str(size)] = {
                "skipped": f"fewer than {size} race prompts share one prompt layout, so a batched call would split"
            }
            continue
        prompts, neighbours, held_prompts = picked
        seeds = [1000 + 7 * i for i in range(size)]
        verified[0] = 0
        arms = ["batched"] + (["batched_eager"] if handles else [])
        unraced = None
        dynamo_off = False
        if idle_safe:
            compiled_ok = not compiled_load or size in compiled_sizes(state, canvas)
            # Block / segment graphs record on demand and label nothing: their readiness is unknown, so not ready.
            graph_ok = not handles or (
                all(hasattr(h, "_batched") for h in handles)
                and batched_graph_canvas(state, size, canvas)
            )
            if handles and not (graph_ok and compiled_ok):
                arms, unraced = ["batched_eager"], "graph"
            if compiled_load and not stance_supported():
                # Without torch.compiler.set_stance nothing stops a recompile (a size compiled before can recompile
                # after its guards fail), and nothing runs a compiled module eager.
                report["sizes"][str(size)] = {
                    "skipped": "this torch has no torch.compiler.set_stance, so a compiled load's step could compile"
                }
                continue
            if not compiled_ok:
                dynamo_off = True
                unraced = unraced or "compiled"
        # The graph arm records only outside the idle race; in it, it replays a graph this process already holds.
        arm_calls = {
            "batched": {"eager": False, "capture": True, "dynamo_off": dynamo_off},
            "batched_eager": {"eager": True, "capture": not idle_safe, "dynamo_off": dynamo_off},
        }
        path_dynamo_off[0] = dynamo_off
        kept_before = _batched_keys(handles)
        way = (
            configuration,
            load_key(state),
            _kernel_refreshes(),
            canvas,
            bool(accuracy),
            tuple(arms),
            dynamo_off,
            tuple(prompts),
        )
        earlier = finished.pop(size, None) if finished is not None else None
        if earlier is None or earlier[0] != way:
            earlier = (way, {arm: [] for arm in arms}, [[] for _ in prompts])
        samples: dict[str, list] = earlier[1]
        # Hashed after each timed solo, so serial timings exclude it.
        solo_digests: list = earlier[2]
        try:
            # Warm-ups (untimed): the serial shape, then each batched arm; a batched graph at this size records here.
            solo(prompts[0], seeds[0])
            with _off_request_warm():
                if "batched" in arms:
                    batch(prompts, seeds, **arm_calls["batched"])
                if "batched_eager" in arms:
                    batch(prompts, seeds, eager = True, dynamo_off = dynamo_off)
            for _ in range(max(1, int(repeats)) - len(samples[arms[0]])):
                order = ["serial", *arms]
                rng.shuffle(order)
                serial_times: list = []
                times: dict = {}
                for arm in order:
                    if arm == "serial":
                        serial_times = []
                        for i, (p, s) in enumerate(zip(prompts, seeds)):
                            elapsed, image = solo(p, s)
                            serial_times.append(elapsed)
                            if accuracy:
                                solo_digests[i].append(_digest(image))
                            del image
                    else:
                        times[arm] = batch(prompts, seeds, **arm_calls[arm])[0]
                for arm in arms:
                    samples[arm].append((serial_times, times[arm]))
            verdicts = {arm: judge(samples[arm], seed = seed) for arm in arms}
            eager = verdicts.get("batched_eager")
            if eager is not None and eager.get("promoted") and not _enforces_eager(handles):
                # Its win could not be served: later batched calls on these handles would replay graphs again.
                verdicts["batched_eager"] = dict(
                    eager,
                    promoted = False,
                    reason = "the eager arm won, but these graph handles cannot keep batched calls eager "
                    "(no drop_batched)",
                )
            best = _pick_arm(verdicts)
            graphed = best == "batched" and bool(handles)
            held = batched_graph_sizes_any(state) if graphed else None
            ungraphed = held is not None and size not in held
            verdict = dict(
                verdicts[best],
                arm = best,
                path = "graph" if graphed and not ungraphed else "eager",
                **({"ungraphed": True} if ungraphed else {}),
                arms = verdicts,
                size = size,
                layout = layout_token(layout),
                graph_canvas = canvas,
                t = time.time(),
                **({"dynamo": "off"} if dynamo_off else {}),
                **({"unraced": unraced} if unraced else {}),
            )
            if accuracy:
                verdict.update(
                    _neighbour_check(
                        solo,
                        batch,
                        prompts,
                        seeds,
                        eager = best == "batched_eager",
                        solo_digests = solo_digests,
                        others = neighbours,
                    )
                )
            if verified[0]:
                verdict["rows_per_call"] = size
            if (
                held_out is not None
                and held_prompts
                and verdict.get("promoted")
                and verdict["path"] not in checked_paths
                and held_out(verdict)
            ):
                checked_paths.add(verdict["path"])
                verdict["quality_check"] = _held_out_check(
                    solo,
                    batch,
                    size,
                    eager = best == "batched_eager",
                    path = verdict["path"],
                    steps = steps,
                    budget_s = held_out_budget_s,
                    estimate_s = _held_out_estimate(samples[best], size),
                    clock = clock,
                    prompts = held_prompts,
                )
        except _Aborted:
            done = len(samples[arms[0]])
            if finished is not None and done and _execution_configuration(state) == configuration:
                # The repeat under way goes, its solo digests too.
                finished[size] = (way, samples, [digests[:done] for digests in solo_digests])
            # No verdict for this size, so no request can use what its warm-up recorded: drop it before returning.
            report["sizes"][str(size)] = {
                "aborted": "a request started waiting for the slot",
                "batched_graphs_dropped": _drop_batched(handles, size, kept_before),
            }
            report["aborted"] = True
            break
        except WouldRecord as exc:
            report["sizes"][str(size)] = {
                "promoted": False,
                "skipped": str(exc),
                "would_record": True,
                "size": size,
                "persisted": False,
                "batched_graphs_dropped": _drop_batched(handles, size, kept_before),
            }
            continue
        except _Split as exc:
            report["sizes"][str(size)] = {
                "promoted": False,
                "untested": f"the batched arm ran as pipe calls of {sorted(exc.rows)} rows, not one {size}-row call",
                "pipe_rows": {str(k): v for k, v in sorted(exc.rows.items())},
                "size": size,
                "persisted": False,
                "batched_graphs_dropped": _drop_batched(handles, size, kept_before),
            }
            continue
        except MemoryRefused as exc:
            verdict = {
                "promoted": False,
                "skipped": str(exc) or "the batch call would move the resident model",
                "memory_refused": True,
                "size": size,
                "layout": layout_token(layout),
                "t": time.time(),
            }
            report["sizes"][str(size)] = verdict
            verdict["batched_graphs_dropped"] = _drop_batched(handles, size, kept_before)
            verdict["persisted"] = False
            continue
        except Exception as exc:  # noqa: BLE001 - only a capacity failure is a verdict; anything else raises
            if idle_safe and would_compile(exc):
                report["sizes"][str(size)] = {
                    "promoted": False,
                    "skipped": "its step would compile (torch.compile stance fail_on_recompile)",
                    "would_record": True,
                    "size": size,
                    "persisted": False,
                    "batched_graphs_dropped": _drop_batched(handles, size, kept_before),
                }
                continue
            if not _capacity_failure(exc):
                raise
            # A loss with its reason; the traceback would pin the failed call's tensors through the smaller sizes.
            reason = f"out of memory at batch {size}: {str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__}"
            exc.__traceback__ = None
            del exc
            verdict = {
                "promoted": False,
                "failed": reason,
                "size": size,
                "layout": layout_token(layout),
                "t": time.time(),
            }
        report["sizes"][str(size)] = verdict
        if not verdict.get("promoted") or verdict.get("arm") == "batched_eager":
            # A losing size never runs batched here, and an eager-won size must not replay the graphs the race
            # recorded (dispatch never bypasses them; user calls never record new ones): drop that size's graphs (their
            # own pool returns to the card; under BATCH_POOL_ENV=shared they stay in the one pool).
            verdict["batched_graphs_dropped"] = _drop_batched(handles, size)
        if verdict.get("failed"):
            _release_cached()  # after the drop, so the batched pool's blocks go back too
        if _execution_configuration(state) != configuration:
            # The load changed how it runs under the race (a deferred speed profile engaged, graphs installed): this
            # size's timings straddle two configurations. Persist nothing and drop what the new handles recorded.
            for k in {int(x) for x in sizes}:
                _drop_batched(tuple(getattr(state, "cuda_graphs", ()) or ()), k)
            raise RaceRefused(
                "the load's execution configuration changed during the race; race it again"
            )
        if persist and not verdict.get("failed"):
            # A capacity failure is not a measurement, so it is never stored.
            verdict["persisted"] = record(state, width, height, guidance, size, verdict, steps)
        elif persist:
            verdict["persisted"] = False
    return report


def _kernel_refreshes() -> int:
    """Changes when raced INT8 kernels replace the ones the renders use."""
    try:
        from .diffusion_int8_cutlass_defer import refreshes
        return refreshes()
    except Exception:  # noqa: BLE001 - no INT8 kernels here
        return 0


def _execution_configuration(state: Any) -> tuple:
    """What a race's timings depend on that a render can change: the graph handles and the speed profile."""
    return (
        tuple(id(h) for h in (getattr(state, "cuda_graphs", ()) or ())),
        tuple(getattr(state, "speed_optims", ()) or ()),
        bool(getattr(state, "speed_deferred", False)),
    )


def _drop_batched(
    handles: Sequence[Any],
    size: int,
    kept: Optional[dict] = None,
) -> int:
    """Drop every handle's batched graphs of ``size``; how many went. ``kept`` (``_batched_keys`` before an attempt
    that stored nothing): only the graphs that attempt recorded go, never ones requests already replay."""
    dropped = 0
    for handle in handles:
        drop = getattr(handle, "drop_batched", None)
        if callable(drop):
            try:
                if kept is not None and id(handle) in kept:
                    new = set(getattr(handle, "_batched", None) or {}) - kept[id(handle)]
                    dropped += int(drop(size, keys = new) or 0) if new else 0
                else:
                    dropped += int(drop(size) or 0)
            except Exception:  # noqa: BLE001
                pass
    return dropped


def _batched_keys(handles: Sequence[Any]) -> dict:
    """Labelled batched graph keys per handle (GraphedForward ``_batched``) held now."""
    return {
        id(h): set(getattr(h, "_batched", None) or {}) for h in handles if hasattr(h, "_batched")
    }


def _capacity_failure(exc: BaseException) -> bool:
    """CUDA / MPS out of memory or a unified-memory refusal: the size does not fit this card, a verdict, not a bug."""
    try:
        from .diffusion_batched import is_oom_error
        if is_oom_error(exc):
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        from .diffusion_memory import unified_memory_refusal_code
        if unified_memory_refusal_code(exc) is not None:
            return True
    except Exception:  # noqa: BLE001
        pass
    return "out of memory" in str(exc).lower()


def _release_cached() -> None:
    try:
        import gc

        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _off_request_warm() -> Any:
    """The scope an idle-engine warm-up opens, where a family may compile what it never compiles on a request
    (Qwen-Image-2.1's mixed-length batch, which its requests then reuse)."""
    try:
        from .diffusion_qwenimage21 import warming_mixed_lengths
    except Exception:  # noqa: BLE001 - no Qwen-Image-2.1 support: nothing to open
        return _nullctx()
    return warming_mixed_lengths()


@contextmanager
def _nullctx() -> Iterator[None]:
    yield


_DYNAMO_EAGER: Any = None


def _dynamo_var() -> Any:
    global _DYNAMO_EAGER
    if _DYNAMO_EAGER is None:
        import contextvars
        _DYNAMO_EAGER = contextvars.ContextVar("unsloth_batch_race_dynamo_eager", default = False)
    return _DYNAMO_EAGER


@contextmanager
def dynamo_eager() -> Iterator[None]:
    """Renders in this context run their compiled modules eager (``dynamo_stance``, applied inside the slot)."""
    token = _dynamo_var().set(True)
    try:
        yield
    finally:
        _dynamo_var().reset(token)


def dynamo_eager_requested() -> bool:
    return bool(_dynamo_var().get())


def stance_supported() -> bool:
    try:
        import torch
        return callable(getattr(getattr(torch, "compiler", None), "set_stance", None))
    except Exception:  # noqa: BLE001
        return False


@contextmanager
def dynamo_stance(force: bool, no_compile: bool = False) -> Iterator[None]:
    """``force``: compiled modules run eager (``torch.compiler.set_stance("force_eager")``) for the render holding
    the generation slot; ``no_compile`` (idle race): a recompile raises instead, so the race skips that size."""
    if not force and no_compile and stance_supported():
        with _STANCE_LOCK:
            overrides = _STANCE_STATE["overrides"]
        try:
            stance = process_stance("fail_on_recompile")
            stance.__enter__()
        except Exception:  # noqa: BLE001 - a torch without that stance: today's call
            stance = None
        if stance is not None:
            try:
                yield
            finally:
                with _STANCE_LOCK:
                    overridden = _STANCE_STATE["overrides"] != overrides
                stance.__exit__(None, None, None)
            if overridden:
                # Another backend's render (a video batch) held a stronger stance: this step ran eager, compiled
                # nothing and raised nothing, so its timing and would_compile answer are not this load's.
                raise StanceOverridden(
                    "another render held a stronger torch.compile stance than fail_on_recompile "
                    "during this race step, so it ran eager"
                )
            return
    if not force or not stance_supported():
        yield
        return

    token = _stance_var().set(True)
    try:
        with process_stance("force_eager"):
            yield
    finally:
        _stance_var().reset(token)


# torch.compiler.set_stance is process wide and restores the stance it replaced, so two holders on different threads
# (an image render and a video batch, each on its own backend lock) that exit out of order left the first one's
# stance set for good. Every Studio holder goes through process_stance: one owner, a count per stance, the strongest
# held stance applied, the stance found before the first holder put back after the last.
_STANCE_RANK = {"force_eager": 3, "eager_on_recompile": 2, "fail_on_recompile": 1}
_STANCE_LOCK = threading.Lock()
_STANCE_HELD: dict = {}
# overrides: times a fail_on_recompile holder (the idle race) found a stronger stance applied
_STANCE_STATE: dict = {"restore": None, "applied": None, "entries": 0, "overrides": 0}


def _held_stance() -> Optional[str]:
    held = [name for name, count in _STANCE_HELD.items() if count > 0]
    return max(held, key = lambda name: _STANCE_RANK.get(name, 0)) if held else None


@contextmanager
def process_stance(name: str) -> Iterator[None]:
    """Hold ``torch.compiler.set_stance(name)`` for this context, shared with every other Studio holder."""
    import torch

    with _STANCE_LOCK:
        _STANCE_HELD[name] = _STANCE_HELD.get(name, 0) + 1
        _STANCE_STATE["entries"] += 1
        try:
            _apply_held_stance(torch)
        except BaseException:
            _release_stance(name, torch)
            raise
    try:
        yield
    finally:
        with _STANCE_LOCK:
            _release_stance(name, torch)


def stance_mark() -> tuple:
    """(holders entered so far, whether any holds a stance now): a background compile spanning a change saw it."""
    with _STANCE_LOCK:
        return (_STANCE_STATE["entries"], _held_stance() is not None)


def _release_stance(name: str, torch: Any) -> None:
    left = _STANCE_HELD.get(name, 0) - 1
    if left > 0:
        _STANCE_HELD[name] = left
    else:
        _STANCE_HELD.pop(name, None)
    _apply_held_stance(torch)


def _apply_held_stance(torch: Any) -> None:
    """Caller holds _STANCE_LOCK."""
    want = _held_stance()
    if _STANCE_HELD.get("fail_on_recompile") and want != "fail_on_recompile":
        _STANCE_STATE["overrides"] += 1
    if want == _STANCE_STATE["applied"]:
        return
    if want is None:
        restore, _STANCE_STATE["restore"] = _STANCE_STATE["restore"], None
        _STANCE_STATE["applied"] = None
        if restore is not None:
            restore.__exit__(None, None, None)
        return
    applied = torch.compiler.set_stance(want)
    if _STANCE_STATE["restore"] is None:
        # The first holder's handle remembers the stance found before any holder, put back after the last.
        _STANCE_STATE["restore"] = applied
    _STANCE_STATE["applied"] = want


_STANCE_EAGER: Any = None


def _stance_var() -> Any:
    global _STANCE_EAGER
    if _STANCE_EAGER is None:
        import contextvars
        _STANCE_EAGER = contextvars.ContextVar("unsloth_batch_race_stance_eager", default = False)
    return _STANCE_EAGER


def stance_forced_eager() -> bool:
    """This render runs under ``dynamo_stance(True)``: its compiled modules ran eager and compiled nothing."""
    return bool(_stance_var().get())


def _compiled(state: Any) -> bool:
    return "compiled" in tuple(getattr(state, "speed_optims", ()) or ())


_COMPILED_ATTR = "_unsloth_batched_compiled_sizes"


def compiled_sizes(state: Any, canvas: Optional[str] = None) -> set:
    """Batch sizes a compiled batched call already ran at on this load in this process at ``canvas`` (canvas_token:
    size, guidance / CFG, steps, prompt layout), so dynamo compiled that input signature."""
    found = getattr(state, _COMPILED_ATTR, None)
    if not isinstance(found, (set, frozenset)):
        return set()
    return {size for size, at in found if at == canvas}


def _mark_compiled(
    state: Any,
    size: int,
    canvas: Optional[str] = None,
) -> None:
    try:
        found = getattr(state, _COMPILED_ATTR, None)
        if not isinstance(found, set):
            found = set()
            # object.__setattr__: the loaded state is a frozen dataclass, where setattr raises.
            object.__setattr__(state, _COMPILED_ATTR, found)
        found.add((int(size), canvas))
    except Exception:  # noqa: BLE001 - unrecorded: the idle race keeps racing that size eager
        pass


def ready_to_race(
    verdict: Any,
    size: int,
    state: Any,
    canvas: Optional[str] = None,
) -> bool:
    """A stored verdict the idle race left partial (``unraced``) whose missing arm this process can now run without a
    compile or capture on its first step: race the size again."""
    if not isinstance(verdict, dict) or not verdict.get("unraced"):
        return False
    if _compiled(state) and int(size) not in compiled_sizes(state, canvas):
        return False
    if verdict.get("unraced") == "graph":
        held = batched_graph_sizes(state)
        return held is not None and int(size) in held
    return True


@contextmanager
def _abort_on_request(idle: Callable[[], bool], aborted: type) -> Iterator[None]:
    """A render that failed because a request arrived (the idle race cancels its render in flight) is an abort, not
    an error; a memory refusal stays itself."""
    try:
        yield
    except MemoryRefused:
        raise
    except Exception:
        if not idle():
            raise aborted() from None
        raise


def _neighbour_check(
    solo,
    batch,
    prompts: list,
    seeds: list,
    *,
    eager: bool,
    solo_digests: Optional[Sequence[Sequence[Optional[str]]]] = None,
    others: Optional[Sequence[str]] = None,
) -> dict:
    """G2a at this batch shape: change only the neighbours (prompt and seed), the target first then last; an A/A
    repeat of the identical batch gives the noise floor. Plus the batch-shape check G2a cannot see (it holds the batch
    shape fixed): whether row 0 equals its own solo render on the SAME execution path (``eager`` renders the solo
    eager too). ``rows_exact``: every row matches its request's solo (not the replay solo: it shares the batch's errors)."""
    size = len(prompts)
    others = list(others if others is not None else NEIGHBOUR_PROMPTS)[: size - 1]
    other_seeds = [9000 + 13 * i for i in range(size - 1)]
    _, a = batch(prompts, seeds, eager = eager)
    _, a2 = batch(prompts, seeds, eager = eager)
    _, b = batch([prompts[0], *others], [seeds[0], *other_seeds], eager = eager)
    _, c = batch([*others, prompts[0]], [*other_seeds, seeds[0]], eager = eager)
    _, d = batch([*prompts[1:], prompts[0]], [*seeds[1:], seeds[0]], eager = eager)
    _, alone = solo(prompts[0], seeds[0], eager = eager)
    pa, pa2, pb, pc, pd = (_pixels(x) for x in (a, a2, b, c, d))
    [ps] = _pixels([alone])
    rows = _rows_against_solo(a, d, solo_digests, size, repeat = a2)
    first = _same(pa[0], pb[0]) if pa and pb else None
    last = _same(pd[-1], pc[-1]) if pd and pc else None
    aa = _same(pa[0], pa2[0]) if pa and pa2 else None
    return {
        "aa_exact": aa,
        "neighbour_exact": bool(first and last),
        "neighbour_first_max_abs": _max_abs(pa[0], pb[0]) if pa and pb else None,
        "neighbour_last_max_abs": _max_abs(pd[-1], pc[-1]) if pd and pc else None,
        "aa_max_abs": _max_abs(pa[0], pa2[0]) if pa and pa2 else None,
        "replay_exact": bool(_same(pa[0], ps)) if pa else False,
        "replay_max_abs": _max_abs(pa[0], ps) if pa else None,
        "replay_path": "eager" if eager else "graph",
        **rows,
        "b_exact": bool(
            rows.get("rows_exact") and _b_exact(pa[0] if pa else None, ps, pa2[0] if pa2 else None)
        ),
    }


def _held_out_pairs(size: int, prompts: Optional[Sequence[str]] = None) -> list:
    from .diffusion_batch_quality import MIN_PAIRS

    pool = list(prompts or HELD_OUT_PROMPTS)
    n = -(-MIN_PAIRS // int(size)) * int(size)
    return [(pool[i % len(pool)], 7001 + 31 * i) for i in range(n)]


def _held_out_estimate(samples: Sequence[tuple[Sequence[float], float]], size: int) -> float:
    solos = [t for serial, _ in samples for t in serial]
    calls = [t for _, t in samples]
    if not solos or not calls:
        return float("inf")
    pairs = len(_held_out_pairs(size))
    return pairs * percentile(solos, 50) + (pairs // int(size)) * percentile(calls, 50)


class _OverBudget(Exception):
    pass


def _held_out_check(
    solo,
    batch,
    size: int,
    *,
    eager: bool,
    path: str,
    steps: Any,
    budget_s: float,
    estimate_s: float,
    clock: Callable[[], float],
    prompts: Optional[Sequence[str]] = None,
) -> dict:
    from . import diffusion_batch_quality as quality

    if estimate_s > budget_s:
        return {
            "verdict": "SKIPPED",
            "reason": f"estimated {estimate_s:.0f}s, over the {budget_s:.0f}s budget",
        }
    start = clock()

    def within() -> None:
        if clock() - start > max(budget_s, 1.5 * estimate_s):
            raise _OverBudget()

    pairs = _held_out_pairs(size, prompts)
    scores: list = []
    try:
        for i in range(0, len(pairs), int(size)):
            chunk = pairs[i : i + int(size)]
            _, rows = batch([p for p, _ in chunk], [s for _, s in chunk], eager = eager)
            within()
            batched = _pixels(rows)
            for j, (prompt, seed_) in enumerate(chunk):
                _, alone = solo(prompt, seed_)
                within()
                [ref] = _pixels([alone])
                row = batched[j] if j < len(batched) else None
                scores.append(
                    {
                        "psnr": quality.psnr(row, ref),
                        "max_abs": _max_abs(row, ref)
                        if row is not None and ref is not None
                        else None,
                    }
                )
            del rows, batched
    except _OverBudget:
        return {"verdict": "SKIPPED", "reason": f"ran past the {budget_s:.0f}s budget"}
    out = quality.on_device_verdict(scores, size = size, path = path, steps = steps)
    out["elapsed_s"] = round(clock() - start, 3)
    return out


def _rows_against_solo(
    original: Sequence[Any],
    rotated: Sequence[Any],
    solo_digests: Optional[Sequence[Sequence[Optional[str]]]],
    size: int,
    repeat: Optional[Sequence[Any]] = None,
) -> dict:
    if not solo_digests or len(solo_digests) != size:
        return {}
    refs = [set(found) for found in solo_digests]
    stable = all(len(ref) == 1 and None not in ref for ref in refs)
    differ = []
    for order, images, request_of in (
        ("original", list(original or []), lambda slot: slot),
        *((("repeat", list(repeat or []), lambda slot: slot),) if repeat is not None else ()),
        ("rotated", list(rotated or []), lambda slot: (slot + 1) % size),
    ):
        for slot in range(size):
            request = request_of(slot)
            got = _digest(images[slot]) if slot < len(images) else None
            if got is None or got not in refs[request]:
                differ.append({"order": order, "slot": slot, "request": request})
    return {
        "rows_exact": bool(stable and not differ),
        "rows_differ": differ,
        "solo_stable": stable,
    }


def _b_exact(row: Any, alone: Any, again: Any) -> bool:
    """Row 0 of a batch against its solo render: equal, or no further than the same batch rerun (the kernel noise of
    that shape and path)."""
    if row is None or alone is None:
        return False
    if _same(row, alone):
        return True
    replay, floor = _max_abs(row, alone), _max_abs(row, again) if again is not None else None
    return replay is not None and floor is not None and floor > 0 and replay <= floor


def canvas_token(width: Any, height: Any, guidance: Any, steps: Any, layout: Any) -> str:
    """The race's shape identity (canvas, guidance, steps, prompt layout): labels the batched graphs it records."""
    import json
    return json.dumps(
        {
            "w": int(width),
            "h": int(height),
            "g": None if guidance is None else float(guidance),
            "s": None if steps is None else int(steps),
            "l": layout_token(layout),
        },
        sort_keys = True,
    )


def batched_graph_canvas(state: Any, size: int, canvas: Optional[str]) -> bool:
    """Every step-graph handle holds a batch-``size`` graph labelled with ``canvas`` now (GraphedForward keys on tensor
    shapes: a same-size graph of another canvas replays nothing for this one)."""
    if canvas is None:
        return False
    for handle in getattr(state, "cuda_graphs", ()) or ():
        if not hasattr(handle, "_batched"):
            continue
        batched = getattr(handle, "_batched", None) or {}
        cache = getattr(handle, "cache", None) or {}
        labels = getattr(handle, "_batched_canvas", None) or {}
        if not any(
            k in cache and int(v) == int(size) and canvas in (labels.get(k) or ())
            for k, v in batched.items()
        ):
            return False
    return True


def batched_graph_sizes_any(state: Any) -> Optional[set]:
    handles = [h for h in (getattr(state, "cuda_graphs", ()) or ()) if hasattr(h, "_batched")]
    if not handles:
        return None
    held: set = set()
    for handle in handles:
        batched = getattr(handle, "_batched", None) or {}
        cache = getattr(handle, "cache", None) or {}
        held |= {int(v) for k, v in batched.items() if k in cache}
    return held


def batched_graph_sizes(state: Any) -> Optional[set]:
    """Batch sizes every step-graph handle of this load holds a graph for now; None when no handle constrains it.

    Only handles that label their batch-size graphs (GraphedForward ``_batched``) count: they never record one on a
    user's request. Block / segment graphs (BlockGraphSet, offloaded and layer-split loads) record each new layout on
    demand, user calls included, so a size they raced graphed is never missing for them."""
    handles = [h for h in (getattr(state, "cuda_graphs", ()) or ()) if hasattr(h, "_batched")]
    if not handles:
        return None
    held = None
    for handle in handles:
        batched = getattr(handle, "_batched", None) or {}
        cache = getattr(handle, "cache", None) or {}
        sizes = {int(v) for k, v in batched.items() if k in cache}
        held = sizes if held is None else held & sizes
    return held or set()


def layout_token(layout: Any) -> Optional[str]:
    """A persistable token for a prompt layout key (coalesce_prompt_key: token bucket, chunk count), None if unknown."""
    if layout is None:
        return None
    try:
        import json
        return json.dumps(layout, sort_keys = True, default = str)
    except Exception:  # noqa: BLE001
        return repr(layout)


def _enforces_eager(handles: Sequence[Any]) -> bool:
    """Whether batched calls of a size stay eager once that size's batched graphs are dropped: true only when every
    graph handle can drop them. A handle that records on demand (block graphs) would replay graphs again."""
    return all(callable(getattr(handle, "drop_batched", None)) for handle in handles)


def _withhold_unenforceable_eager(verdict: Any, handles: Sequence[Any]) -> Any:
    if (
        isinstance(verdict, dict)
        and verdict.get("promoted")
        and verdict.get("arm") == "batched_eager"
        and not _enforces_eager(handles)
    ):
        return dict(
            verdict,
            promoted = False,
            reason = "the eager arm won, but these graph handles cannot keep batched calls eager (no drop_batched)",
        )
    return verdict


def effective_verdict(
    verdict: dict,
    size: int,
    state: Any,
    layout: Any = None,
) -> dict:
    """``_effective_verdict``, withholding an eager win the load's graph handles could not enforce, or one a batch-size
    graph recorded since (by a later race at another canvas or step count) could replay for these tensor shapes."""
    found = _withhold_unenforceable_eager(
        _effective_verdict(verdict, size, state, layout = layout),
        tuple(getattr(state, "cuda_graphs", ()) or ()),
    )
    if isinstance(found, dict) and found.get("promoted") and found.get("arm") == "batched_eager":
        held = batched_graph_sizes(state)
        if held is not None and int(size) in held:
            return dict(
                found,
                promoted = False,
                reason = "the eager arm won, but a batch-size graph recorded since could replay this size",
            )
    return found


def _effective_verdict(
    verdict: dict,
    size: int,
    state: Any,
    layout: Any = None,
) -> dict:
    """The verdict as it applies now: one won on the graphed arm holds only while a batch-size graph recorded at its
    own canvas exists (user calls never record one; graphs key on tensor shapes, so a same-size graph of another canvas
    serves nothing here) and for the prompt layout it was raced at (another T5 bucket has no graph at the same canvas);
    otherwise the size is admitted only if the eager arm passed on its own. An unknown ``layout`` cannot establish a
    matching graph, nor can a verdict without ``graph_canvas``."""
    if not isinstance(verdict, dict) or verdict.get("arm") != "batched":
        return verdict
    held = batched_graph_sizes(state)
    if held is None:
        return verdict  # no step graphs: the graphed arm ran eager, or on block graphs that record on demand
    if verdict.get("ungraphed") and ungraphed_enabled():
        if int(size) in (batched_graph_sizes_any(state) or set()):
            return dict(
                verdict,
                promoted = False,
                reason = "the win ran without a batch-size graph, but one recorded since could replay this size",
            )
        return verdict
    same_layout = verdict.get("layout") is not None and layout_token(layout) == verdict.get(
        "layout"
    )
    if (
        int(size) in held
        and same_layout
        and batched_graph_canvas(state, size, verdict.get("graph_canvas"))
    ):
        return verdict
    eager = (verdict.get("arms") or {}).get("batched_eager")
    if isinstance(eager, dict):
        # The neighbour check ran on the graphed arm: it vouches for nothing here, so no seeded joins either.
        return dict(
            verdict,
            promoted = bool(eager.get("promoted")),
            arm = "batched_eager",
            path = "eager",
            graph_missing = True,
            neighbour_exact = False,
            replay_exact = False,
            b_exact = False,
            rows_exact = False,
        )
    return dict(verdict, promoted = False, graph_missing = True)


def seeded_join_ok(verdict: Optional[dict]) -> bool:
    if not (
        isinstance(verdict, dict) and verdict.get("promoted") and verdict.get("neighbour_exact")
    ):
        return False
    return verdict.get("rows_exact") is True and bool(verdict.get("b_exact"))
