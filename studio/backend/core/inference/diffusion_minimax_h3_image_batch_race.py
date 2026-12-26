# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A size serves Auto only when it is faster and every batched row is byte-identical to its unbatched render."""

from __future__ import annotations

import random
import time
import weakref
from typing import Any, Callable, Optional, Sequence

from . import diffusion_minimax_h3_image_batch as h3_batch

RACE_SIZES = (2, 4)
_STORE: list = []
_BACKENDS: "weakref.WeakSet" = weakref.WeakSet()


def _store() -> Any:
    if not _STORE:
        from .diffusion_probe_cache import Namespace
        _STORE.append(
            Namespace(
                "h3_image_batch",
                sources = (
                    "diffusion_minimax_h3_image_batch_race.py",
                    "diffusion_minimax_h3_image_batch.py",
                    "diffusion_minimax_h3_image.py",
                    "diffusion_minimax_h3_image_speed.py",
                    "diffusion_fp8_row_quant.py",
                    "video_minimax_h3_rowmod.py",
                    "video_minimax_h3_attn.py",
                    "video_minimax_h3_qknorm.py",
                ),
            )
        )
    return _STORE[0]


def register_backend(backend: Any) -> None:
    try:
        _BACKENDS.add(backend)
    except TypeError:
        pass


def state_of(pipe: Any) -> Optional[Any]:
    for backend in list(_BACKENDS):
        state = getattr(backend, "_state", None)
        if state is not None and getattr(state, "pipe", None) is pipe:
            return state
    return None


def shape_key(width: Any, height: Any, steps: Any) -> str:
    return f"{int(width)}x{int(height)}|s{int(steps)}"


def verdict_key(state: Any, width: Any, height: Any, steps: Any, size: int) -> str:
    from .diffusion_batch_race import load_key
    from .video_minimax_h3_qknorm import qk_rope_batched_enabled, qk_rope_enabled, rocm_refused

    # Per-row or stock q/k norm + RoPE is another arm and needs its own verdict.
    rows = "" if qk_rope_batched_enabled() else "#qkrows"
    try:
        import torch
        stock = not qk_rope_enabled() or rocm_refused(torch)
    except Exception:  # noqa: BLE001
        stock = not qk_rope_enabled()
    qk = "#qkstock" if stock else ""
    # Per-row AdaLN kernels switched off by env or on ROCm need their own verdict.
    from .video_minimax_h3_rowmod import rocm_refused as row_mod_rocm_refused, row_mod_enabled

    try:
        import torch
        rm_stock = not row_mod_enabled() or row_mod_rocm_refused(torch)
    except Exception:  # noqa: BLE001
        rm_stock = not row_mod_enabled()
    rm = "#rmstock" if rm_stock else ""
    # The streamed int8 GEMM changes bytes and speed, so it needs its own verdict.
    i8 = ""
    try:
        from .diffusion_minimax_h3_image_speed import speed_levers

        pipe = getattr(state, "pipe", None)
        if "h3_int8_gemm_streamed" in (speed_levers(pipe) or ()):
            i8 = "#i8s"
            # a Linear left the GEMM mid-session: a mixed route
            if any(
                int(getattr(s, "left_gemm", 0) or 0) > 0
                for s in getattr(pipe, "_unsloth_h3_streamers", None) or ()
            ):
                i8 = "#i8sx"
        # the pageable DiT stream copies on the compute stream: its timing is not the pinned prefetch's
        from .diffusion_minimax_h3_image import ATTENTION_SAVED_ATTR, ModuleListStreamer

        # A batched call must have matched the current solo attention route byte for byte.
        saved = getattr(pipe, ATTENTION_SAVED_ATTR, None)
        if saved and any(
            getattr(m.processor, "_unsloth_int8_image_2k", False) and m.processor._unsloth_int8
            for m in saved[0]
        ):
            i8 += "#gfx1151_2k"
        if any(
            isinstance(s, ModuleListStreamer)
            and getattr(s, "_unsloth_role", None) == "transformer"
            and int(getattr(s, "streamed", 0) or 0) > 0
            for s in getattr(pipe, "_unsloth_h3_streamers", None) or ()
        ):
            i8 += "#pg"
        # two cards share the lockstep steps, the batched call runs on one
        if getattr(pipe, "_unsloth_h3_split_card", None) is not None:
            i8 += "#two_cards"
    except Exception:  # noqa: BLE001
        pass
    return f"{load_key(state)}#{shape_key(width, height, steps)}#k{int(size)}{rows}{qk}{rm}{i8}"


def lookup(state: Any, width: Any, height: Any, steps: Any, size: int) -> Optional[dict]:
    from .diffusion_batch_race import card_of

    card = card_of(state)
    if card is None:
        return None
    try:
        found = _store().get(card, verdict_key(state, width, height, steps, size))
    except Exception:  # noqa: BLE001 - an unreadable store is no verdict
        return None
    return found if isinstance(found, dict) else None


def record(state: Any, width: Any, height: Any, steps: Any, size: int, verdict: dict) -> bool:
    from .diffusion_batch_race import card_of

    card = card_of(state)
    if card is None:
        return False
    try:
        return bool(
            _store().put(card, verdict_key(state, width, height, steps, size), dict(verdict))
        )
    except Exception:  # noqa: BLE001 - a cache write never fails the race
        return False


def serves(verdict: Any) -> bool:
    return bool(
        isinstance(verdict, dict)
        and verdict.get("promoted")
        and verdict.get("engaged")
        and verdict.get("rows_exact")
        and verdict.get("solo_exact")
    )


def measured_size(
    pipe: Any,
    width: Any,
    height: Any,
    steps: Any,
    images: int,
    canvas: Any = None,
) -> Optional[int]:
    if images < 2:
        return None
    state = state_of(pipe)
    if state is None:
        return None
    try:
        from .diffusion import _race_adapters_active
        if _race_adapters_active(getattr(state, "pipe", None)):
            # The race refuses an adapted load, so its verdicts were measured adapter-free.
            return None
    except Exception:  # noqa: BLE001 - unreadable adapters: no verdict
        return None
    try:
        verdict = lookup(state, width, height, steps, images)
    except Exception:  # noqa: BLE001
        return None
    if not serves(verdict):
        return None
    if canvas is not None and verdict.get("canvas") is not None:
        if [int(x) for x in verdict["canvas"]] != [int(x) for x in canvas]:
            return None
    return int(images)


def _pixels(images: Sequence[Any]) -> list:
    from .diffusion_batch_race import _pixels as pixels
    return pixels(images)


def _all_same(a: list, b: list) -> bool:
    from .diffusion_batch_race import _same
    return len(a) == len(b) and bool(a) and all(_same(x, y) for x, y in zip(a, b))


def run_race(
    generate: Callable[..., dict],
    state: Any,
    *,
    idle: Callable[[], bool],
    width: int,
    height: int,
    steps: int,
    guidance: Optional[float] = None,
    sizes: Sequence[int] = RACE_SIZES,
    repeats: int = 5,
    accuracy: bool = True,
    seed: int = 0,
    persist: bool = True,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """``idle`` is checked before every render: a request that starts waiting aborts the race."""
    from . import diffusion_batch_race as race
    from .diffusion_minimax_h3_image import H3_IMAGE_GUIDANCE

    bad = race.invalid_race_sizes(list(sizes))
    if bad:
        raise ValueError(bad)
    if not idle():
        raise race.RaceRefused("a request holds or waits for the generation slot")
    pipe = getattr(state, "pipe", None)
    rng = random.Random(seed)
    prompt = race.RACE_PROMPTS[0]
    common = {
        "width": int(width),
        "height": int(height),
        "steps": int(steps),
        # guidance-distilled: generate()'s own default (0) is refused
        "guidance": float(H3_IMAGE_GUIDANCE if guidance is None else guidance),
        "live_preview": False,
    }
    configuration = race._execution_configuration(state)
    report: dict = {
        "kind": "h3_image_batched_forward",
        "arms": [h3_batch.MODE_OFF, h3_batch.MODE_ON],
        "width": int(width),
        "height": int(height),
        "steps": int(steps),
        "sizes": {},
    }

    class _Aborted(Exception):
        pass

    def render(arm: str, seeds: list) -> tuple[float, list, dict]:
        if not idle():
            raise _Aborted()
        with h3_batch.forced_arm(arm):
            start = clock()
            out = generate(prompt = prompt, seeds = list(seeds), batch_size = len(seeds), **common)
            took = clock() - start
        stats = dict(getattr(pipe, "_unsloth_h3_last_stats", None) or {})
        stats["refusal"] = getattr(pipe, "_unsloth_h3_together_refusal", None)
        return took, list(out.get("images") or []), stats

    for size in sorted({int(k) for k in sizes}, reverse = True):
        seeds = [1000 + 7 * i for i in range(size)]
        verdict: dict
        try:
            # Untimed warm-ups; the batched one also shows whether its rows really share a call.
            render(h3_batch.MODE_OFF, seeds)
            _, _, warm = render(h3_batch.MODE_ON, seeds)
            batched = list(warm.get("batched") or [])
            if batched != [size]:
                report["sizes"][str(size)] = {
                    "promoted": False,
                    "engaged": False,
                    "skipped": f"the batched forward did not run all {size} rows as one call here "
                    f"(batched {batched or 'off'}; {warm.get('refusal') or 'no refusal'}): nothing to judge",
                    "size": size,
                }
                continue
            samples: list = []
            last: dict = {}
            for _ in range(max(1, int(repeats))):
                order = [h3_batch.MODE_OFF, h3_batch.MODE_ON]
                rng.shuffle(order)
                times: dict = {}
                for arm in order:
                    times[arm], last[arm], stats = render(arm, seeds)
                    if arm == h3_batch.MODE_ON and list(stats.get("batched") or []) != [size]:
                        raise RuntimeError(
                            f"the batched arm stopped running {size} rows as one call "
                            f"({stats.get('batched')})"
                        )
                samples.append(([times[h3_batch.MODE_OFF]], times[h3_batch.MODE_ON]))
            judged = race.judge(samples, seed = seed)
            verdict = dict(
                judged,
                engaged = True,
                size = size,
                canvas = list(warm.get("canvas") or ()) or None,
                placement = warm.get("placement"),
                t = time.time(),
            )
            exact: dict = {"rows_exact": False, "solo_exact": False}
            if accuracy:
                on, off = _pixels(last[h3_batch.MODE_ON]), _pixels(last[h3_batch.MODE_OFF])
                solo = []
                for index in sorted({0, size - 1}):
                    solo.append((index, _pixels(render(h3_batch.MODE_OFF, [seeds[index]])[1])))
                exact = {
                    "rows_exact": _all_same(on, off),
                    "solo_exact": all(
                        len(px) == 1 and _all_same(px, [on[i]]) and _all_same(px, [off[i]])
                        for i, px in solo
                    ),
                    "rows_max_abs": max(
                        (race._max_abs(a, b) or 0 for a, b in zip(on, off)), default = None
                    ),
                }
            verdict.update(exact)
            if verdict["promoted"] and not accuracy:
                verdict["promoted"] = False
                verdict["reason"] += "; no exactness check (accuracy off): not promoted"
            elif verdict["promoted"] and not (exact["rows_exact"] and exact["solo_exact"]):
                verdict["promoted"] = False
                verdict["reason"] += "; batched rows are not bit-identical to their solo renders"
        except _Aborted:
            report["sizes"][str(size)] = {"aborted": "a request started waiting for the slot"}
            report["aborted"] = True
            break
        except Exception as exc:  # noqa: BLE001 - only a capacity failure is a verdict; anything else raises
            if not race._capacity_failure(exc):
                raise
            reason = f"out of memory at batch {size}: {str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__}"
            exc.__traceback__ = None
            del exc
            race._release_cached()
            verdict = {
                "promoted": False,
                "engaged": False,
                "failed": reason,
                "size": size,
                "t": time.time(),
            }
        if race._execution_configuration(state) != configuration:
            raise race.RaceRefused(
                "the load's execution configuration changed during the race; race it again"
            )
        verdict["serves"] = serves(verdict)
        if persist and not verdict.get("failed"):
            # A capacity failure is not a measurement, so it is never stored.
            verdict["persisted"] = record(state, width, height, steps, size, verdict)
        elif persist:
            verdict["persisted"] = False
        report["sizes"][str(size)] = verdict
    return report
