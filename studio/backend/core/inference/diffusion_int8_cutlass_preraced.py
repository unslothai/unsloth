# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pre-raced CUTLASS INT8 race verdicts shipped for common cards (``int8_cutlass_preraced/*.json``).

A fresh install has no stored race verdict, so its int8 weight shapes run the Triton kernel until the deferred race
has run between renders (priced since #21954; on an RTX 3090 FLUX.3 Klein first session that costs about 4% end to
end). A table raced on the same card model and build seeds this card's race cache with the shapes it has no verdict
for, so the first load serves those winners as a returning session does. Image loads that arm the sustained
whole-step check are seeded: the card still confirms the winners itself after the first image, and its veto persists
as before. A video backend load (``video_load_scope``) is seeded too: it never runs the whole-step check (nor does its
own load-time race), and a tile choice cannot change the output (exact int32 accumulation, every tile passed the
bit-exact probe), so a table raced on this card model and build replaces only the load-time race. ``PRERACED_VIDEO_ENV=0`` races video loads as before;
``UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER=0`` image loads, the sm75 family and ``STEP_CHECK=0`` image loads race as before.

A table is used only where card name, compute capability, memory (even GiB) and the rest of the race cache key match (the
CUTLASS library and race code digest, today's Triton tiles, the race switches), except the driver; the card's power
limit must be within 10% of the one the table was raced at. torch, CUDA and Triton may differ (``portable_key``): the
CUTLASS kernels are one prebuilt file, so only the Triton kernel they beat can have moved. A table of another build is
confirmed against this build's Triton kernel: an image load by its whole-step check, a video load by ``confirm``, which
times each seeded tile it plans once and drops the slower ones, so those race at load as without a table. It never
replaces a shape the card has an entry for (raced, partial or skipped), and never writes the step / render-check
tables, so a local verdict and a stored veto always win. ``UNSLOTH_DIFFUSION_INT8_CUTLASS_PRERACED=0`` seeds nothing,
and drops the seeded shapes whose seeded points the card has not re-raced."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

PRERACED_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_PRERACED"
PRERACED_VIDEO_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_PRERACED_VIDEO"
FORMAT = 1
_DIR = Path(__file__).resolve().parent / "int8_cutlass_preraced"
# race cache key fields that differ between two units of one card model without moving its race winners
_LOCAL_FIELDS = ("power_w=", "driver=")
_MARKERS = ("skipped", "unseen")
# a power cap (or raised limit) past this share of the table's raced limit races on the card instead
_POWER_TOLERANCE = 0.10


def enabled() -> bool:
    raw = (os.environ.get(PRERACED_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def video_enabled() -> bool:
    """Video loads seeded too (``PRERACED_VIDEO_ENV=0``: they race at load, as before)."""
    raw = (os.environ.get(PRERACED_VIDEO_ENV) or "").strip().lower()
    return enabled() and raw not in ("0", "off", "false", "no")


# True for the length of a video backend load (``video_load_scope``); image loads arm the deferred race instead.
_VIDEO_LOAD: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_int8_preraced_video_load", default = False
)


@contextlib.contextmanager
def video_load():
    token = _VIDEO_LOAD.set(True)
    try:
        yield
    finally:
        _VIDEO_LOAD.reset(token)


def video_load_scope(fn: Any) -> Any:
    """Decorator: ``fn`` (the video backend's load) runs inside ``video_load``."""

    @functools.wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        with video_load():
            return fn(*args, **kwargs)

    return wrapped


def in_video_load() -> bool:
    """Inside a video backend load, video seeding on."""
    return bool(_VIDEO_LOAD.get()) and video_enabled()


def provenance_key(ckey: str) -> str:
    return ckey + "|preraced"


def seed_key(ckey: str, mem_gib: int) -> str:
    """The race cache key ``ckey`` without its per-unit fields, with the card's memory after its capability."""
    fields = [f for f in ckey.split("|") if not f.startswith(_LOCAL_FIELDS)]
    return "|".join(fields[:2] + [f"mem_gib={int(mem_gib)}"] + fields[2:])


# where ``seed_key`` holds torch, CUDA and Triton
_BUILD_FIELDS = slice(3, 6)


def portable_key(key: str) -> Optional[str]:
    """``seed_key`` without the build (torch, CUDA, Triton), or None where no table applies: no Triton, or an sm8x card
    whose Triton spills (3.8 on, without the prefetch fix), a today's path no table was raced against. With the fix
    Triton builds a kernel near the one of 3.7, not the same, so the flag leaves the key too and the check decides."""
    fields = key.split("|")
    try:
        version = tuple(int(x) for x in fields[_BUILD_FIELDS][2].split(".")[:2])
    except (IndexError, ValueError):
        return None
    out = fields[: _BUILD_FIELDS.start] + fields[_BUILD_FIELDS.stop :]
    for i, field in enumerate(out):
        if field.startswith("today="):
            if field.endswith("+fix=False") and version >= (3, 8) and fields[1].startswith("8."):
                return None
            out[i] = field.rsplit("+fix=", 1)[0]
    return "|".join(out)


def _build(key: str) -> tuple:
    return tuple(key.split("|")[_BUILD_FIELDS])


def _build_order(key: str) -> tuple:
    import re
    torch_v, _cuda, triton_v = _build(key)
    return tuple(tuple(int(x) for x in re.findall(r"\d+", v)[:3]) for v in (triton_v, torch_v))


def find(key: str) -> Optional[tuple]:
    """(file name, table, raced on this very build) for the seed key ``key``, or None. Of several tables that only the
    build tells apart, the exact one, else the one raced on the newest build."""
    exact = tables().get(key)
    if exact is not None:
        return (*exact, True)
    want = portable_key(key)
    found = [k for k in tables() if want is not None and portable_key(k) == want]
    return (*tables()[max(found, key = _build_order)], False) if found else None


def mem_gib(total_bytes: int) -> int:
    """A card's memory as the even GiB count it is sold by. CUDA always reports under the label (an RTX 4090's 24 GiB
    reads ~23.6, an L4's 24 GB ~22.0, a T4's 16 GB ~14.7), so rounding up to even GiB keeps one model on one key."""
    return int(math.ceil(int(total_bytes) / 2**31 - 1e-9)) * 2


def _mem_gib(index: int) -> int:
    import torch
    return mem_gib(torch.cuda.get_device_properties(index).total_memory)


def _valid_hit(hit: Any) -> bool:
    if not isinstance(hit, dict) or not hit:
        return False
    for m, v in hit.items():
        if not (isinstance(m, str) and m.isdigit()):
            return False
        if not (v is None or v in _MARKERS or (type(v) is int and v >= 0)):
            return False
    return True


def _valid(doc: Any) -> bool:
    if (
        not isinstance(doc, dict)
        or doc.get("format") != FORMAT
        or not isinstance(doc.get("key"), str)
    ):
        return False
    race, rows = doc.get("race"), doc.get("rows", {})
    if not isinstance(race, dict) or not race or not isinstance(rows, dict):
        return False
    if not all(isinstance(s, str) and s.startswith("(") and _valid_hit(h) for s, h in race.items()):
        return False
    card = doc.get("card")
    if not isinstance(card, dict) or isinstance(card.get("power_w"), bool):
        return False
    try:
        power = float(card.get("power_w"))
    except (TypeError, ValueError):
        return False
    if not math.isfinite(power) or power <= 0:
        return False  # unmatchable: ``_power_ok`` needs the raced power limit
    # a row bucket the table has no verdict for would make every seeded load race that shape
    return all(
        s in race
        and isinstance(b, list)
        and all(
            type(x) is int and x > 0 and race[s].get(str(x), _MARKERS[0]) not in _MARKERS for x in b
        )
        for s, b in rows.items()
    )


@lru_cache(maxsize = 1)
def tables() -> dict:
    """{seed key: (file name, table)} of every valid shipped table; a key two files claim is dropped (ambiguous)."""
    out: dict = {}
    dup: set = set()
    try:
        files = sorted(_DIR.glob("*.json"))
    except Exception:  # noqa: BLE001
        return {}
    for path in files:
        try:
            doc = json.loads(path.read_text(encoding = "utf-8"))
        except Exception:  # noqa: BLE001 - an unreadable table seeds nothing
            continue
        if not _valid(doc):
            continue
        if doc["key"] in out:
            dup.add(doc["key"])
        out[doc["key"]] = (path.name, doc)
    for key in dup:
        out.pop(key, None)
    return out


def _seeded_points(cur: Any, seeded: Any) -> set:
    """The points of a cache entry that still hold the tile a table seeded them with (markers never count): the
    card's own verdict is any point it raced since, a lent bucket or a new row bucket beside them included."""
    if not isinstance(cur, dict) or not isinstance(seeded, dict):
        return set()
    return {m for m, v in seeded.items() if v not in _MARKERS and m in cur and cur[m] == v}


def _unseed(
    table: dict,
    ckey: str,
    only: Optional[dict] = None,
) -> Optional[set]:
    """Drop every point a table seeded that still holds the seeded tile. A shape left without its fixed points races
    again on the next load (``_cutlass_plan``), and buckets lent from a dropped point (or from a bucket lent from one)
    go with it. A shape left with nothing also loses the row record the table gave it. ``only``: just these {shape key:
    points}. Returns the shape keys it touched, or None when nothing was seeded."""
    prov = table.get(provenance_key(ckey))
    if not isinstance(prov, dict):
        return None
    touched: set = set()
    from .diffusion_int8_gemm import _inherit_cache_key, _rows_cache_key

    cached = table.get(ckey)
    rows = table.get(_rows_cache_key(ckey))
    lent = table.get(_inherit_cache_key(ckey))
    seeded_rows = prov.get("rows") or {}
    for skey, val in list((prov.get("race") or {}).items()):
        if only is not None and skey not in only:
            continue
        cur = cached.get(skey) if isinstance(cached, dict) else None
        gone = _seeded_points(cur, val)
        if only is not None:
            gone &= set(only[skey])
            prov["race"][skey] = {m: v for m, v in val.items() if m not in gone}
        for m in gone:
            cur.pop(m)
        # buckets lent from a dropped point go too, and buckets lent from those
        lent_here = lent.get(skey) if isinstance(lent, dict) else None
        while isinstance(lent_here, dict):
            more = [b for b, src in lent_here.items() if str(src) in gone]
            if not more:
                break
            for b in more:
                lent_here.pop(b)
                gone.add(str(b))
                if isinstance(cur, dict):
                    cur.pop(b, None)
        if isinstance(lent_here, dict) and not lent_here:
            lent.pop(skey)
        if gone:
            touched.add(skey)
        if isinstance(cur, dict) and not any(v not in _MARKERS for v in cur.values()):
            cached.pop(skey)
            got = rows.get(skey) if isinstance(rows, dict) else None
            was = seeded_rows.get(skey)
            if isinstance(got, list) and isinstance(was, list) and set(got) <= set(was):
                rows.pop(skey)
    if only is None:
        table.pop(provenance_key(ckey), None)
    return touched


def _power_ok(ckey: str, doc: dict) -> bool:
    """This card's power limit is within ``_POWER_TOLERANCE`` of the table's (unknown on either side: no)."""
    mine = next((f.split("=", 1)[1] for f in ckey.split("|") if f.startswith("power_w=")), "")
    theirs = str((doc.get("card") or {}).get("power_w") or "")
    try:
        a, b = float(mine), float(theirs)
    except ValueError:
        return False
    return math.isfinite(a) and math.isfinite(b) and b > 0 and abs(a - b) <= _POWER_TOLERANCE * b


def _forget(g8: Any, index: int, skeys: set) -> None:
    """This process's plan of the unseeded shapes, so this load plans them from the cache again (a reload keeps the
    card's plan across ``_swap_reset``)."""
    for d in (g8._CUT_PLAN, g8._CUT_DONE, g8._CUT_HUGE_UNSEEN):
        held = d.get(index)
        for key in [k for k in (held or ()) if repr(k) in skeys]:
            if isinstance(held, set):
                held.discard(key)
            else:
                held.pop(key, None)
    held = g8._CUT_INHERITED.get(index)
    for kp in [kp for kp in (held or ()) if repr(kp[0]) in skeys]:
        held.pop(kp, None)


def seed(
    index: int,
    logger: Any = None,
    image_load: bool = True,
    video_load: bool = False,
) -> int:
    """Seed card ``index``'s race cache from a matching shipped table (``find``), once per process and cache key;
    returns how many weight shapes it seeded. ``image_load``: a load that arms the whole-step check after its first
    image; ``video_load``: a video backend load (``in_video_load``), which races at load and runs no such check (any
    other load only applies the kill switch). Never raises."""
    try:
        import torch

        from . import diffusion_int8_cutlass as cut
        from . import diffusion_int8_gemm as g8

        if not g8.cutlass_wanted(torch.cuda.get_device_capability(index)):
            return 0
        ckey = g8._cut_cache_key(index)
        on = enabled() and (
            (cut.step_check_enabled() and bool(image_load))
            or (bool(video_load) and video_enabled())
        )
        state = (ckey, on, enabled())
        if not ckey or g8._CUT_PRERACED.get(index) == state:
            return 0
        g8._CUT_PRERACED[index] = state
        if not on:
            # the kill switch, or no whole-step check to confirm the shipped winners here
            if not enabled():
                table = g8._cut_cache_read()
                touched = _unseed(table, ckey)
                if touched is not None:
                    g8._cut_cache_write(table)
                    # every card of this process on the key planned from the seeded entry, not only this one
                    for i in {index} | {i for i, k in list(g8._CUT_CKEY.items()) if k == ckey}:
                        _forget(g8, i, touched)
            return 0
        mem = _mem_gib(index)
        found = find(seed_key(ckey, mem))
        if found is not None and not _power_ok(ckey, found[1]):
            if logger is not None:
                logger.info(
                    "diffusion.int8_gemm: the pre-raced CUTLASS verdicts for this card model were raced at %s W; "
                    "cuda:%d runs at %s W, so it races them itself",
                    (found[1].get("card") or {}).get("power_w") or "?",
                    index,
                    next((f[8:] for f in ckey.split("|") if f.startswith("power_w=")), "") or "?",
                )
            return 0
        if found is None:
            if logger is not None:
                logger.info(
                    "diffusion.int8_gemm: no pre-raced CUTLASS verdicts ship for %s (sm_%s, %d GiB) that fit this build: "
                    "shapes without a stored verdict race on this card",
                    ckey.split("|", 1)[0],
                    ckey.split("|", 2)[1].replace(".", ""),
                    mem,
                )
            return 0
        name, doc, same_build = found
        table = g8._cut_cache_read()
        rkey = g8._rows_cache_key(ckey)
        cached = table.get(ckey) if isinstance(table.get(ckey), dict) else {}
        rows = table.get(rkey) if isinstance(table.get(rkey), dict) else {}
        prov = table.get(provenance_key(ckey))
        prov = prov if isinstance(prov, dict) else {}
        seeded = dict(prov.get("race") or {})
        seeded_rows = dict(prov.get("rows") or {})
        # {shape key: seeded points not yet timed against this build's Triton kernel} (``confirm``)
        unchecked = dict(prov.get("unchecked") or {})
        added = 0
        for skey, hit in doc["race"].items():
            if skey in cached:
                continue  # this card's own entry wins, complete or not
            hit = dict(hit)
            if not same_build:
                huge = str(cut._RACE_M_HUGE)
                if not video_load and type(hit.get(huge)) is int:
                    # the whole-step check does not reach these rows: raced after the first image that has them
                    hit[huge] = g8._CUT_UNSEEN
                points = [m for m, v in hit.items() if type(v) is int]
                if points:
                    unchecked[skey] = points
            cached[skey] = hit
            seeded[skey] = dict(hit)
            added += 1
            got = doc.get("rows", {}).get(skey)
            if got and skey not in rows:
                rows[skey] = list(got)
                seeded_rows[skey] = list(got)
        pkey = provenance_key(ckey)
        if not added:
            order = list(table)
            if pkey in table and order.index(pkey) < len(order) - g8._CUT_CACHE_MAX // 2:
                # keep the provenance record clear of the cache's oldest-first trim (it rescues only inheritance)
                table[pkey] = table.pop(pkey)
                g8._cut_cache_write(table)
            return 0
        for name_, val in ((ckey, cached), (rkey, rows)):
            table.pop(name_, None)
            table[name_] = val
        table.pop(pkey, None)
        table[pkey] = {"table": name, "race": seeded, "rows": seeded_rows}
        if unchecked:
            table[pkey]["unchecked"] = unchecked
        g8._cut_cache_write(table)
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: %d weight shape(s) on cuda:%d start from the CUTLASS race verdicts pre-raced "
                "on this card model (%s%s); %s (%s=0 races them here)",
                added,
                index,
                name,
                "" if same_build else ", torch %s, CUDA %s, Triton %s" % _build(doc["key"]),
                "the whole-step check still confirms them here"
                if image_load
                else "this video load skips their load-time race, outputs unchanged"
                if same_build
                else "this video load times them once instead of racing, outputs unchanged",
                PRERACED_ENV if image_load else PRERACED_VIDEO_ENV,
            )
        return added
    except Exception:  # noqa: BLE001 - no seed: the card races as before
        return 0


def _keeps(m: int, tile: Any, today: Any) -> bool:
    """Whether the seeded tile (a callable, as ``today``) is no slower than today's path at ``m`` rows (1% allowed, as in
    the whole-step check), by the race's own timings: a clear win in short bursts is enough below 8192 rows; else, and
    always from there on, each kernel runs back to back with today's (``cut.paired_cost_us``), since short bursts flatter
    CUTLASS on a power-capped card."""
    from . import diffusion_int8_cutlass as cut

    fns, limit = {"today": today, "tile": tile}, 1.0 + cut._STEP_VETO
    if m < cut._HUGE_M or not cut.sustained_for(m):
        us = cut.time_us(fns)
        if not cut.sustained_for(m) or us["tile"] <= us["today"] * (1.0 - cut._QUICK_WIN):
            return us["tile"] <= us["today"] * limit
    us = cut.paired_cost_us(fns, "today")
    return us["tile"] <= us["today"] * limit


def _card(index: int) -> Any:
    import torch
    return torch.device("cuda", index)


def _slower(index: int, key: tuple, dtypes: tuple, points: dict) -> tuple:
    """({row point} whose seeded tile loses to this build's Triton kernel, {row point} timed) of the weight shape ``key``
    (``g8._cut_key``) and its {row point: seeded tile}, on random operands drawn on the card."""
    import torch

    from . import diffusion_int8_cutlass as cut
    from . import diffusion_int8_gemm as g8

    (n, k, *_names, has_bias), (xs_dt, ws_dt) = key, dtypes
    dev = _card(index)
    fam = cut.family(torch.cuda.get_device_capability(index))
    act = cut.out_dtype_for(fam)
    known = cut.probed_tiles(index)
    lost = {m for m, tile in points.items() if tile not in known}
    fits = [m for m in points if m not in lost and g8._huge_race_fits(dev, int(m), n, k)]
    if not fits:
        return lost, set(lost)
    top = max(int(m) for m in fits)
    g = torch.Generator(device = dev).manual_seed(7)
    w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8, device = dev)
    ws = (torch.rand(n, generator = g, device = dev) * 1e-3 + 1e-5).to(ws_dt)
    bias = (torch.randn(n, generator = g, device = dev) * 0.1).to(act) if has_bias else None
    rows = torch.randint(-127, 128, (top, k), generator = g, dtype = torch.int8, device = dev)
    scales = (torch.rand(top, generator = g, device = dev) * 0.02 + 1e-4).to(xs_dt)
    with torch.cuda.device(dev):
        for m in fits:
            a, xs, tile = rows[: int(m)], scales[: int(m)], points[m]
            if not cut.eligible(a, w, xs, ws, bias, act) or not _keeps(
                int(m),
                lambda: cut.launch(a, w, xs, ws, bias, fam, tile, act),
                lambda: g8._launch_or_ref(index, a, w, xs, ws, bias),
            ):
                lost.add(m)
        # up to ~1-2 GB of operands and outputs, handed back before the next shape as the race does
        del a, w, ws, xs, bias, rows, scales
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    return lost, lost | set(fits)


def confirm(
    index: int,
    recs: list,
    logger: Any = None,
) -> int:
    """A video load on another build than its table: time the seeded tiles of the weight shapes in ``recs`` against this
    build's Triton kernel and drop the slower ones, which then race in this load as without a table. Each point is timed
    once per card and build (the race cache keeps what is left); one without room for its operands waits for the next
    load. Returns the points dropped. Never raises."""
    import time
    try:
        import torch

        from . import diffusion_int8_cutlass as cut
        from . import diffusion_int8_gemm as g8

        ckey = g8._cut_cache_key(index)
        table = g8._cut_cache_read() if ckey else {}
        prov = table.get(provenance_key(ckey)) if ckey else None
        left = prov.get("unchecked") if isinstance(prov, dict) else None
        if not isinstance(left, dict) or not left:
            return 0
        t0, cached = time.perf_counter(), table.get(ckey) or {}
        act = cut.out_dtype_for(cut.family(torch.cuda.get_device_capability(index)))
        dev = _card(index)
        shapes, xs_dts = {}, {}
        for module, rec in recs:
            kind, weight = rec[0], rec[3]
            wq, ws = g8._payload(kind, weight)
            n, k = int(wq.shape[0]), int(wq.shape[1])
            if (kind, k) not in xs_dts:
                xs_dts[(kind, k)] = g8._xs_dtype(kind, weight, k, dev, act)
            pair = (xs_dts[(kind, k)], ws.dtype)
            shapes[g8._cut_key(n, k, *pair, getattr(module, "bias", None) is not None)] = pair
        shapes = {repr(key): (key, pair) for key, pair in shapes.items() if repr(key) in left}
        if not shapes:
            return 0
        results: dict = {}
        count, failed = 0, None
        for skey, (key, dtypes) in shapes.items():
            seeded = {m: v for m, v in prov["race"][skey].items() if m in left[skey]}
            # a point this card raced since holds its own verdict
            points = {m: seeded[m] for m in _seeded_points(cached.get(skey), seeded)}
            try:
                lost, timed = _slower(index, key, dtypes, points)
            except Exception as exc:  # noqa: BLE001 - this shape races, as without a table
                # the text alone: a kept traceback holds the operands on the card
                lost, timed, failed = set(points), set(points), str(exc) or type(exc).__name__
            count += len(timed)
            results[skey] = (lost, {m for m in left[skey] if m in points and m not in timed})
        # read again: whatever else was stored while the kernels were timed stays
        table = g8._cut_cache_read()
        prov = table.get(provenance_key(ckey))
        left = prov.get("unchecked") if isinstance(prov, dict) else None
        if not isinstance(left, dict):
            return 0
        dropped = {skey: lost for skey, (lost, _wait) in results.items() if lost}
        for skey, (_lost, wait) in results.items():
            left[skey] = [m for m in left.get(skey) or () if m in wait]
            if not left[skey]:
                left.pop(skey)
        if not left:
            prov.pop("unchecked")
        touched = _unseed(table, ckey, dropped) if dropped else set()
        g8._cut_cache_write(table)
        if touched:
            for i in {index} | {i for i, key in list(g8._CUT_CKEY.items()) if key == ckey}:
                _forget(g8, i, touched)
        lost_n = sum(len(v) for v in dropped.values())
        if logger is not None and count:
            logger.info(
                "diffusion.int8_gemm: %d pre-raced CUTLASS verdict(s) on cuda:%d timed against this build's Triton "
                "kernel in %.1f s: %d slower, raced again now%s",
                count,
                index,
                time.perf_counter() - t0,
                lost_n,
                f" ({failed})" if failed is not None else "",
            )
        return lost_n
    except Exception:  # noqa: BLE001 - the seeded winners stand
        return 0


def export(
    table: dict,
    mem_gib: int,
    source: Optional[dict] = None,
) -> list:
    """The shippable tables in a card's race cache file ``table``: one per race cache key, raced points only (buckets a
    serving point lent its tile to and seeded shapes never ran here are left out)."""
    from . import diffusion_int8_cutlass as cut
    from .diffusion_int8_gemm import _inherit_cache_key, _rows_cache_key, _sources_digest
    from utils.wheel_utils import I8GEMM_VERSION

    out = []
    for ckey, entry in table.items():
        if not isinstance(entry, dict) or not entry or "|step=" in ckey:
            continue
        if ckey.endswith(("|rows", "|inherited", "|preraced")):
            continue
        if not all(isinstance(s, str) and s.startswith("(") for s in entry):
            continue
        lent = table.get(_inherit_cache_key(ckey))
        lent = lent if isinstance(lent, dict) else {}
        prov = table.get(provenance_key(ckey))
        never_raced = prov.get("race", {}) if isinstance(prov, dict) else {}
        rows = table.get(_rows_cache_key(ckey))
        rows = rows if isinstance(rows, dict) else {}
        race: dict = {}
        kept_rows: dict = {}
        first = min(cut._RACE_M)
        huge = str(cut._RACE_M_HUGE)
        for skey, hit in entry.items():
            if not isinstance(hit, dict):
                continue
            # neither a point seeded here and never re-raced, nor a bucket lent from another point
            mine = _seeded_points(hit, never_raced.get(skey)) | set(lent.get(skey) or {})
            hit = {m: v for m, v in hit.items() if m not in mine}
            if not _valid_hit(hit):
                continue
            # only buckets the table has a verdict for (a lent bucket's row would make the shape race)
            got = rows.get(skey)
            got = [
                x
                for x in (got if isinstance(got, list) else [])
                if type(x) is int and hit.get(str(x), _MARKERS[0]) not in _MARKERS
            ]
            # every point a fresh card reads back (``_cut_misses``), else the shape would race there anyway
            need = {first, *cut.large_points(got or None)}
            # the 16384-row point: any verdict (None = Triton won) or "unseen", never missing or "skipped"
            huge_ok = hit.get(huge, _MARKERS[0]) != _MARKERS[0]
            if huge_ok and all(hit.get(str(m), _MARKERS[0]) not in _MARKERS for m in need):
                race[skey] = hit
                if got:
                    kept_rows[skey] = got
        if not race:
            continue
        fields = ckey.split("|")
        if len(fields) < 2:
            continue
        card = {
            f.split("=", 1)[0]: f.split("=", 1)[1] for f in fields if f.startswith(_LOCAL_FIELDS)
        }
        doc = {
            "format": FORMAT,
            "key": seed_key(ckey, mem_gib),
            "card": dict(card, name = fields[0], capability = fields[1], mem_gib = int(mem_gib)),
            "source": dict(source or {}),
            # the race code alone (no library bytes): what ``stale_reasons`` checks on CPU
            "race_code": _sources_digest(None),
            "key_code": key_code(),
            "library": I8GEMM_VERSION,
            "race": race,
            "rows": kept_rows,
        }
        if _valid(doc):  # e.g. no power limit read (no NVML): unmatchable, never shipped
            out.append(doc)
    return out


def file_name(doc: dict) -> str:
    """``<card>_<GiB>g_<key hash>.json``: one file per card model and build."""
    import hashlib
    import re

    name = re.sub(r"[^a-z0-9_-]+", "_", doc["card"]["name"].replace("NVIDIA ", "").lower()).strip(
        "_"
    )
    return f"{name}_{doc['card']['mem_gib']}g_{hashlib.sha256(doc['key'].encode()).hexdigest()[:10]}.json"


def key_code() -> str:
    """The code that builds a table's key (the race cache key, today's tiles, the power read, ``seed_key``,
    ``mem_gib``): an edit there can orphan every shipped table without moving the race code digest."""
    import hashlib
    import sys

    from . import diffusion_int8_gemm as g8

    h = hashlib.sha256(b"key-format=1\n")
    h.update(
        g8._code(g8.__file__, ("_cut_cache_key", "_today_tiles", "_card_power_limit_w")).encode()
    )
    h.update(
        g8._code(sys.modules[__name__].__file__, ("seed_key", "mem_gib", "_LOCAL_FIELDS")).encode()
    )
    return h.hexdigest()[:20]


def stale_reasons(doc: dict) -> list:
    """Why a shipped table can no longer match this code (CPU only): its race code digest, its key code, the library
    version Studio installs, or the Triton tiles its key names for a listed arch. [] = current. A card's library bytes
    are checked only at run time, by the key match."""
    from . import diffusion_int8_gemm as g8
    from utils.wheel_utils import I8GEMM_VERSION

    out = []
    if doc.get("library") != I8GEMM_VERSION:
        out.append(f"library {doc.get('library')} != {I8GEMM_VERSION}")
    if doc.get("race_code") != g8._sources_digest(None):
        out.append(f"race code {doc.get('race_code')} != {g8._sources_digest(None)}")
    if doc.get("key_code") != key_code():
        out.append(f"key code {doc.get('key_code')} != {key_code()}")
    fields = str(doc.get("key") or "").split("|")
    try:
        cap = tuple(int(x) for x in fields[1].split("."))
    except (IndexError, ValueError):
        return out + [f"capability field of {doc.get('key')!r}"]
    # the arch tables themselves, not ``arch_config``: an env switch or a Triton version on the checking host must
    # not hide an edit
    want = g8._ARCH_CONFIG.get(cap)
    if want is not None:
        rules = tuple(g8._SHAPE_TILES.get(cap, ()))
        today = next((f for f in fields if f.startswith("today=")), "")
        if not today.startswith(f"today={want}+{rules}+fix="):
            out.append(f"{today} != today={want}+{rules}+fix=...")
    return out


def _main(argv: Optional[list] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description = "Export a card's race cache as pre-raced tables.")
    ap.add_argument("cache", help = "diffusion_int8_cutlass_race.json of a card that ran the race")
    ap.add_argument(
        "--mem-gib", type = int, required = True, help = "the card's memory, even GiB (``mem_gib``)"
    )
    ap.add_argument("--out", required = True, help = "directory for the table files")
    ap.add_argument(
        "--source", default = "", help = "free text provenance (where and how it was raced)"
    )
    ap.add_argument(
        "--force",
        action = "store_true",
        help = "write tables this tree calls stale (run the exporter on the build that raced instead)",
    )
    a = ap.parse_args(argv)
    if a.mem_gib <= 0 or a.mem_gib % 2:
        # ``mem_gib`` only ever reads a positive even label: any other value matches no card
        ap.error("--mem-gib must be a positive even number")
    table = json.loads(Path(a.cache).read_text(encoding = "utf-8"))
    os.makedirs(a.out, exist_ok = True)
    docs = export(table, a.mem_gib, {"note": a.source} if a.source else None)
    # check every table before writing any: no partial output on a refusal
    names = [file_name(doc) for doc in docs]
    for doc, name in zip(docs, names):
        why = stale_reasons(doc)
        if why and not a.force:
            print(f"refused {name}: {'; '.join(why)} (export with the build that raced)")
            return 2
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        # two cache entries of one build (another driver or power limit): which one to ship is the exporter's call
        print(
            f"refused {', '.join(dups)}: several race cache entries give one table (export one entry per build)"
        )
        return 2
    for doc, name in zip(docs, names):
        path = Path(a.out) / name
        path.write_text(json.dumps(doc, indent = 1, sort_keys = True) + "\n", encoding = "utf-8")
        print(path, len(doc["race"]), "shape(s)")
    return 0 if docs else 1


if __name__ == "__main__":
    raise SystemExit(_main())
