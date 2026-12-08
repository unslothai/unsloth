# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pre-raced CUTLASS INT8 race verdicts shipped for common cards (``int8_cutlass_preraced/*.json``).

A fresh install has no stored race verdict, so its int8 weight shapes run the Triton kernel until the deferred race
has run between renders (priced since #21954; on an RTX 3090 FLUX.3 Klein first session that costs about 4% end to
end). A table raced on the same card model and build seeds this card's race cache with the shapes it has no verdict
for, so the first load serves those winners as a returning session does. Only image loads that arm the sustained
whole-step check are seeded: the card still confirms the winners itself after the first image, and its veto persists
as before. Video loads, ``UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER=0``, the sm75 family and ``STEP_CHECK=0`` race as before.

A table is used only on an exact match: card name, compute capability, memory (even GiB) and every other field of the
race cache key (torch, CUDA, Triton, the CUTLASS library and race code digest, today's Triton tiles, the race
switches), except the driver; the card's power limit must be within 10% of the one the table was raced at. It never
replaces a shape the card has an entry for (raced, partial or skipped), and never writes the step / render-check
tables, so a local verdict and a stored veto always win. ``UNSLOTH_DIFFUSION_INT8_CUTLASS_PRERACED=0`` seeds nothing,
and drops the seeded shapes whose seeded points the card has not re-raced."""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

PRERACED_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_PRERACED"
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


def provenance_key(ckey: str) -> str:
    return ckey + "|preraced"


def seed_key(ckey: str, mem_gib: int) -> str:
    """The race cache key ``ckey`` without its per-unit fields, with the card's memory after its capability."""
    fields = [f for f in ckey.split("|") if not f.startswith(_LOCAL_FIELDS)]
    return "|".join(fields[:2] + [f"mem_gib={int(mem_gib)}"] + fields[2:])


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
    # a row bucket the table has no verdict for would make every seeded load race that shape
    return all(
        s in race
        and isinstance(b, list)
        and all(type(x) is int and x > 0 and str(x) in race[s] for x in b)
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


def _never_reraced(cur: Any, seeded: Any) -> bool:
    """Every point the table seeded still holds the seeded tile: buckets a serving point lent its tile to, or a new
    row bucket raced live, may sit beside them."""
    return (
        isinstance(cur, dict)
        and isinstance(seeded, dict)
        and all(m in cur and cur[m] == v for m, v in seeded.items())
    )


def _unseed(table: dict, ckey: str) -> bool:
    """Drop the shapes a table seeded whose seeded points the card never re-raced (with the buckets lent from them),
    and the row records it seeded that hold no other bucket."""
    prov = table.get(provenance_key(ckey))
    if not isinstance(prov, dict):
        return False
    from .diffusion_int8_gemm import _inherit_cache_key, _rows_cache_key

    cached, lent = table.get(ckey), table.get(_inherit_cache_key(ckey))
    for skey, val in (prov.get("race") or {}).items():
        if isinstance(cached, dict) and _never_reraced(cached.get(skey), val):
            cached.pop(skey)
            if isinstance(lent, dict):
                lent.pop(skey, None)
    rows = table.get(_rows_cache_key(ckey))
    for skey, val in (prov.get("rows") or {}).items():
        cur = rows.get(skey) if isinstance(rows, dict) else None
        if isinstance(cur, list) and isinstance(val, list) and set(cur) <= set(val):
            rows.pop(skey)
    table.pop(provenance_key(ckey), None)
    return True


def _power_ok(ckey: str, doc: dict) -> bool:
    """This card's power limit is within ``_POWER_TOLERANCE`` of the table's (unknown on either side: no)."""
    mine = next((f.split("=", 1)[1] for f in ckey.split("|") if f.startswith("power_w=")), "")
    theirs = str((doc.get("card") or {}).get("power_w") or "")
    try:
        a, b = float(mine), float(theirs)
    except ValueError:
        return False
    return b > 0 and abs(a - b) <= _POWER_TOLERANCE * b


def seed(index: int, logger: Any = None) -> int:
    """Seed card ``index``'s race cache from an exactly matching shipped table, once per process and cache key;
    returns how many weight shapes it seeded. Never raises."""
    try:
        import torch

        from . import diffusion_int8_cutlass as cut
        from . import diffusion_int8_gemm as g8

        if not g8.cutlass_wanted(torch.cuda.get_device_capability(index)):
            return 0
        ckey = g8._cut_cache_key(index)
        on = enabled() and cut.step_check_enabled()
        if not ckey or g8._CUT_PRERACED.get(index) == (ckey, on):
            return 0
        g8._CUT_PRERACED[index] = (ckey, on)
        if not on:
            # the kill switch, or no whole-step check to confirm the shipped winners here
            if not enabled():
                table = g8._cut_cache_read()
                if _unseed(table, ckey):
                    g8._cut_cache_write(table)
            return 0
        mem = _mem_gib(index)
        found = tables().get(seed_key(ckey, mem))
        if found is not None and not _power_ok(ckey, found[1]):
            if logger is not None:
                logger.info(
                    "diffusion.int8_gemm: the pre-raced CUTLASS verdicts for this card model were raced at %s W; "
                    "cuda:%d runs at %s W, so it races them itself",
                    found[1]["card"].get("power_w"),
                    index,
                    next((f[8:] for f in ckey.split("|") if f.startswith("power_w=")), "?"),
                )
            return 0
        if found is None:
            if logger is not None:
                logger.info(
                    "diffusion.int8_gemm: no pre-raced CUTLASS verdicts ship for %s (sm_%s, %d GiB) on this build: "
                    "shapes without a stored verdict race on this card",
                    ckey.split("|", 1)[0],
                    ckey.split("|", 2)[1].replace(".", ""),
                    mem,
                )
            return 0
        name, doc = found
        table = g8._cut_cache_read()
        rkey = g8._rows_cache_key(ckey)
        cached = table.get(ckey) if isinstance(table.get(ckey), dict) else {}
        rows = table.get(rkey) if isinstance(table.get(rkey), dict) else {}
        prov = table.get(provenance_key(ckey))
        prov = prov if isinstance(prov, dict) else {}
        seeded = dict(prov.get("race") or {})
        seeded_rows = dict(prov.get("rows") or {})
        added = 0
        for skey, hit in doc["race"].items():
            if skey in cached:
                continue  # this card's own entry wins, complete or not
            cached[skey] = dict(hit)
            seeded[skey] = dict(hit)
            added += 1
            got = doc.get("rows", {}).get(skey)
            if got and skey not in rows:
                rows[skey] = list(got)
                seeded_rows[skey] = list(got)
        pkey = provenance_key(ckey)
        if not added:
            if pkey in table and list(table)[-1] != pkey:
                # keep the provenance record clear of the cache's oldest-first trim (it rescues only inheritance)
                table[pkey] = table.pop(pkey)
                g8._cut_cache_write(table)
            return 0
        for name_, val in ((ckey, cached), (rkey, rows)):
            table.pop(name_, None)
            table[name_] = val
        table.pop(provenance_key(ckey), None)
        table[provenance_key(ckey)] = {"table": name, "race": seeded, "rows": seeded_rows}
        g8._cut_cache_write(table)
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: %d weight shape(s) on cuda:%d start from the CUTLASS race verdicts pre-raced "
                "on this card model (%s); the whole-step check still confirms them here (%s=0 races them here)",
                added,
                index,
                name,
                PRERACED_ENV,
            )
        return added
    except Exception:  # noqa: BLE001 - no seed: the card races as before
        return 0


def export(
    table: dict,
    mem_gib: int,
    source: Optional[dict] = None,
) -> list:
    """The shippable tables in a card's race cache file ``table``: one per race cache key, raced points only (buckets a
    serving point lent its tile to and seeded shapes never ran here are left out)."""
    from .diffusion_int8_gemm import _inherit_cache_key, _rows_cache_key, _sources_digest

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
        for skey, hit in entry.items():
            if not isinstance(hit, dict) or _never_reraced(hit, never_raced.get(skey)):
                continue  # seeded here and never re-raced: not this card's verdict
            hit = {m: v for m, v in hit.items() if m not in (lent.get(skey) or {})}
            if _valid_hit(hit):
                race[skey] = hit
        if not race:
            continue
        fields = ckey.split("|")
        card = {
            f.split("=", 1)[0]: f.split("=", 1)[1] for f in fields if f.startswith(_LOCAL_FIELDS)
        }
        out.append(
            {
                "format": FORMAT,
                "key": seed_key(ckey, mem_gib),
                "card": dict(card, name = fields[0], capability = fields[1], mem_gib = int(mem_gib)),
                "source": dict(source or {}),
                # the race code alone (no library bytes): what ``stale_reasons`` checks on CPU
                "race_code": _sources_digest(None),
                "key_code": key_code(),
                "race": race,
                # only buckets the table has a verdict for (a lent bucket's row would make the shape race)
                "rows": {
                    s: [x for x in b if type(x) is int and str(x) in race[s]]
                    for s, b in rows.items()
                    if s in race and isinstance(b, list)
                },
            }
        )
    return out


def file_name(doc: dict) -> str:
    """``<card>_<GiB>g_<key hash>.json``: one file per card model and build."""
    import hashlib

    name = doc["card"]["name"].replace("NVIDIA ", "").replace(" ", "_").lower()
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
    """Why a shipped table can no longer match this code (CPU only): its race code digest, its key code, or the Triton
    tiles its key names for a listed arch. [] = current. A card's library bytes, torch and Triton are checked only at
    run time, by the exact key match."""
    from . import diffusion_int8_gemm as g8

    out = []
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
    table = json.loads(Path(a.cache).read_text(encoding = "utf-8"))
    os.makedirs(a.out, exist_ok = True)
    docs = export(table, a.mem_gib, {"note": a.source} if a.source else None)
    for doc in docs:
        path = Path(a.out) / file_name(doc)
        why = stale_reasons(doc)
        if why and not a.force:
            print(f"refused {path.name}: {'; '.join(why)} (export with the build that raced)")
            return 2
        path.write_text(json.dumps(doc, indent = 1, sort_keys = True) + "\n", encoding = "utf-8")
        print(path, len(doc["race"]), "shape(s)")
    return 0 if docs else 1


if __name__ == "__main__":
    raise SystemExit(_main())
