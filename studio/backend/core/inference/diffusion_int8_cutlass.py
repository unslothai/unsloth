# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Prebuilt CUTLASS int8 GEMM (C ABI, ctypes) with torchao's epilogue fused: sm75 fp16 out, sm8x bf16 out.

Any load failure or tile failing the bit-exact probe keeps today's path; a tile replaces it only when it wins
the race by ``_MARGIN``. ``UNSLOTH_DIFFUSION_INT8_CUTLASS=0`` disables, ``=1`` skips the race.
``UNSLOTH_DIFFUSION_INT8_CUTLASS_HUGE_RACE=0`` lets the 4096-row winner serve every large M (no ``_RACE_M_HUGE``);
``UNSLOTH_DIFFUSION_INT8_CUTLASS_SUSTAINED=0`` decides every race on interleaved short timings, ``=huge`` only the
16384-row race on sustained timings (the 4096-row race on short ones, as before).
Large calls (1024 to 8191 rows) take the winner of a race at their own row bucket once an earlier load recorded it
(``row_bucket``: a 1024^2 FLUX.3 joint call has 4176 rows, where the 4096-row winner's 256-row tile leaves a 17th row
tile 31% full); ``UNSLOTH_DIFFUSION_INT8_CUTLASS_ROW_RACE=0`` keeps the 4096-row race for every large call. A bucket
no earlier load recorded is raced at its first call (``UNSLOTH_DIFFUSION_INT8_CUTLASS_LIVE_RACE=0``: next load only).
Winners within ``_FILL_TIE`` of the fastest go to the tile whose last row tile is fullest at the race's row count
(``pick``; ``UNSLOTH_DIFFUSION_INT8_CUTLASS_FILL_TIES=0`` keeps the fastest)."""

from __future__ import annotations

import ctypes
import os
import threading
from functools import lru_cache
from typing import Any, Callable, Optional
from .diffusion_compiling import is_compiling as _thread_compiling

CUTLASS_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS"
CUTLASS_LIB_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_LIB"
WHEEL_MODULE = "unsloth_studio_i8gemm"
ABI_VERSION = 1
LIB_NAMES = ("libunsloth_i8gemm.so", "unsloth_i8gemm.dll")

_STATUS = {
    0: "ok",
    1: "bad arguments",
    2: "no kernel for this tile / dtype",
    3: "cannot implement",
    4: "initialize failed",
    5: "launch failed",
}
# ties keep today's path
_MARGIN = 0.02
_RACE_M = (512, 4096)
# Video token counts (MiniMax-H3 960x544x124: 19318 rows): on A100 the tiles that win H3's FFN shapes at 4096 rows
# are 1.2-1.55x slower than the Triton path at 19318, so M >= _HUGE_M takes the winner of its own race at _RACE_M_HUGE.
HUGE_RACE_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_HUGE_RACE"
_RACE_M_HUGE = 16384
_HUGE_M = 8192
_LARGE_M = 1024
_LOCK = threading.Lock()
_LOAD_ERROR: list = [None]
_CALLS = [0]


def mode() -> str:
    raw = (os.environ.get(CUTLASS_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "off"
    if raw in ("1", "on", "true", "yes", "force"):
        return "force"
    return "auto"


def huge_race_enabled() -> bool:
    raw = (os.environ.get(HUGE_RACE_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


ROW_RACE_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_ROW_RACE"
# A large call's row bucket: rounding up to 64 rows keeps the row tile count of every M tile (64, 128, 256 rows).
ROW_BUCKET = 64
# Recorded buckets raced per weight shape (the most recently seen); more keeps the 4096-row race.
_MAX_ROW_RACES = 2


def row_race_enabled() -> bool:
    raw = (os.environ.get(ROW_RACE_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


LIVE_RACE_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_LIVE_RACE"


def live_race_enabled() -> bool:
    """A large call's unrecorded row bucket is raced in this load, at its first call (``diffusion_int8_gemm``)."""
    raw = (os.environ.get(LIVE_RACE_ENV) or "").strip().lower()
    return row_race_enabled() and raw not in ("0", "off", "false", "no")


def row_bucket(m: int) -> int:
    return -(-int(m) // ROW_BUCKET) * ROW_BUCKET


FILL_TIE_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_FILL_TIES"
# Timings within 3% of the fastest winner are a tie; sustained timings moved 1.7-5.7% between loads.
_FILL_TIE = 0.03


def fill_ties_enabled() -> bool:
    raw = (os.environ.get(FILL_TIE_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def last_tile_fill(m: int, rows: int) -> float:
    """How full the last of an ``m``-row call's row tiles of ``rows`` rows is (1.0 when ``rows`` divides ``m``)."""
    rest = int(m) % int(rows)
    return rest / int(rows) if rest else 1.0


def pick(timing: dict, top: Any, base_name: str, m: int, rows: dict) -> tuple:
    """(tile the race keeps or None for today's path, its fastest winner). A winner beats ``base_name`` by ``_MARGIN``;
    of the winners within ``_FILL_TIE`` of the fastest, the one whose last row tile is fullest at ``m`` rows (``rows``:
    tile -> rows per tile) is kept, then the faster. At a row count every tile height divides (512, 4096, 16384) that is
    the fastest winner, as before; ``UNSLOTH_DIFFUSION_INT8_CUTLASS_FILL_TIES=0`` keeps the fastest everywhere."""
    wins = [t for t in top if timing[t] < timing[base_name] * (1.0 - _MARGIN)]
    if not wins:
        return None, None
    fastest = min(wins, key = lambda t: timing[t])
    if not fill_ties_enabled() or any(not rows.get(t) for t in wins):
        return fastest, fastest
    near = [t for t in wins if timing[t] <= timing[fastest] * (1.0 + _FILL_TIE)]
    return max(near, key = lambda t: (last_tile_fill(m, rows[t]), -timing[t])), fastest


def large_points(rows: Any = None) -> tuple:
    """Recorded row buckets (``rows``, oldest first) in place of the 4096-row race when any exist."""
    if row_race_enabled() and rows:
        picks = [int(b) for b in rows if _LARGE_M <= int(b) < _HUGE_M][-_MAX_ROW_RACES:]
        if picks:
            return tuple(sorted(set(picks)))
    return (max(_RACE_M),)


def race_points(rows: Any = None) -> tuple:
    return (min(_RACE_M),) + large_points(rows) + ((_RACE_M_HUGE,) if huge_race_enabled() else ())


def slot(m: int, entry: dict) -> Optional[int]:
    """Tile for an m-row call: the small race below _LARGE_M, the huge race from _HUGE_M (None if
    unrecorded, keeping today's path), else the bucket race or nearest large (4096 if none)."""
    if m < _LARGE_M:
        return entry.get(min(_RACE_M))
    if m >= _HUGE_M and _RACE_M_HUGE in entry:
        return entry.get(_RACE_M_HUGE)
    b = row_bucket(m)
    if b in entry:
        return entry[b]
    if max(_RACE_M) in entry:
        return entry[max(_RACE_M)]
    large = [r for r in entry if _LARGE_M <= r < _HUGE_M]
    return entry[min(large, key = lambda r: abs(r - m))] if large else None


def slot_point(m: int, entry: dict) -> Optional[int]:
    """The race point ``slot`` reads for an m-row call: ``slot(m, entry) == entry[slot_point(m, entry)]``."""
    if m < _LARGE_M:
        return min(_RACE_M) if min(_RACE_M) in entry else None
    if m >= _HUGE_M and _RACE_M_HUGE in entry:
        return _RACE_M_HUGE
    b = row_bucket(m)
    if b in entry:
        return b
    if max(_RACE_M) in entry:
        return max(_RACE_M)
    large = [r for r in entry if _LARGE_M <= r < _HUGE_M]
    return min(large, key = lambda r: abs(r - m)) if large else None


DECIDED_ROWS_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_DECIDED_ROWS"
# Prompt text rows (27..222, Qwen-Image-2.1 1024^2) move joint-call rows; a new 64-row bucket race cost 7.9 s on L4.
DECIDED_ROWS = 1024


def decided_rows() -> int:
    raw = (os.environ.get(DECIDED_ROWS_ENV) or "").strip()
    try:
        return max(0, int(raw)) if raw else DECIDED_ROWS
    except ValueError:
        return DECIDED_ROWS


def decided_point(m: int, entry: dict) -> Optional[int]:
    """The large point serving an m-row call within ``decided_rows`` of its bucket; None = race its own bucket."""
    if not (_LARGE_M <= m < _HUGE_M):
        return None
    band = decided_rows()
    p = slot_point(m, entry)
    if not band or p is None or not (_LARGE_M <= p < _HUGE_M) or row_bucket(p) != p:
        return None
    return p if abs(p - row_bucket(m)) < band else None


def large_slots(entry: dict) -> tuple:
    return tuple(v for r, v in entry.items() if r >= _LARGE_M)


def family(capability: Optional[tuple]) -> Optional[int]:
    if capability is None:
        return None
    cap = (int(capability[0]), int(capability[1]))
    if cap == (7, 5):
        return 75
    if cap[0] == 8:
        return 80
    return None


def out_dtype_for(fam: int) -> Any:
    import torch
    return torch.float16 if fam == 75 else torch.bfloat16


def _candidate_paths() -> list:
    paths = []
    explicit = (os.environ.get(CUTLASS_LIB_ENV) or "").strip()
    if explicit:
        paths.append(explicit)
        return paths
    try:
        import importlib.util
        spec = importlib.util.find_spec(WHEEL_MODULE)
        roots = list(spec.submodule_search_locations or ()) if spec is not None else []
    except Exception:  # noqa: BLE001 - no wheel
        roots = []
    for root in roots:
        for name in LIB_NAMES:
            for sub in ("", "lib"):
                p = os.path.join(root, sub, name)
                if os.path.isfile(p):
                    paths.append(p)
    return paths


def _bind(lib: Any) -> Any:
    c = ctypes
    lib.ui8_abi_version.restype = c.c_int
    lib.ui8_abi_version.argtypes = []
    lib.ui8_num_tiles.restype = c.c_int
    lib.ui8_num_tiles.argtypes = [c.c_int]
    lib.ui8_tile_info.restype = c.c_int
    lib.ui8_tile_info.argtypes = [c.c_int, c.c_int, c.POINTER(c.c_int)]
    lib.ui8_has_kernel.restype = c.c_int
    lib.ui8_has_kernel.argtypes = [c.c_int] * 7
    lib.ui8_gemm.restype = c.c_int
    lib.ui8_gemm.argtypes = [c.c_int] * 6 + [c.c_void_p] * 6 + [c.c_int64] * 6 + [c.c_void_p]
    return lib


@lru_cache(maxsize = 1)
def library() -> Optional[Any]:
    if mode() == "off":
        return None
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch
        if not torch.cuda.is_available() or is_rocm_torch(torch):
            return None
    except Exception:  # noqa: BLE001
        return None
    for path in _candidate_paths():
        try:
            lib = _bind(ctypes.CDLL(path))
            if lib.ui8_abi_version() != ABI_VERSION:
                _LOAD_ERROR[0] = f"{path}: ABI {lib.ui8_abi_version()} != {ABI_VERSION}"
                continue
            return lib
        except Exception as exc:  # noqa: BLE001 - a broken binary keeps today's path
            _LOAD_ERROR[0] = f"{path}: {exc}"
    return None


def load_error() -> Optional[str]:
    return _LOAD_ERROR[0]


def library_path() -> Optional[str]:
    lib = library()
    return getattr(lib, "_name", None) if lib is not None else None


@lru_cache(maxsize = 4)
def tiles(fam: int) -> tuple:
    lib = library()
    if lib is None:
        return ()
    out = []
    buf = (ctypes.c_int * 8)()
    for i in range(lib.ui8_num_tiles(fam)):
        if lib.ui8_tile_info(fam, i, buf) == 0:
            out.append(tuple(buf))
    return tuple(out)


def _kind(dtype: Any) -> Optional[int]:
    import torch
    return {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}.get(dtype)


EPI_TORCHAO = 0
EPI_NATIVE = 1


SETTLED_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_SETTLED"
# (tiles under ``_LARGE_M`` rows, tiles from there on) served without a race, by ``tiles`` entry: the first that passes
# its probe. ``race`` ranks its finalists by short bursts, where the tiles fastest under a render's load look slow.
_SETTLED = {
    (8, 6): (
        ((128, 128, 64, 64, 64, 64, 4, 4), (128, 128, 64, 64, 64, 64, 4, 1)),
        (
            (128, 256, 64, 64, 64, 64, 3, 4),
            (128, 256, 64, 64, 64, 64, 4, 4),
            (256, 128, 64, 64, 64, 64, 3, 4),
        ),
    )
}


def settles(index: int) -> Optional[tuple]:
    """Card ``index``'s (small, large) tile candidates, before their probe; None = race. ``SETTLED_ENV=0``: race."""
    raw = (os.environ.get(SETTLED_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no") or mode() != "auto":
        return None
    try:
        import torch

        cap = tuple(int(v) for v in torch.cuda.get_device_capability(index))
        known = tiles(family(cap)) if cap in _SETTLED else ()
        pair = tuple(
            tuple(known.index(t) for t in want if t in known) for want in _SETTLED.get(cap, ())
        )
        return pair if pair and all(pair) else None
    except Exception:  # noqa: BLE001 - unknown card or library: it races
        return None


def settled_tiles(index: int) -> Optional[tuple]:
    pair = settles(index)
    if pair is None:
        return None
    ok = probed_tiles(index)
    pair = tuple(next((t for t in want if t in ok), None) for want in pair)
    return None if None in pair else pair


def settled_entry(
    index: int, pair: tuple, xs_dtype: Any, ws_dtype: Any, bias: bool
) -> Optional[dict]:
    """A plan entry of ``pair`` (``settled_tiles``) at every race point, None where the shape races. Probes nothing."""
    import torch

    fam = family(torch.cuda.get_device_capability(index))
    out = out_dtype_for(fam)
    if not all(has_kernel(fam, t, out, xs_dtype, ws_dtype, bias) for t in pair):
        return None
    return {m: pair[m >= _LARGE_M] for m in race_points()}


def has_kernel(
    fam: int,
    tile: int,
    out_dtype: Any,
    xs_dtype: Any,
    ws_dtype: Any,
    bias: bool,
    epilogue: int = EPI_TORCHAO,
) -> bool:
    lib = library()
    kinds = (_kind(out_dtype), _kind(xs_dtype), _kind(ws_dtype))
    if lib is None or None in kinds:
        return False
    return bool(
        lib.ui8_has_kernel(fam, tile, kinds[0], kinds[1], kinds[2], int(bool(bias)), int(epilogue))
    )


def eligible(a: Any, w: Any, xs: Any, ws: Any, bias: Any, out_dtype: Any) -> bool:
    import torch
    try:
        if a.dtype != torch.int8 or w.dtype != torch.int8 or a.dim() != 2 or w.dim() != 2:
            return False
        if a.device != w.device or not a.is_cuda:
            return False
        m, k = a.shape
        n = w.shape[0]
        if w.shape[1] != k or k % 16 or n % 8 or m < 1:
            return False
        if a.stride(1) != 1 or w.stride(1) != 1 or a.stride(0) % 16 or w.stride(0) % 16:
            return False
        if a.data_ptr() % 16 or w.data_ptr() % 16:
            return False
        for vec, size in ((xs, m), (ws, n)):
            if vec.device != a.device or vec.numel() != size or (vec.dim() and vec.stride(-1) != 1):
                return False
            if vec.data_ptr() % 16 or _kind(vec.dtype) is None:
                return False
        if bias is not None:
            if (
                bias.dtype != out_dtype
                or bias.numel() != n
                or bias.data_ptr() % 16
                or bias.device != a.device
            ):
                return False
            if bias.dim() and bias.stride(-1) != 1:
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def launch(
    a: Any,
    w: Any,
    xs: Any,
    ws: Any,
    bias: Any,
    fam: int,
    tile: int,
    out_dtype: Any,
    epilogue: int = EPI_TORCHAO,
) -> Any:
    import torch

    lib = library()
    if lib is None:
        raise RuntimeError("int8 CUTLASS library not loaded")
    m, k = a.shape
    n = w.shape[0]
    out = torch.empty((m, n), device = a.device, dtype = out_dtype)
    with torch.cuda.device(a.device):
        stream = torch.cuda.current_stream(a.device).cuda_stream
        status = lib.ui8_gemm(
            fam,
            tile,
            _kind(out_dtype),
            _kind(xs.dtype),
            _kind(ws.dtype),
            int(epilogue),
            a.data_ptr(),
            w.data_ptr(),
            xs.data_ptr(),
            ws.data_ptr(),
            bias.data_ptr() if bias is not None else None,
            out.data_ptr(),
            m,
            n,
            k,
            a.stride(0),
            w.stride(0),
            out.stride(0),
            stream,
        )
    if status != 0:
        raise RuntimeError(f"ui8_gemm tile {tile}: {_STATUS.get(status, status)}")
    _CALLS[0] += 1
    return out


def reference(a: Any, w: Any, xs: Any, ws: Any, bias: Any, out_dtype: Any) -> Any:
    """torchao's int8 dynamic Linear epilogue op for op (fp16 x_scale computes in fp32)."""
    import torch

    m = a.shape[0]
    if m < 17:  # _int_mm row floor
        a = torch.cat([a, a.new_zeros((17 - m, a.shape[1]))])
    c = torch._int_mm(a, w.t())[:m]
    inter = torch.float32 if xs.dtype == torch.float16 else xs.dtype
    y = (c * xs.reshape(-1, 1).to(inter)).to(out_dtype)
    y = y * ws.reshape(-1)
    if bias is not None:
        y = y + bias
    return y.to(out_dtype)


def reference_native(a: Any, w: Any, xs: Any, ws: Any, out_dtype: Any) -> Any:
    """``NativeWeightOnlyLinear._int_mm_rows``: fp32 epilogue, one cast."""
    import torch

    m = a.shape[0]
    if m < 17:
        a = torch.cat([a, a.new_zeros((17 - m, a.shape[1]))])
    c = torch._int_mm(a, w.t())[:m]
    out = torch.mul(c, xs.reshape(-1, 1).float())
    return out.mul_(ws.reshape(-1).float()).to(out_dtype)


# (M, N, K, bias): ragged tails, K below / above one tile
_PROBE_SHAPES = (
    (257, 384, 512, False),
    (33, 208, 144, True),
    (300, 528, 1040, True),
    (1, 64, 64, False),
)


def _scale_dtypes(fam: int) -> tuple:
    import torch
    if fam == 75:
        return tuple(
            (x, w)
            for x in (torch.float16, torch.float32)
            for w in (torch.float16, torch.bfloat16, torch.float32)
        )
    return tuple(
        (x, w) for x in (torch.bfloat16, torch.float32) for w in (torch.bfloat16, torch.float32)
    )


def _probe_tile(index: int, fam: int, tile: int, pairs: tuple) -> bool:
    import torch

    from .diffusion_int8_gemm import tie_operands

    dev = torch.device("cuda", index)
    out_dtype = out_dtype_for(fam)
    g = torch.Generator(device = "cpu").manual_seed(0)
    try:
        for xs_dt, ws_dt in pairs:
            for m, n, k, bias in _PROBE_SHAPES:
                if not has_kernel(fam, tile, out_dtype, xs_dt, ws_dt, bias):
                    return False
                a = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).to(dev)
                w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).to(dev)
                xs = (torch.rand(m, generator = g) * 0.02 + 1e-4).to(xs_dt).to(dev)
                ws = (torch.rand(n, generator = g) * 0.002 + 1e-5).to(ws_dt).to(dev)
                b = (torch.randn(n, generator = g) * 0.1).to(out_dtype).to(dev) if bias else None
                if not torch.equal(
                    launch(a, w, xs, ws, b, fam, tile, out_dtype),
                    reference(a, w, xs, ws, b, out_dtype),
                ):
                    return False
            # near-midpoint products: the double rounding must match
            a, w = tie_operands(dev)
            xs = torch.ones(a.shape[0], device = dev, dtype = xs_dt)
            ws = torch.ones(w.shape[0], device = dev, dtype = ws_dt)
            if fam == 75:
                # keep fp16 out of inf
                xs = torch.full((a.shape[0],), 2.0**-12, device = dev, dtype = xs_dt)
            if not torch.equal(
                launch(a, w, xs, ws, None, fam, tile, out_dtype),
                reference(a, w, xs, ws, None, out_dtype),
            ):
                return False
        if has_kernel(fam, tile, out_dtype, torch.float32, torch.float32, False, EPI_NATIVE):
            for m, n, k, _bias in _PROBE_SHAPES:
                a = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).to(dev)
                w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).to(dev)
                xs = (torch.rand(m, generator = g) * 0.02 + 1e-4).to(dev)
                ws = (torch.rand(n, generator = g) * 0.002 + 1e-5).to(dev)
                got = launch(a, w, xs, ws, None, fam, tile, out_dtype, EPI_NATIVE)
                if not torch.equal(got, reference_native(a, w, xs, ws, out_dtype)):
                    return False
            a, w = tie_operands(dev)
            xs = torch.full((a.shape[0],), 2.0**-12, device = dev, dtype = torch.float32)
            ws = torch.ones(w.shape[0], device = dev, dtype = torch.float32)
            got = launch(a, w, xs, ws, None, fam, tile, out_dtype, EPI_NATIVE)
            if not torch.equal(got, reference_native(a, w, xs, ws, out_dtype)):
                return False
        torch.cuda.synchronize(dev)
        return True
    except Exception as exc:  # noqa: BLE001
        if _is_oom(exc):
            _PROBE_OOMS[0] += 1
        return False


def _is_oom(exc: BaseException) -> bool:
    try:
        import torch
        if isinstance(exc, torch.OutOfMemoryError):
            return True
    except Exception:  # noqa: BLE001
        pass
    return "out of memory" in str(exc).lower()


# OOMs counted here: num_ooms stays 0 under PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync.
_PROBE_OOMS: list = [0]
_PROBED: dict = {}
# The tile verdicts persist per card (uuid), driver, torch / CUDA / Triton / torchao, this module's source, and
# (``_probe_extra``) the loaded library's bytes plus the race code digest, which covers the probe's diffusion_int8_gemm
# input (``tie_operands``): any change re-probes. Not the whole diffusion_int8_gemm.py: an unrelated edit there
# would drop every stored tile verdict, and with it a returning card's stored races (``_cut_misses``).
# UNSLOTH_DIFFUSION_PROBE_CACHE=0 turns it off.
PROBE_PERSIST_SOURCES = ("diffusion_int8_cutlass.py",)
_PROBE_STORE: list = [None]


def _probe_extra() -> dict:
    from .diffusion_int8_gemm import _sources_digest

    lib = library_path()
    if not lib:
        raise RuntimeError("no library")
    return {"abi": ABI_VERSION, "lib": _sources_digest(lib)}


def _probe_store() -> Any:
    if _PROBE_STORE[0] is None:
        from .diffusion_probe_cache import Namespace
        _PROBE_STORE[0] = Namespace("int8_cutlass_tiles", PROBE_PERSIST_SOURCES, extra = _probe_extra)
    return _PROBE_STORE[0]


def _stored_tiles(index: int, fam: int) -> Optional[tuple]:
    """The persisted probe verdict for this card, or None (missing, stale, malformed). Never raises."""
    try:
        got = _probe_store().get(f"cuda:{int(index)}", f"tiles|{fam}")
        n = len(tiles(fam))
        if (
            not isinstance(got, dict)
            or got.get("n") != n
            or not isinstance(got.get("ok"), list)
            or not all(isinstance(t, int) and 0 <= t < n for t in got["ok"])
        ):
            return None
        return tuple(got["ok"])
    except Exception:  # noqa: BLE001
        return None


def _alloc_failures(index: int) -> Optional[int]:
    """OOM count after sync; None if context cannot answer (sticky launch error); never raises."""
    try:
        import torch
        torch.cuda.synchronize(index)
        return int(torch.cuda.memory_stats(index).get("num_ooms", 0))
    except Exception:  # noqa: BLE001
        return None


def _store_tiles(index: int, fam: int, ok: tuple) -> None:
    try:
        _probe_store().put(
            f"cuda:{int(index)}", f"tiles|{fam}", {"n": len(tiles(fam)), "ok": list(ok)}
        )
    except Exception:  # noqa: BLE001 - the next process probes again
        pass


# card -> ({tile: probe passed}, OOMs before its first tile, _PROBE_OOMS then) of a probe a quick unit stopped part way
_PROBE_PARTIAL: dict = {}


def probed_tiles(index: int) -> tuple:
    if index in _PROBED:
        return _PROBED[index]
    ok: tuple = ()
    try:
        import torch
        fam = family(torch.cuda.get_device_capability(index))
        if fam is not None and library() is not None:
            stored = _stored_tiles(index, fam)
            if stored is not None:
                ok = stored
            else:
                pairs = _scale_dtypes(fam)
                # a quick unit gives way to a render between tiles and keeps the tiles it probed (``quick_on``),
                # and the OOM counts from before its first tile, so an OOM before a give-way still voids the verdict
                if index not in _PROBE_PARTIAL:
                    _PROBE_PARTIAL[index] = ({}, _alloc_failures(index), _PROBE_OOMS[0])
                part, ooms, probe_ooms = _PROBE_PARTIAL[index]
                for t in range(len(tiles(fam))):
                    if t not in part:
                        if quick_on():
                            _race_check()
                        part[t] = _probe_tile(index, fam, t, pairs)
                _PROBE_PARTIAL.pop(index, None)
                ok = tuple(t for t in range(len(tiles(fam))) if part.get(t))
                failed = [t for t in range(len(tiles(fam))) if t not in ok]
                # Drop a tile for good only if its failure repeats and nothing else failed.
                repeated = not any(_probe_tile(index, fam, t, pairs) for t in failed)
                after = _alloc_failures(index)
                if _PROBE_OOMS[0] != probe_ooms or (
                    ooms is not None and after is not None and after != ooms
                ):
                    return ok  # out of memory: not kept in this process either, the next call probes again
                if repeated and ooms is not None and after == ooms:
                    _store_tiles(index, fam, ok)
    except RaceYield:
        raise
    except Exception:  # noqa: BLE001
        ok = ()
    _PROBED[index] = ok
    return ok


def available(index: int) -> bool:
    return bool(probed_tiles(index))


class RaceYield(Exception):
    """A race running under ``race_stop`` gave way: its partial timings are dropped."""


_RACE_STOP = threading.local()


class race_stop:
    def __init__(self, stop: Optional[Callable[[], bool]]) -> None:
        self.stop = stop
        self.prev: Optional[Callable[[], bool]] = None

    def __enter__(self) -> "race_stop":
        self.prev = getattr(_RACE_STOP, "fn", None)
        _RACE_STOP.fn = self.stop
        return self

    def __exit__(self, *exc: Any) -> None:
        _RACE_STOP.fn = self.prev


def _race_check() -> None:
    stop = getattr(_RACE_STOP, "fn", None)
    if stop is not None and stop():
        raise RaceYield()


# A deferred unit's price check (``defer.unit_stop``): fn(seconds, short_win) -> False = do not start that much
# sustained timing now; the race gives way as a render would make it (``RaceYield``) and keeps the points it finished.
_RACE_PRICE = threading.local()


class race_price:
    def __init__(self, fn: Optional[Callable[[float, float], bool]]) -> None:
        self.fn = fn
        self.prev: Optional[Callable[[float, float], bool]] = None

    def __enter__(self) -> "race_price":
        self.prev = getattr(_RACE_PRICE, "fn", None)
        _RACE_PRICE.fn = self.fn
        return self

    def __exit__(self, *exc: Any) -> None:
        _RACE_PRICE.fn = self.prev


def _price_check(seconds: float, win: float) -> None:
    fn = getattr(_RACE_PRICE, "fn", None)
    if fn is not None and not fn(seconds, win):
        raise RaceYield()


SUSTAINED_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_SUSTAINED"
# seconds per candidate to let a power-capped card's clock settle on that kernel, then the same again timed
_SUSTAIN_S = 0.25


def sustained_mode() -> str:
    """``large`` (default): races from ``_LARGE_M`` rows on sustained timings; ``huge``: only from ``_HUGE_M``; ``off``."""
    raw = (os.environ.get(SUSTAINED_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "off"
    if raw == "huge":
        return "huge"
    return "large"


def sustained_enabled() -> bool:
    return sustained_mode() != "off"


def sustained_for(m: int) -> bool:
    """Time an ``m``-row race back to back too. The 4096-row race serves 1024 to 8191 rows (1024x1024 images): on a
    power-capped card its short bursts favour the CUTLASS tiles as the 16384-row race's did."""
    mode_ = sustained_mode()
    if mode_ == "off":
        return False
    return m >= _HUGE_M or (mode_ == "large" and m >= _LARGE_M)


# Sustained timings decide only if today's path drifts this far from its short timing (power-capped L4 clocks);
# on clock-stable cards (A100) short timings decide: sustained ranking cost Z-Image-Turbo 0.7% per step.
_CLOCK_DRIFT = 0.05


_CLOCK_PROBE_NK = 3072 * 3072
# clock key -> True (stable) / False / None (not probed)
_CLOCK_STABLE: dict = {}


def _clock_key(index: Any) -> Optional[str]:
    try:
        from . import diffusion_int8_gemm as g8
        ckey = g8._cut_cache_key(index)
    except Exception:  # noqa: BLE001
        return None
    return f"{ckey}|clock" if ckey else None


def clock_stable(index: Any) -> bool:
    key = _clock_key(index)
    if key is None:
        return False
    if key not in _CLOCK_STABLE:
        try:
            from . import diffusion_int8_gemm as g8
            hit = g8._cut_cache_read().get(key)
        except Exception:  # noqa: BLE001
            hit = None
        _CLOCK_STABLE[key] = (
            hit["stable"] if isinstance(hit, dict) and isinstance(hit.get("stable"), bool) else None
        )
    return _CLOCK_STABLE[key] is True


def _clock_note(index: Any, m: int, nk: int, drift: Optional[float]) -> None:
    if drift is None or not (_LARGE_M <= m < _HUGE_M) or nk < _CLOCK_PROBE_NK:
        return
    key = _clock_key(index)
    if key is None or _CLOCK_STABLE.get(key) is not None:
        return
    stable = abs(drift) <= _CLOCK_DRIFT / 2.0
    _CLOCK_STABLE[key] = stable
    try:
        from . import diffusion_int8_gemm as g8

        table = g8._cut_cache_read()
        table.pop(key, None)
        table[key] = {"stable": stable, "drift": round(float(drift), 4), "m": int(m), "nk": int(nk)}
        g8._cut_cache_write(table)
    except Exception:  # noqa: BLE001 - the verdict still holds for this process
        pass


QUICK_RACE_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_QUICK_RACE"
# A deferred image race at 1024 to 8191 rows takes a short-timing winner this far ahead of today's path without the
# sustained timings (2 s a race point, 80% of a unit). L4, FLUX.3 klein at 4096 / 4224 rows: short wins of 9-21% were
# 4-12% wins sustained with operands out of L2, and the whole step ran 8.3-8.7% faster than Triton on the short picks
# vs 8.7% on the sustained best. The idle whole-step check (``time_round_us``) still vetoes a step that runs slower.
_QUICK_WIN = 0.08
_QUICK = threading.local()


def quick_race_enabled() -> bool:
    """``QUICK_RACE_ENV`` on and the idle race not switched off (``defer.RACE_IDLE_ENV=0`` restores the old race)."""
    off = ("0", "off", "false", "no")
    raw = (os.environ.get(QUICK_RACE_ENV) or "").strip().lower()
    idle = (os.environ.get("UNSLOTH_DIFFUSION_INT8_CUTLASS_RACE_IDLE") or "").strip().lower()
    return raw not in off and idle not in off


def quick_on() -> bool:
    """Inside a ``quick_scope`` (a deferred image race unit) with ``QUICK_RACE_ENV`` on."""
    return bool(getattr(_QUICK, "on", False))


class quick_scope:
    def __enter__(self) -> "quick_scope":
        self.prev = getattr(_QUICK, "on", False)
        _QUICK.on = quick_race_enabled()
        return self

    def __exit__(self, *exc: Any) -> None:
        _QUICK.on = self.prev


def quick_decides(
    m: int,
    short: dict,
    top: Any,
    base_name: str,
    index: Any = None,
) -> bool:
    """Short timings decide an ``m``-row race (no sustained timings): ``quick_on``, 1024 to 8191 rows, not a paired
    family, and the fastest of ``top`` beats today's path by ``_QUICK_WIN``. A thinner win is timed sustained."""
    if not quick_on() or not (_LARGE_M <= int(m) < _HUGE_M) or paired_for(m, index):
        return False
    base = short.get(base_name)
    if not base or not top:
        return False
    return min(short[t] for t in top) <= base * (1.0 - _QUICK_WIN)


def sustained_decides(m: int, short: dict, sustained: dict, base_name: str) -> tuple:
    try:
        drift = float(sustained[base_name]) / float(short[base_name]) - 1.0
    except (KeyError, TypeError, ZeroDivisionError):
        return m >= _HUGE_M, None
    return (m >= _HUGE_M or abs(drift) > _CLOCK_DRIFT), drift


def time_sustained_us(
    fns: dict,
    settle_s: float = _SUSTAIN_S,
    measure_s: float = _SUSTAIN_S,
) -> dict:
    """{name: us per call}, each candidate run back to back: ``settle_s`` untimed, then timed for about ``measure_s``.

    Interleaved short timings favour power-hungry kernels on a power-capped card: the clock lags the draw, so a short
    burst runs at the clock the previous candidate left. L4 (72 W), H3 shapes at 16384 rows: CUTLASS tile 8 is 23%
    faster than the Triton path in short interleaved timings and 25% slower sustained (855 vs 1290 MHz)."""
    import time

    import torch

    start, end = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    stoppable = getattr(_RACE_STOP, "fn", None) is not None
    mid = torch.cuda.Event() if stoppable else None
    out = {}
    for name, fn in fns.items():
        calls, t0 = 0, time.perf_counter()
        while True:
            fn()
            torch.cuda.synchronize()
            _race_check()
            calls += 1
            if time.perf_counter() - t0 >= settle_s and calls >= 2:
                break
        per_call = (time.perf_counter() - t0) / calls
        n = max(2, int(measure_s / max(per_call, 1e-6)))
        every = max(1, n // 8) if stoppable else n + 1
        start.record()
        for i in range(n):
            fn()
            if (i + 1) % every == 0 and i + 1 < n:
                mid.record()
                mid.synchronize()
                _race_check()
        end.record()
        end.synchronize()
        out[name] = start.elapsed_time(end) * 1000.0 / n
    return out


PAIRED_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_PAIRED"


def paired_enabled() -> bool:
    raw = (os.environ.get(PAIRED_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


# DiT classes whose large-row races (1024 to 8191 rows) also take the pair check: H3-Image (~4100 rows) lost ~5% on Ada.
PAIRED_ROW_FAMILIES = ("MiniMaxH3ImageTransformer2DModel",)
_PAIRED_ROWS: dict = {}


def set_paired_rows(index: Any, transformer: Any) -> bool:
    on = type(transformer).__name__ in PAIRED_ROW_FAMILIES
    _PAIRED_ROWS[index] = on
    return on


def paired_rows(index: Any) -> bool:
    return bool(_PAIRED_ROWS.get(index))


def paired_for(m: int, index: Any = None) -> bool:
    """Pair-check the 16384-row race, plus large-row races on a ``PAIRED_ROW_FAMILIES`` card. Not other image
    families: on L4 it vetoed FLUX.2 klein / Qwen-Image-2.1 winners, costing up to 3% a render."""
    if not (paired_enabled() and sustained_for(m)):
        return False
    return m >= _HUGE_M or (m >= _LARGE_M and index is not None and paired_rows(index))


def paired_cost_us(fns: dict, base_name: str) -> dict:
    """{name: us per call} of each candidate run back to back as (candidate, today's path) pairs, minus today's share.

    A candidate timed alone runs at the clock its own draw leaves on a power-capped card. In a denoise step the clock
    is set by every kernel together: a GEMM that draws more per cycle lowers the clock of the attention and GEMMs
    around it too, which no timing of it alone sees. Each pair here runs at the clock both halves set, so the pair's
    excess over a (today's path, today's path) pair is the candidate's cost in the step. RTX 6000 Ada (300 W), MiniMax-H3
    video: the CUTLASS tiles won every H3 shape alone, sustained, yet the step ran 13% slower on them (SM clock 1240 ->
    1035 MHz at the same 291 W)."""
    base = fns[base_name]

    def pair(fn: Callable) -> Callable:
        def run() -> None:
            fn()
            base()

        return run

    pairs = {name: pair(fn) for name, fn in fns.items()}
    t = time_sustained_us(pairs)
    half = t[base_name] / 2.0
    return {name: (half if name == base_name else us - half) for name, us in t.items()}


STEP_CHECK_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK"
# Whole-step check, per arm: settle untimed, then measure (seconds)
_STEP_SETTLE_S = 1.0
_STEP_MEASURE_S = 1.0
_STEP_PAIRS = 3
# Device work per unit; a request waits ~2 units (two in flight).
_STEP_UNIT_S = 0.025
# After this many interrupted tries, a pair ignores waiting renders; short idle gaps still get a verdict.
_STEP_YIELDS = 3
# CUTLASS keeps its tiles unless its median round is this much slower than Triton
_STEP_VETO = 0.01


def step_check_enabled() -> bool:
    raw = (os.environ.get(STEP_CHECK_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _clock_power(index: Any) -> tuple:
    """(SM MHz, board W) now, or (None, None) without NVML."""
    import torch

    try:
        mhz = float(torch.cuda.clock_rate(index))
    except Exception:  # noqa: BLE001 - no pynvml / amdsmi
        mhz = None
    try:
        w = float(torch.cuda.power_draw(index)) / 1000.0
    except Exception:  # noqa: BLE001
        w = None
    return mhz, w


class StepYield(Exception):
    """Raised when ``stop()`` asks to yield; the partial timing is dropped."""


def time_round_us(
    fn: Callable,
    index: Any = None,
    settle_s: float = _STEP_SETTLE_S,
    measure_s: float = _STEP_MEASURE_S,
    stop: Optional[Callable[[], bool]] = None,
) -> dict:
    """``{"us", "mhz", "w"}`` per round of ``fn`` (one step's int8 GEMMs), ``settle_s`` untimed then ~``measure_s`` timed.

    Per-shape races (0.25 s) miss power-cap droop: RTX 6000 Ada, MiniMax-H3-Image 2048^2, tiles won every race yet the
    render ran 8% slower (SM 1480 -> 1340 MHz)."""
    import collections
    import time

    import torch

    parts = list(getattr(fn, "parts", None) or (fn,))
    marks: collections.deque = collections.deque()
    unit = [1]
    since = [0]
    mhz, w = [], []
    sample = [None, 0.0]

    def submit(part: Callable) -> None:
        part()
        since[0] += 1
        if since[0] < unit[0]:
            return
        since[0] = 0
        ev = torch.cuda.Event()
        ev.record()
        marks.append(ev)
        if len(marks) < 2:
            return
        marks.popleft().synchronize()
        if sample[0] is not None and time.perf_counter() - sample[1] >= 0.02:
            sample[1] = time.perf_counter()
            c, p = _clock_power(index)
            if c is not None:
                mhz.append(c)
            if p is not None:
                w.append(p)
        if stop is not None and stop():
            marks.clear()
            torch.cuda.synchronize()
            raise StepYield()

    start, end = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    rounds, t0 = 0, time.perf_counter()
    while True:
        for part in parts:
            submit(part)
        rounds += 1
        if rounds == 1:
            torch.cuda.synchronize()
            per_part = (time.perf_counter() - t0) / len(parts)
            unit[0] = max(1, int(_STEP_UNIT_S / max(per_part, 1e-6)))
        if time.perf_counter() - t0 >= settle_s and rounds >= 2:
            break
    torch.cuda.synchronize()
    marks.clear()
    per_round = (time.perf_counter() - t0) / rounds
    n = max(2, int(measure_s / max(per_round, 1e-6)))
    sample[0] = True
    start.record()
    for _ in range(n):
        for part in parts:
            submit(part)
    end.record()
    end.synchronize()
    if not mhz:
        c, p = _clock_power(index)
        mhz, w = ([c] if c is not None else []), ([p] if p is not None else [])
    return {
        "us": start.elapsed_time(end) * 1000.0 / n,
        "mhz": round(sum(mhz) / len(mhz)) if mhz else None,
        "w": round(sum(w) / len(w), 1) if w else None,
    }


def step_verdict(pairs: list) -> dict:
    """``pairs``: [(CUTLASS us, Triton us)]; keep unless the median ratio exceeds ``1 + _STEP_VETO``."""
    ratios = sorted(float(c) / float(t) for c, t in pairs if c and t)
    if not ratios:
        return {"keep": True, "ratio": None}
    mid = len(ratios) // 2
    med = ratios[mid] if len(ratios) % 2 else (ratios[mid - 1] + ratios[mid]) / 2.0
    return {"keep": med <= 1.0 + _STEP_VETO, "ratio": round(med, 4)}


def time_us(
    fns: dict,
    rounds: int = 3,
    reps: int = 3,
    warm: int = 1,
) -> dict:
    """{name: us}, min over interleaved rounds."""
    import torch

    start, end = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    for fn in fns.values():
        for _ in range(warm):
            fn()
    torch.cuda.synchronize()
    _race_check()
    best = {name: float("inf") for name in fns}
    for _ in range(rounds):
        for name, fn in fns.items():
            start.record()
            for _ in range(reps):
                fn()
            end.record()
            end.synchronize()
            _race_check()
            best[name] = min(best[name], start.elapsed_time(end) * 1000.0 / reps)
    return best


def race(
    index: int,
    w: Any,
    ws: Any,
    bias: Any,
    xs_dtype: Any,
    today: Optional[Callable],
    m: int,
    epilogue: int = EPI_TORCHAO,
) -> dict:
    """Best probed tile vs ``today`` (None = cuBLAS ``_int_mm``); tile None keeps today's path."""
    import torch

    fam = family(torch.cuda.get_device_capability(index))
    tiles_ok = probed_tiles(index)
    if fam is None or not tiles_ok:
        return {"tile": None, "us": {}}
    out_dtype = out_dtype_for(fam)
    dev = w.device
    k = w.shape[1]
    if m >= _HUGE_M or quick_on():
        # hundreds of MB: draw on the card (a CPU draw takes seconds at load; a deferred unit's render waits on it)
        g = torch.Generator(device = dev).manual_seed(7)
        a = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8, device = dev)
        xs = (torch.rand(m, generator = g, device = dev) * 0.02 + 1e-4).to(xs_dtype)
    else:
        g = torch.Generator(device = "cpu").manual_seed(7)
        a = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).to(dev)
        xs = (torch.rand(m, generator = g) * 0.02 + 1e-4).to(xs_dtype).to(dev)
    if not eligible(a, w, xs, ws, bias, out_dtype):
        return {"tile": None, "us": {}}
    cands = [
        t
        for t in tiles_ok
        if has_kernel(fam, t, out_dtype, xs_dtype, ws.dtype, bias is not None, epilogue)
    ]
    if not cands:
        return {"tile": None, "us": {}}

    def cut(t):
        return lambda: launch(a, w, xs, ws, bias, fam, t, out_dtype, epilogue)

    if today is None:
        base = lambda: torch._int_mm(a, w.t()).amax()  # noqa: E731
        base_name = "cublas"
    else:
        base = lambda: today(a, w, xs, ws, bias)  # noqa: E731
        base_name = "today"
    with torch.cuda.device(dev):
        screen = time_us({t: cut(t) for t in cands}, rounds = 1, reps = 2, warm = 1)
        top = sorted(cands, key = lambda t: screen[t])[:3]
        fns = {base_name: base}
        fns.update({t: cut(t) for t in top})
        timing = time_us(fns, rounds = 3, reps = 3, warm = 1)
        info: dict = {}
        if sustained_for(m) and m < _HUGE_M and clock_stable(index):
            info = {"sustained": False, "clock": "stable"}
        elif sustained_for(m) and quick_decides(m, timing, top, base_name, index):
            info = {"sustained": False, "quick": True}
        elif sustained_for(m):
            if quick_on() and m < _HUGE_M:
                # ~2 s of back-to-back timing for a win under ``_QUICK_WIN`` (twice that with the paired pass): a
                # deferred unit prices it first
                base_us = timing.get(base_name) or 0.0
                win = 1.0 - min(timing[t] for t in top) / base_us if base_us > 0 else 0.0
                passes = 2 if paired_for(m, index) else 1
                _price_check(2.0 * _SUSTAIN_S * len(fns) * passes, win)
            sustained = time_sustained_us(fns)
            decides, drift = sustained_decides(m, timing, sustained, base_name)
            info = {
                "short_us": {str(k_): round(v, 1) for k_, v in timing.items()},
                "clock_drift": None if drift is None else round(drift, 4),
                "sustained": decides,
            }
            if decides:
                timing = sustained
            _clock_note(index, m, int(w.shape[0]) * int(k), drift)
    dims = tiles(fam)
    rows = {t: int(dims[t][0]) for t in top if 0 <= t < len(dims)}
    best, fastest = pick(timing, top, base_name, m, rows)
    if best is not None and paired_for(m, index) and (m >= _HUGE_M or info.get("sustained")):
        # winners must also win where the clock is shared with today's path; below video rows only when the
        # sustained timings decided (a clock-stable card keeps its short-timing winners)
        wins = [t for t in top if timing[t] < timing[base_name] * (1.0 - _MARGIN)]
        with torch.cuda.device(dev):
            paired = paired_cost_us(
                {base_name: fns[base_name], **{t: fns[t] for t in wins}}, base_name
            )
        info["paired_us"] = {str(k_): round(v, 1) for k_, v in paired.items()}
        kept, fastest_paired = pick(paired, wins, base_name, m, rows)
        if kept != best:
            info["paired_veto"] = best  # the tile the timings alone picked
        best, fastest = kept, fastest_paired
    if best != fastest:
        info["fill_tie"] = (
            fastest  # the faster winner this race passed over for a fuller last row tile
        )
    us = {str(k_): round(v, 1) for k_, v in timing.items()}
    return {"tile": best, "us": us, "m": m, **info}


def native_mm(xq: Any, x_scale: Any, weight_q: Any, w_scale: Any) -> Any:
    """GEMM + epilogue on codes (fp32 [M, 1] / [N] scales, fp16 out): compiled by native_quant as the race baseline."""
    import torch

    acc = torch._int_mm(xq, weight_q.t())
    out = torch.mul(acc, x_scale)
    out = out * w_scale
    return out.to(torch.float16)


NATIVE_SETTLED_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_NATIVE_SETTLED"
# sm75 (T4): (tiles under ``_NATIVE_LARGE_M`` rows, tiles from there on), by ``tiles`` entry; the first that passes its
# probe serves every weight shape from the first image. The race it replaces cost a new install its fast kernels for the
# first images and made a back-to-back client wait up to 3.5 s per image for one shape's timings.
# Under sustained load on two T4 (12 weight shapes of the image models), times faster than the kernel new installs start
# with: the small tile 1.29-1.73x at 512 rows, the large one 1.18-1.69x at 4096 and 4608 rows, the fastest of 7 there.
_NATIVE_SETTLED_TILES = (
    ((128, 256, 64, 64, 64, 64, 2, 1), (128, 256, 64, 64, 64, 64, 2, 4)),
    ((128, 256, 64, 64, 64, 64, 2, 4),),
)


def native_settled(index: int) -> Optional[dict]:
    """A plan entry for any weight shape on sm75 card ``index``, or None: another card, or race (switched off, forced, no
    usable tile). Asked outside ``native_prepare``: a change of that code would void every card's shipped tables. The
    caller checked that nothing captures or compiles: the first call per card may probe."""
    raw = (os.environ.get(NATIVE_SETTLED_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no") or mode() != "auto":
        return None
    import torch

    if family(torch.cuda.get_device_capability(index)) != 75 or not probed_tiles(index):
        return None
    ok = {tuple(int(v) for v in dims): t for t, dims in enumerate(tiles(75))}
    probed = probed_tiles(index)
    entry = {}
    for m, want in zip((min(_NATIVE_RACE_M), max(_NATIVE_RACE_M)), _NATIVE_SETTLED_TILES):
        entry[m] = next(
            (
                ok[d]
                for d in want
                if ok.get(d) in probed
                and has_kernel(
                    75, ok[d], torch.float16, torch.float32, torch.float32, False, EPI_NATIVE
                )
            ),
            None,
        )
        if entry[m] is None:
            return None
    return entry


# (card, N, K) -> {race M: tile or None}, sm75 NativeWeightOnlyLinear
_NATIVE_PLAN: dict = {}
_NATIVE_RACES: dict = {}
_NATIVE_LARGE_M = 1024
_NATIVE_RACE_M = _RACE_M


def native_point(m: int) -> int:
    return max(_NATIVE_RACE_M) if int(m) >= _NATIVE_LARGE_M else min(_NATIVE_RACE_M)


def native_served_kind(index: Any) -> str:
    try:
        from . import diffusion_native_quant as nq
        from .diffusion_bg_compile import eager_forced

        # a forced-eager render (Detailer crop, in-flight background compile) serves eager and never compiles here
        if eager_forced():
            return "eager"
        return "compiled" if nq.served_native_mm_ready(index) else "eager"
    except Exception:  # noqa: BLE001
        return "eager"


def _native_today(index: Any) -> tuple:
    import torch
    if native_served_kind(index) == "compiled":
        try:
            from . import diffusion_native_quant as nq
            mm = nq.served_native_mm(index)
        except Exception:  # noqa: BLE001
            mm = None
        if mm is not None:
            return "compiled", lambda a, w_, x_, s_, b_: mm(a, x_.reshape(-1, 1), w_, s_)
    return "eager", lambda a, w_, x_, s_, b_: reference_native(a, w_, x_, s_, torch.float16)


def native_prepare(weight_q: Any, x_dtype: Any, has_bias: bool) -> None:
    """Once per (card, N, K), outside any capture: race native-epilogue tiles (sm75, fp16, no bias)."""
    import torch
    try:
        if mode() == "off" or has_bias or x_dtype != torch.float16 or not weight_q.is_cuda:
            return
        index = weight_q.device.index
        key = (index, int(weight_q.shape[0]), int(weight_q.shape[1]))
        if key in _NATIVE_PLAN:
            return
        if torch.cuda.is_current_stream_capturing() or _thread_compiling():
            return
        _NATIVE_PLAN[key] = {}
        if family(torch.cuda.get_device_capability(index)) != 75 or not probed_tiles(index):
            return
        kind, today = _native_today(index)
        cached = _native_cache_get(index, key, kind)
        if cached is not None:
            _NATIVE_PLAN[key] = cached
            return
        g = torch.Generator(device = "cpu").manual_seed(13)
        ws = (torch.rand(weight_q.shape[0], generator = g) * 1e-3 + 1e-5).to(weight_q.device)
        entry = {}
        for m in _NATIVE_RACE_M:
            r = race(index, weight_q, ws, None, torch.float32, today, m, epilogue = EPI_NATIVE)
            if mode() == "force" and r.get("us"):
                digits = [t for t in r["us"] if t.isdigit()]
                r["tile"] = int(min(digits, key = lambda t: r["us"][t])) if digits else None
            entry[m] = r["tile"]
            _NATIVE_RACES.setdefault(key, {})[m] = dict(r, today = kind)
        _NATIVE_PLAN[key] = entry
        _native_cache_put(index, key, entry, kind)
    except Exception:  # noqa: BLE001
        return


# (card, N, K) -> owner: shapes whose race waits for an idle spell (``native_prepare_or_defer``)
_NATIVE_DEFERRED: dict = {}
# (card, N, K) whose weight sat offloaded at idle: raced inline in the next forward, as before
_NATIVE_INLINE: set = set()
# back-to-back renders before a never-idle client's queued shapes race one per render end
_NATIVE_TRICKLE_AFTER = 3
# "0": a host-offloaded weight is not staged for the idle race; its shape races inline, as before
NATIVE_DEFER_STAGE_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_STAGE"
_NATIVE_STAGE_HEADROOM_BYTES = 256 << 20


def native_defer_stage_enabled() -> bool:
    raw = (os.environ.get(NATIVE_DEFER_STAGE_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _native_stageable(weight_q: Any) -> bool:
    import torch
    return (
        native_defer_stage_enabled()
        and isinstance(weight_q, torch.Tensor)
        and weight_q.device.type == "cpu"
        and weight_q.dtype == torch.int8
        and weight_q.ndim == 2
    )


def _native_stage_fits(card: int, weight_q: Any) -> bool:
    import torch

    need = int(weight_q.numel()) * int(weight_q.element_size()) + _NATIVE_STAGE_HEADROOM_BYTES
    try:
        from utils.hardware import trusted_mem_get_info
        free, _total = trusted_mem_get_info(torch.device("cuda", card))
    except Exception:  # noqa: BLE001
        try:
            free, _total = torch.cuda.mem_get_info(card)
        except Exception:  # noqa: BLE001
            return False
    return int(free) >= need


def _native_stage_weight(card: int, weight_q: Any) -> Any:
    """A temporary ``cuda:<card>`` copy of a host-offloaded weight for one idle race; None = race it inline."""
    import torch

    if not (_native_stageable(weight_q) and _native_stage_fits(card, weight_q)):
        return None
    try:
        return weight_q.detach().to(device = torch.device("cuda", card))
    except Exception:  # noqa: BLE001
        return None


def native_prepare_or_defer(weight_q: Any, x_dtype: Any, has_bias: bool) -> None:
    """The layer forward's hook (request path). On an image render or load (``diffusion_int8_cutlass_defer.allow``)
    a shape with no stored verdict is not raced here, where its race (seconds per shape on a T4) landed in the first
    denoise step: it runs the stock ``_int_mm`` path (``native_tile`` None) and ``native_prepare`` races it on the
    deferred-race thread once Studio is idle, one shape per unit (a client busy past ``_NATIVE_TRICKLE_AFTER``
    renders: one per render end). A stored verdict is served at once, as before. Not armed (video) or ``UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER=0``: ``native_prepare`` inline."""
    import torch
    try:
        index = weight_q.device.index
        key = (index, int(weight_q.shape[0]), int(weight_q.shape[1]))
        if key in _NATIVE_PLAN or key in _NATIVE_DEFERRED:
            return
        if (
            x_dtype == torch.float16
            and not has_bias
            and weight_q.is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and not _thread_compiling()
        ):
            settled = native_settled(index)
            if settled is not None:
                _NATIVE_PLAN[key] = settled
                return
        from . import diffusion_int8_cutlass_defer as defer

        if (
            not defer.allowed()
            or key in _NATIVE_INLINE
            or mode() == "off"
            or has_bias
            or x_dtype != torch.float16
            or not weight_q.is_cuda
            or torch.cuda.is_current_stream_capturing()
            or _thread_compiling()
        ):
            native_prepare(weight_q, x_dtype, has_bias)
            return
        if family(torch.cuda.get_device_capability(index)) != 75 or not probed_tiles(index):
            _NATIVE_PLAN[key] = {}  # what native_prepare stores here, without probing twice
            return
        cached = _native_cache_get(index, key, native_served_kind(index))
        if cached is not None:
            _NATIVE_PLAN[key] = cached
            return
        import weakref
        from functools import partial

        owner = defer.current_owner() or 0
        _NATIVE_DEFERRED[key] = owner
        try:
            defer.schedule(
                index,
                [partial(_native_defer_unit, key, weakref.ref(weight_q), x_dtype)],
                _native_logger(),
                before = _native_defer_before,
                after = _native_defer_after,
                owner = owner,
                # idle spells first: only a client that stays busy past this many renders waits for one shape per render
                drain = False,
                promote_after = _NATIVE_TRICKLE_AFTER,
            )
        except Exception:
            _NATIVE_DEFERRED.pop(key, None)  # never queued: the next forward tries again
            raise
    except Exception:  # noqa: BLE001 - the stock path serves; the next load races
        return


def _native_logger() -> Any:
    try:
        from loggers import get_logger
        return get_logger(__name__)
    except Exception:  # noqa: BLE001
        return None


def _native_defer_before() -> bool:
    return True


def _native_defer_after() -> int:
    return 0


def _native_defer_unit(key: tuple, ref: Any, x_dtype: Any) -> Any:
    """One shape: ``native_prepare`` (race, verdict, disk cache) outside every capture on its card. False = a capture
    held it off (retried); 1 = a tile won (the next render re-records its CUDA graphs on it); 0 = it lost."""
    from .diffusion_cuda_graph import hold_device_off_capture

    if key not in _NATIVE_DEFERRED:
        return 0  # cancelled meanwhile
    weight_q = ref()
    if weight_q is None:
        _NATIVE_DEFERRED.pop(key, None)  # unloaded: the next load that needs it queues it again
        return 0
    import torch

    from . import diffusion_int8_cutlass_defer as defer

    card = key[0] if key[0] is not None else 0
    needs_stage = not weight_q.is_cuda
    if needs_stage and not _native_stageable(weight_q):
        _NATIVE_INLINE.add(key)  # group offload parked it on the host between renders
        _NATIVE_DEFERRED.pop(key, None)
        return 0
    # idle-only (``defer.race_idle``): a render arriving stops the race at its next timing check
    stop = defer.unit_stop()
    with hold_device_off_capture(card) as safe:
        if not safe:
            return False
        if needs_stage and stop is not None and stop.fired:
            return False
        staged = None
        target = weight_q
        if needs_stage:
            staged = _native_stage_weight(card, weight_q)
            if staged is None:
                _NATIVE_INLINE.add(key)
                _NATIVE_DEFERRED.pop(key, None)
                return 0
            target = staged
        races = _NATIVE_RACES.get(key)
        try:
            with torch.cuda.device(card), race_stop(stop):  # this thread's current card is 0
                native_prepare(target, x_dtype, False)
        finally:
            staged = None
            target = None
            if stop is not None and stop.fired:
                # nothing was stored: the shape stays queued for a later idle spell, on the stock path meanwhile
                _NATIVE_PLAN.pop(key, None)
                if races is None:
                    _NATIVE_RACES.pop(key, None)
                else:
                    _NATIVE_RACES[key] = races
            else:
                _NATIVE_DEFERRED.pop(key, None)
    del weight_q
    if stop is not None and stop.fired:
        return False
    return 1 if any(v is not None for v in (_NATIVE_PLAN.get(key) or {}).values()) else 0


def native_cancel(owner: Any = None) -> None:
    """Unload (None) / a failed load (its owner): forget the queued shapes so the next load that needs them queues
    them again (``diffusion_int8_cutlass_defer.cancel`` drops the units themselves)."""
    for key, o in list(_NATIVE_DEFERRED.items()):
        if owner is None or o == owner:
            _NATIVE_DEFERRED.pop(key, None)
    if owner is None:
        _NATIVE_INLINE.clear()


def _native_cache_key(index: int, kind: Optional[str] = None) -> Optional[str]:
    """Disk-cache key of the torchao plan + native kind: an eager-epilogue verdict never serves a compiled load."""
    from . import diffusion_int8_gemm as g8

    ckey = g8._cut_cache_key(index)
    if not ckey:
        return None
    return f"{ckey}|native|{mode()}|vs-{kind or native_served_kind(index)}"


def _native_cache_get(
    index: int,
    key: tuple,
    kind: Optional[str] = None,
) -> Optional[dict]:
    """A complete earlier race for this card and shape (seconds per shape on a T4), else None."""
    try:
        from . import diffusion_int8_gemm as g8

        nkey = _native_cache_key(index, kind)
        if not nkey:
            return None
        slot = g8._cut_cache_read().get(nkey)
        hit = slot.get(f"{key[1]}x{key[2]}") if isinstance(slot, dict) else None
        if not isinstance(hit, dict):
            return None
        ok = probed_tiles(index)
        entry = {m: hit.get(str(m)) for m in _NATIVE_RACE_M}
        if any(str(m) not in hit for m in _NATIVE_RACE_M) or any(
            v is not None and v not in ok for v in entry.values()
        ):
            return None
        return entry
    except Exception:  # noqa: BLE001 - no cache: race as before
        return None


def _native_cache_put(
    index: int,
    key: tuple,
    entry: dict,
    kind: Optional[str] = None,
) -> None:
    try:
        from . import diffusion_int8_gemm as g8

        nkey = _native_cache_key(index, kind)
        if not nkey:
            return
        table = g8._cut_cache_read()
        slot = table.pop(nkey, None)
        slot = dict(slot) if isinstance(slot, dict) else {}
        slot[f"{key[1]}x{key[2]}"] = {str(m): v for m, v in entry.items()}
        table[nkey] = slot
        g8._cut_cache_write(table)
    except Exception:  # noqa: BLE001 - the plan still holds for this process
        pass


def native_tile(xq: Any, weight_q: Any, x_scale: Any, w_scale: Any) -> Optional[int]:
    import torch

    if _thread_compiling():
        return None
    entry = _NATIVE_PLAN.get(
        (weight_q.device.index, int(weight_q.shape[0]), int(weight_q.shape[1]))
    )
    if not entry:
        return None
    tile = entry.get(native_point(xq.shape[0]))
    if tile is None:
        return None
    if x_scale.dtype != torch.float32 or w_scale.dtype != torch.float32:
        return None
    return (
        tile
        if eligible(xq, weight_q, x_scale.reshape(-1), w_scale.reshape(-1), None, torch.float16)
        else None
    )


def native_gemm(xq: Any, weight_q: Any, x_scale: Any, w_scale: Any, tile: int) -> Any:
    import torch
    return launch(
        xq,
        weight_q,
        x_scale.reshape(-1),
        w_scale.reshape(-1),
        None,
        75,
        tile,
        torch.float16,
        EPI_NATIVE,
    )


# Opaque op so a compiled trace keeps the CUTLASS GEMM where it won, not cuBLAS ``_int_mm`` + an inductor epilogue.
TRACED_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_TRACED"
_TRACED_OP = "unsloth_studio::i8_cutlass16_rt"
_TRACED: dict = {"op": None, "op_error": None, "cards": {}}
# (card, N, K) -> shipped entry the op serves; apart from _NATIVE_PLAN so eager loads keep their own races
_TRACED_PLAN: dict = {}
_TRACED_FALLBACK = [0, 0]


def traced_disabled() -> bool:
    raw = (os.environ.get(TRACED_ENV) or "").strip().lower()
    return raw in ("0", "off", "false", "no") or mode() == "off"


def _traced_fallback(xq: Any, x_scale: Any, weight_q: Any, w_scale: Any) -> Any:
    import torch

    capturing = True
    if xq.is_cuda:
        with torch.cuda.device(xq.device):
            capturing = torch.cuda.is_current_stream_capturing()
    if xq.is_cuda and not capturing:
        try:
            from . import diffusion_native_quant as nq
            mm = nq.served_native_mm(xq.device.index)
            if mm is not None:
                out = mm(xq, x_scale, weight_q, w_scale)
                _TRACED_FALLBACK[0] += 1
                return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:  # noqa: BLE001
            pass
    _TRACED_FALLBACK[1] += 1
    return native_mm(xq, x_scale, weight_q, w_scale)


def _traced_tile(xq: Any, weight_q: Any, x_scale: Any, w_scale: Any) -> Optional[int]:
    """``native_tile`` read from the armed shipped entries, not this process's eager races."""
    import torch

    entry = _TRACED_PLAN.get(
        (weight_q.device.index, int(weight_q.shape[0]), int(weight_q.shape[1]))
    )
    tile = (entry or {}).get(native_point(xq.shape[0]))
    if tile is None or x_scale.dtype != torch.float32 or w_scale.dtype != torch.float32:
        return None
    return (
        tile
        if eligible(xq, weight_q, x_scale.reshape(-1), w_scale.reshape(-1), None, torch.float16)
        else None
    )


def _traced_run(xq: Any, x_scale: Any, weight_q: Any, w_scale: Any) -> Any:
    """The op at run time: the plan's tile, else the fallback; it never races (unarmed shapes keep _int_mm)."""
    import torch

    from . import diffusion_native_quant as nq

    if xq.is_cuda:
        tile = _traced_tile(xq, weight_q, x_scale, w_scale)
        if tile is not None:
            try:
                out = native_gemm(xq, weight_q, x_scale, w_scale, tile)
                nq._CUT16_CALLS[0] += 1
                return out
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception:  # noqa: BLE001
                _TRACED_PLAN.clear()
    return _traced_fallback(xq, x_scale, weight_q, w_scale)


def traced_op() -> Any:
    if _TRACED["op"] is not None or _TRACED["op_error"] is not None:
        return _TRACED["op"]
    with _LOCK:
        if _TRACED["op"] is not None or _TRACED["op_error"] is not None:
            return _TRACED["op"]
        try:
            import torch

            ns, name = _TRACED_OP.split("::")
            if not hasattr(getattr(torch.ops, ns), name):

                @torch.library.custom_op(
                    _TRACED_OP,
                    mutates_args = (),
                    schema = "(Tensor xq, Tensor x_scale, Tensor weight_q, Tensor w_scale) -> Tensor",
                )
                def _i8_cutlass16_rt(xq, x_scale, weight_q, w_scale):
                    return _traced_run(xq, x_scale, weight_q, w_scale)

                @_i8_cutlass16_rt.register_fake
                def _(xq, x_scale, weight_q, w_scale):
                    return xq.new_empty((xq.shape[0], weight_q.shape[0]), dtype = torch.float16)

            _TRACED["op"] = getattr(getattr(torch.ops, ns), name).default
        except Exception as exc:  # noqa: BLE001
            _TRACED["op_error"] = f"{type(exc).__name__}: {exc}"[:2000]
    return _TRACED["op"]


def traced_enabled_for(index: Any) -> bool:
    return bool(_TRACED["cards"].get(index))


def traced_gemm(xq: Any, x_scale: Any, weight_q: Any, w_scale: Any) -> Any:
    return _TRACED["op"](xq, x_scale, weight_q, w_scale)


# Compiled graphs arm the op only from these, at load (a local idle verdict never arms: the cached unarmed graph would
# be recompiled). A point ships only if its tile stayed within ~2% of the fastest on every fresh Colab T4; the 4096 x
# 4096 (Qwen-Image-2.1, t1 vs t4 swapped by method) and every 512-row point did not.
_T4_128x256x64_S2_SW4 = (128, 256, 64, 64, 64, 64, 2, 4)
_SHIPPED_NATIVE: dict = {
    "Tesla T4": {
        (12288, 4096): {4096: _T4_128x256x64_S2_SW4},
        (4096, 12288): {4096: _T4_128x256x64_S2_SW4},
    },
}


def shipped_native_verdict(index: int, key: tuple) -> Optional[dict]:
    """{race point: tile index} shipped for ``key`` (card, N, K), or None if unshipped, incomplete or unmatched."""
    try:
        import torch

        table = _SHIPPED_NATIVE.get(str(torch.cuda.get_device_name(index)))
        dims = (table or {}).get((int(key[1]), int(key[2])))
        if not dims:
            return None
        rows = [tuple(int(v) for v in t) for t in tiles(75)]
        entry = {m: rows.index(tuple(d)) if tuple(d) in rows else None for m, d in dims.items()}
        # the large point must ship (it serves every 1024+ row call); a missing small point uses the compiled epilogue
        if not set(entry) <= set(_NATIVE_RACE_M) or max(_NATIVE_RACE_M) not in entry:
            return None
        if any(t is None for t in entry.values()):
            return None
        return entry
    except Exception:  # noqa: BLE001
        return None


def _traced_verdict(index: int, key: tuple) -> Optional[dict]:
    try:
        entry = shipped_native_verdict(index, key)
        if entry is None or native_served_kind(index) != "compiled":
            return None
        ok = probed_tiles(index)
        if any(t not in ok for t in entry.values()):
            return None
        return entry
    except Exception:  # noqa: BLE001
        return None


def _traced_defer_unit(key: tuple) -> Any:
    """One unarmed shape, at idle: raced on a stand-in weight; stored, never armed from. A render stops it."""
    from . import diffusion_int8_cutlass_defer as defer
    from .diffusion_cuda_graph import hold_device_off_capture

    if key not in _NATIVE_DEFERRED:
        return 0
    import torch

    card = key[0] if key[0] is not None else 0
    stop = defer.unit_stop()
    with hold_device_off_capture(card) as safe:
        if not safe:
            return False
        if native_settled(card) is not None:
            _NATIVE_DEFERRED.pop(key, None)
            return 0  # no layer would ever read the verdict
        races = _NATIVE_RACES.get(key)
        prev = _NATIVE_PLAN.pop(key, None)
        try:
            with torch.cuda.device(card), race_stop(stop):
                dev = torch.device("cuda", card)
                g = torch.Generator(device = dev).manual_seed(11)
                w = torch.randint(
                    -127, 128, (key[1], key[2]), generator = g, dtype = torch.int8, device = dev
                )
                # stored on disk for the next load; this load's plan and graphs stay as they were
                native_prepare(w, torch.float16, False)
                del w
        finally:
            _NATIVE_PLAN.pop(key, None)
            if prev is not None:
                _NATIVE_PLAN[key] = prev
            if stop is not None and stop.fired:
                if races is None:
                    _NATIVE_RACES.pop(key, None)
                else:
                    _NATIVE_RACES[key] = races
            else:
                _NATIVE_DEFERRED.pop(key, None)
    if stop is not None and stop.fired:
        return False
    return 0  # nothing this load runs changed: no graph refresh


def _traced_defer(index: int, keys: list) -> int:
    from functools import partial

    from . import diffusion_int8_cutlass_defer as defer

    if not defer.allowed():
        return 0
    todo = [k for k in keys if k not in _NATIVE_DEFERRED]
    if not todo:
        return 0
    owner = defer.current_owner() or 0
    for k in todo:
        _NATIVE_DEFERRED[k] = owner
    try:
        defer.schedule(
            index,
            [partial(_traced_defer_unit, k) for k in todo],
            _native_logger(),
            before = _native_defer_before,
            after = _native_defer_after,
            owner = owner,
            drain = False,
            promote_after = 0,
        )
    except Exception:
        for k in todo:
            _NATIVE_DEFERRED.pop(k, None)
        raise
    return len(todo)


def install_traced(
    transformer: Any,
    logger: Any = None,
    device: Any = None,
) -> int:
    if transformer is None:
        return 0
    try:
        import torch

        from .diffusion_native_quant import is_native_linear

        cands = [
            m
            for m in transformer.modules()
            if is_native_linear(m)
            and bool(getattr(m, "act_int8", False))
            and getattr(m, "bias", None) is None
            and getattr(m, "compute_dtype", None) == torch.float16
        ]
        for m in cands:
            m._cut16_traced = False
        if not cands or traced_disabled() or not torch.cuda.is_available() or library() is None:
            return 0
        if device is not None:
            device = torch.device(device)
            if device.type != "cuda":
                return 0
            if device.index is None:
                device = torch.device("cuda", int(torch.cuda.current_device()))
        sm75: dict = {}
        armed, waiting = 0, {}
        for m in cands:
            # each Linear on the card it runs on (a split denoiser spans cards)
            dev = device if device is not None else m.weight_q.device
            if dev.type != "cuda":
                continue
            index = dev.index if dev.index is not None else int(torch.cuda.current_device())
            if index not in sm75:
                sm75[index] = family(torch.cuda.get_device_capability(index)) == 75
            if not sm75[index]:
                continue
            key = (index, int(m.weight_q.shape[0]), int(m.weight_q.shape[1]))
            entry = _traced_verdict(index, key)
            if entry is None:
                waiting.setdefault(index, [])
                if key not in waiting[index]:
                    waiting[index].append(key)
                continue
            if traced_op() is None:
                return 0
            _TRACED_PLAN[key] = dict(entry)
            m._cut16_traced = True
            armed += 1
            _TRACED["cards"][index] = True
        queued = sum(_traced_defer(i, keys) for i, keys in waiting.items())
    except Exception:  # noqa: BLE001
        return 0
    if logger is not None and (armed or queued):
        logger.info(
            "diffusion.int8_cutlass: %d sm75 fp16 int8 W8A8 Linear(s) launch CUTLASS from compiled graphs through an "
            "opaque op (shipped verdicts); %d shape(s) without one keep cuBLAS _int_mm and race at idle "
            "(%s=0 keeps _int_mm)",
            armed,
            queued,
            TRACED_ENV,
        )
    return armed
