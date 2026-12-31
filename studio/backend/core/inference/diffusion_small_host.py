# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Low-RAM load route, used when a dense load would not fit RAM; UNSLOTH_DIFFUSION_SMALL_HOST=0|1 overrides."""

from __future__ import annotations

import inspect
import json
import os
import re
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from .diffusion_native_quant import int_mm_in_taken_sizes
from .diffusion_te_embed_host import merge_tied_token_tables
from .rocm_bf16 import is_rocm_torch
from .diffusion_compiling import is_compiling as _thread_compiling
from .diffusion_load_stop import raise_if_load_stopped

SMALL_HOST_ENV = "UNSLOTH_DIFFUSION_SMALL_HOST"
HOST_RAM_CHECK_ENV = "UNSLOTH_DIFFUSION_HOST_RAM_CHECK"
# test hook: caps every host reading the guards take (total, available, commit)
HOST_RAM_LIMIT_ENV = "UNSLOTH_DIFFUSION_HOST_RAM_LIMIT_MIB"
SMALL_HOST_ATTR = "_unsloth_small_host"

_MIB = 1024 * 1024
_STREAM_MIN_MIB = 512
_HOST_RESERVE_MIN_MIB = 3072
_HOST_RESERVE_FRACTION = 0.10
# Shared with fp8_storage_wanted, so single-file refusal never refuses a widened load that rule chose.
FP8_STORAGE_HOST_RESERVE_MIB = 4096
# fp16 T5 keeps wo in fp32 (_keep_in_fp32_modules), so it loads larger than stored.
_CONVERT_MARGIN = 1.15
_INT8_MIN_ELEMENTS = 1 << 22
# DiT denoisers the route stores as int8; a UNet (mostly convs) converts dense.
INT8_DENOISER_NAMES = ("transformer", "transformer_2", "unconditional_transformer")


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip().lower()


def small_host_disabled() -> bool:
    return _env(SMALL_HOST_ENV) in ("0", "off", "false", "no")


def small_host_forced() -> bool:
    return _env(SMALL_HOST_ENV) in ("1", "on", "true", "yes", "force")


def host_ram_check_disabled() -> bool:
    return _env(HOST_RAM_CHECK_ENV) in ("0", "off", "false", "no")


# "0": an explicit transformer_quant none / off on a small host falls back to int8.
DENSE_DENOISER_ENV = "UNSLOTH_DIFFUSION_SMALL_HOST_DENSE"


def dense_denoiser_enabled() -> bool:
    return _env(DENSE_DENOISER_ENV) not in ("0", "off", "false", "no")


# Int8 DiT weights in a memory-mapped scratch file; auto only when RAM is short, 0 = off, 1 = always.
SPILL_ENV = "UNSLOTH_DIFFUSION_SMALL_HOST_SPILL"
SPILL_DIR_ENV = "UNSLOTH_DIFFUSION_SMALL_HOST_SPILL_DIR"
_SPILL_DISK_MARGIN_MIB = 2048
# host bytes quantisation holds at once (bias, scale, D2H staging)
_SPILL_TRANSIENT_MIB = 256
# Same-width dense encoder: room for its mapped pages beside the int8 DiT.
_DENSE_TE_EMBED_FACTOR = 2
_SPILL_ALIGN = 64
_SPILL_PREFIX = "unsloth-int8-spill-"
# a spill here would be RAM again
_RAM_FILESYSTEMS = frozenset({"tmpfs", "ramfs", "devtmpfs", "hugetlbfs", "rootfs"})


def spill_disabled() -> bool:
    return _env(SPILL_ENV) in ("0", "off", "false", "no")


# A first load fetches weights before the host-RAM decision, which reads their headers.
DOWNLOAD_FIRST_ENV = "UNSLOTH_DIFFUSION_SMALL_HOST_DOWNLOAD_FIRST"


def download_first_enabled() -> bool:
    return _env(DOWNLOAD_FIRST_ENV) not in ("0", "off", "false", "no")


def spill_forced() -> bool:
    return _env(SPILL_ENV) in ("1", "on", "true", "yes", "force")


def spill_dir() -> Path:
    raw = (os.environ.get(SPILL_DIR_ENV) or "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    try:
        from utils.paths.storage_roots import cache_root as studio_cache_root
        return studio_cache_root() / "diffusion_int8_spill"
    except Exception:  # noqa: BLE001
        return Path.home() / ".cache" / "unsloth" / "diffusion_int8_spill"


def _fs_type(path: Path) -> Optional[str]:
    try:
        real = os.path.realpath(path)
        best, kind = "", None
        with open("/proc/mounts", encoding = "utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mnt = parts[1].replace("\\040", " ")
                inside = real == mnt or real.startswith(mnt.rstrip("/") + "/")
                if inside and len(mnt) >= len(best):
                    best, kind = mnt, parts[2]
        return kind
    except Exception:  # noqa: BLE001
        return None


def spill_capacity_mib(directory: Any = None) -> Optional[int]:
    """Free MiB for the spill, None if off, not Linux, RAM-backed or unwritable."""
    if spill_disabled() or not sys.platform.startswith("linux"):
        return None
    try:
        import shutil

        d = Path(directory) if directory is not None else spill_dir()
        # nearest existing ancestor: no directory is created unless the spill runs
        while not d.exists() and d.parent != d:
            d = d.parent
        kind = _fs_type(d)
        if kind is None or kind in _RAM_FILESYSTEMS or not os.access(d, os.W_OK):
            return None
        return int(shutil.disk_usage(d).free // _MIB)
    except Exception:  # noqa: BLE001
        return None


def _sweep_stale_spills(directory: Path) -> None:
    try:
        for f in directory.glob(f"{_SPILL_PREFIX}*.bin"):
            try:
                pid = int(f.name[len(_SPILL_PREFIX) :].split("-", 1)[0])
            except ValueError:
                continue
            if pid == os.getpid():
                continue
            try:
                os.kill(pid, 0)
                continue
            except ProcessLookupError:
                pass
            except PermissionError:
                continue
            try:
                f.unlink()
            except OSError:
                pass
    except Exception:  # noqa: BLE001
        pass


class Int8Spill:
    def __init__(self, directory: Any, nbytes: int):
        import torch

        d = Path(directory)
        d.mkdir(parents = True, exist_ok = True)
        _sweep_stale_spills(d)
        self.nbytes = max(_SPILL_ALIGN, int(nbytes))
        path = d / f"{_SPILL_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:8]}.bin"
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            try:
                # reserve now: ENOSPC under a shared mapping is SIGBUS
                os.posix_fallocate(fd, 0, self.nbytes)
            finally:
                os.close(fd)
            self.flat = torch.from_file(str(path), shared = True, size = self.nbytes, dtype = torch.int8)
        finally:
            try:
                path.unlink()
            except OSError:
                pass
        self.offset = 0

    def store(self, q: Any) -> Any:
        n = int(q.numel())
        start = -(-self.offset // _SPILL_ALIGN) * _SPILL_ALIGN
        if start + n > self.nbytes:
            raise RuntimeError("int8 spill file sized too small")
        view = self.flat[start : start + n].view(q.shape)
        view.copy_(q)
        self.offset = start + n
        return view


def spill_bytes_for(numels: list) -> int:
    return sum(-(-int(n) // _SPILL_ALIGN) * _SPILL_ALIGN for n in numels)


_ST_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def _safetensors_bytes_by_dtype(path: Path, keep: tuple[str, ...] = ()) -> dict[str, int]:
    return _header_sizes(path, keep)[0]


def _header_sizes(path: Path, keep: tuple[str, ...] = ()) -> tuple[dict[str, int], int]:
    """(bytes per dtype plus "kept", largest embedding bytes)."""
    from .diffusion_component_sizes import read_safetensors_header

    out: dict[str, int] = {}
    embed = 0
    header = read_safetensors_header(path, max_bytes = 256 * _MIB)
    if header is None:
        return out, embed
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        try:
            start, end = meta["data_offsets"]
            key = _ST_DTYPES.get(str(meta.get("dtype")), str(meta.get("dtype")).lower())
            out[key] = out.get(key, 0) + int(end) - int(start)
            if keep and any(f".{k}." in f".{name}." for k in keep):
                out["kept"] = out.get("kept", 0) + int(end) - int(start)
            if _is_embedding_name(name):
                embed = max(embed, int(end) - int(start))
        except Exception:  # noqa: BLE001
            continue
    return out, embed


def _is_embedding_name(name: str) -> bool:
    leaf = name.rsplit(".", 2)
    return "embed" in name or (len(leaf) >= 2 and leaf[-2] == "shared")


@dataclass(frozen = True)
class StoredComponent:
    name: str
    mib: int
    dtype: str
    # Stored MiB of _keep_in_fp32_modules tensors.
    kept_fp32_mib: int = 0
    library: str = ""
    # largest embedding (text encoders), converted on the host
    embed_mib: int = 0


def _keep_fp32_from_config(sub: Path) -> tuple[str, ...]:
    try:
        arch = (
            json.loads((sub / "config.json").read_text(encoding = "utf-8")).get("architectures")
            or [None]
        )[0]
        if not arch:
            return ()
        import transformers

        return _keep_fp32_patterns(getattr(transformers, str(arch), None))
    except Exception:  # noqa: BLE001
        return ()


def _weight_files(sub: Path) -> list[Path]:
    files = sorted(sub.glob("*.safetensors"))
    # from_pretrained does not read a model.fp16.safetensors variant beside model.safetensors.
    plain = [f for f in files if "." not in f.name[: -len(".safetensors")]]
    return plain or files


def snapshot_weights_complete(
    snapshot: Any,
    skip: Any = (),
    variant: Optional[str] = None,
) -> bool:
    try:
        root = Path(snapshot)
        index = json.loads((root / "model_index.json").read_text(encoding = "utf-8"))
    except Exception:  # noqa: BLE001
        return True
    for name, entry in index.items():
        if name.startswith("_") or name in skip:
            continue
        if not (isinstance(entry, list) and len(entry) >= 2 and entry[0] and entry[1]):
            continue
        sub = root / name
        if not sub.is_dir():
            return False
        files = list(sub.glob("*.safetensors")) + list(sub.glob("*.bin"))
        shard_indexes = list(sub.glob("*.index.json"))
        if variant:
            marks = (f".{variant}.", f".{variant}-")
            files = [f for f in files if any(m in f.name for m in marks)]
            shard_indexes = [
                f for f in sub.glob("*.index*.json") if any(m in f.name for m in marks)
            ]
        if not files and (sub / "config.json").is_file():
            return False  # a model folder without weights; tokenizer / scheduler folders have no config.json
        indexed_shards = set()
        for shard_index in shard_indexes:
            try:
                shards = set(
                    json.loads(shard_index.read_text(encoding = "utf-8"))
                    .get("weight_map", {})
                    .values()
                )
            except Exception:  # noqa: BLE001
                return False
            if any(not (sub / shard).is_file() for shard in shards):
                return False
            indexed_shards.update(shards)
        # Numbered shards still need the index the loader opens.
        if any(
            re.search(r"-\d{5}-of-\d{5}(?:\.[^.]+)?\.(?:safetensors|bin)$", f.name)
            and f.name not in indexed_shards
            for f in files
        ):
            return False
    return True


def stored_components(snapshot: Any) -> dict[str, StoredComponent]:
    out: dict[str, StoredComponent] = {}
    try:
        root = Path(snapshot)
        if not root.is_dir():
            return out
        try:
            index = json.loads((root / "model_index.json").read_text(encoding = "utf-8"))
        except Exception:  # noqa: BLE001
            index = {}
        for sub in sorted(p for p in root.iterdir() if p.is_dir()):
            totals: dict[str, int] = {}
            embed = 0
            keep = _keep_fp32_from_config(sub) if sub.name.startswith("text_encoder") else ()
            for f in _weight_files(sub):
                sizes, largest = _header_sizes(f, keep)
                embed = max(embed, largest)
                for k, v in sizes.items():
                    totals[k] = totals.get(k, 0) + v
            kept = totals.pop("kept", 0)
            if not totals:
                continue
            dtype = max(totals.items(), key = lambda kv: kv[1])[0]
            entry = index.get(sub.name)
            library = str(entry[0]) if isinstance(entry, list) and entry and entry[0] else ""
            out[sub.name] = StoredComponent(
                sub.name,
                -(-sum(totals.values()) // _MIB),
                dtype,
                -(-kept // _MIB),
                library,
                -(-embed // _MIB) if sub.name.startswith("text_encoder") else 0,
            )
    except Exception:  # noqa: BLE001 - no claim
        return {}
    return out


def small_host_components(
    stored: dict[str, StoredComponent], supplied: Any = ()
) -> dict[str, StoredComponent]:
    """The small-host decision and the float16 encoder pick must call this to price the same set."""
    skip = set(supplied or ())
    return {name: comp for name, comp in stored.items() if name not in skip}


def resolve_snapshot_dir(repo_or_dir: Any, cache_dir: Any = None) -> Optional[Path]:
    try:
        p = Path(str(repo_or_dir)).expanduser()
        if p.is_dir():
            return p
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(str(repo_or_dir), "model_index.json", cache_dir = cache_dir)
        if isinstance(hit, str):
            return Path(hit).parent
    except Exception:  # noqa: BLE001
        return None
    return None


def _host_ram_limit_mib() -> int:
    try:
        return max(0, int((os.environ.get(HOST_RAM_LIMIT_ENV) or "").strip()))
    except ValueError:
        return 0


def _capped(value: Optional[int], limit: int) -> Optional[int]:
    if limit <= 0:
        return value
    return limit if value is None else min(value, limit)


def host_ram_mib(keep_mib: int = 0) -> tuple[Optional[int], Optional[int]]:
    """Total and free RAM; ``keep_mib``: mapped weights that stay in use, which a container limit counts as used."""
    from .diffusion_memory import _allocatable_host_memory_mib, _host_ram_capacity_mib

    limit = _host_ram_limit_mib()
    free = _allocatable_host_memory_mib(keep_mib)
    return _capped(_host_ram_capacity_mib(), limit), _capped(free, limit)


def host_commit_mib() -> Optional[int]:
    """Windows commit headroom MiB (None elsewhere or unreadable), capped by the HOST_RAM_LIMIT_ENV test hook."""
    from .diffusion_memory import _windows_commit_headroom_mib

    headroom = _windows_commit_headroom_mib()
    return None if headroom is None else _capped(headroom, _host_ram_limit_mib())


def host_reserve_mib(total_mib: Optional[int]) -> int:
    return max(_HOST_RESERVE_MIN_MIB, int((total_mib or 0) * _HOST_RESERVE_FRACTION))


def single_file_host_reserve_mib(total_mib: Optional[int]) -> int:
    """Capped at the fp8-storage rule's reserve: above 40 GB, 10% would refuse loads that rule widens."""
    return min(host_reserve_mib(total_mib), FP8_STORAGE_HOST_RESERVE_MIB)


def _dtype_name(dtype: Any) -> str:
    return str(dtype).replace("torch.", "")


def _itemsize(name: str) -> int:
    return {"float32": 4, "bfloat16": 2, "float16": 2, "float8_e4m3fn": 1, "float8_e5m2": 1}.get(
        name, 2
    )


@dataclass(frozen = True)
class SmallHostDecision:
    engaged: bool
    reason: str
    available_mib: Optional[int] = None
    total_mib: Optional[int] = None
    dense_host_mib: int = 0
    route_host_mib: int = 0
    commit_mib: Optional[int] = None
    dense_commit_mib: int = 0
    # component -> stored dtype it loads at (memory-mapped)
    storage_dtypes: dict[str, str] = field(default_factory = dict)
    refuse: Optional[str] = None
    int8_spill: bool = False
    spill_route_host_mib: int = 0
    # True: the denoiser stays memory-mapped at its stored dtype, cast per call, instead of int8.
    dense_denoiser: bool = False


def small_host_ineligible(compute_dtype: Any, *, device: str) -> Optional[str]:
    """Why the route cannot engage whatever the weights hold, else None; known before any download."""
    if small_host_disabled():
        return f"{SMALL_HOST_ENV}=0"
    if str(device) != "cuda":
        return "not a CUDA load"
    compute = _dtype_name(compute_dtype)
    if compute not in ("float16", "float32"):
        return f"compute dtype {compute} needs no conversion"
    return None


def _converted_components(
    components: dict[str, StoredComponent], compute: str = "float16"
) -> dict[str, StoredComponent]:
    return {
        name: comp
        for name, comp in components.items()
        if comp.mib >= _STREAM_MIN_MIB
        and (
            # A bfloat16 load reads bfloat16 weights as stored.
            (comp.dtype == "bfloat16" and compute != "bfloat16")
            or (
                comp.dtype == "float32"
                and name in INT8_DENOISER_NAMES
                and _itemsize(compute) < _itemsize(comp.dtype)
            )
        )
    }


def _dense_mib(converted: dict[str, StoredComponent], compute: str) -> int:
    return int(
        sum(c.mib * _itemsize(compute) / _itemsize(c.dtype) for c in converted.values())
        * _CONVERT_MARGIN
    )


def _dense_commit_mib(
    converted: dict[str, StoredComponent], dense: int, pread_libraries: tuple[str, ...]
) -> int:
    # Windows charges copy-on-write safetensors views to commit until the load ends; pread holds no view.
    return dense + int(
        sum(c.mib for c in converted.values() if c.library not in pread_libraries) * _CONVERT_MARGIN
    )


def _dense_fits(
    dense: int,
    dense_commit: int,
    reserve: int,
    host_available_mib: Optional[int],
    commit: Optional[int],
) -> bool:
    commit_fits = commit is None or dense_commit + reserve <= commit
    return (
        host_available_mib is not None
        and dense + reserve <= int(host_available_mib)
        and commit_fits
    )


def dense_load_fits(
    components: dict[str, StoredComponent],
    compute_dtype: Any,
    *,
    host_total_mib: Optional[int],
    host_available_mib: Optional[int],
    host_commit_mib: Optional[int] = None,
    pread_libraries: tuple[str, ...] = (),
) -> tuple[Optional[bool], int]:
    """(fits, dense MiB), priced as decide_small_host does; fits is None when host RAM is unreadable."""
    compute = _dtype_name(compute_dtype)
    converted = _converted_components(components, compute)
    if not converted:
        return True, 0
    dense = _dense_mib(converted, compute)
    if host_available_mib is None:
        return None, dense
    commit = None if host_commit_mib is None else int(host_commit_mib)
    reserve = host_reserve_mib(host_total_mib)
    return _dense_fits(
        dense,
        _dense_commit_mib(converted, dense, pread_libraries),
        reserve,
        host_available_mib,
        commit,
    ), dense


def decide_small_host(
    components: dict[str, StoredComponent],
    compute_dtype: Any,
    *,
    device: str,
    host_total_mib: Optional[int],
    host_available_mib: Optional[int],
    lora_active: bool = False,
    host_commit_mib: Optional[int] = None,
    pread_libraries: tuple[str, ...] = (),
    spill_free_mib: Optional[int] = None,
    dense_denoiser: bool = False,
    force: bool = False,
    refuse_when_ineligible: bool = False,
) -> SmallHostDecision:
    """Same-dtype loads already stay memory-mapped; Windows commit exhaustion crashes natively (#13432, #14513)."""
    skip = small_host_ineligible(compute_dtype, device = device)
    if skip:
        if refuse_when_ineligible and not small_host_disabled():
            return _ineligible_decision(
                skip,
                components,
                compute_dtype,
                host_total_mib = host_total_mib,
                host_available_mib = host_available_mib,
                host_commit_mib = host_commit_mib,
                pread_libraries = pread_libraries,
            )
        return SmallHostDecision(False, skip)
    compute = _dtype_name(compute_dtype)
    converted = _converted_components(components, compute)
    if not converted:
        return SmallHostDecision(False, "no large bf16 component to convert")
    dense = _dense_mib(converted, compute)
    # Encoders stay memory-mapped, T5's fp32 layers too, except a token embedding widened to float32.
    route = sum(
        c.mib // _itemsize(c.dtype)
        if n in INT8_DENOISER_NAMES and not dense_denoiser
        else _widened_embed_mib(c, compute)
        if n.startswith("text_encoder")
        else c.kept_fp32_mib * 4 // _itemsize(c.dtype)
        if n in INT8_DENOISER_NAMES
        else c.mib * _itemsize(compute) // _itemsize(c.dtype)
        for n, c in converted.items()
    )
    reserve = host_reserve_mib(host_total_mib)
    dense_commit = _dense_commit_mib(converted, dense, pread_libraries)
    storage = {name: comp.dtype for name, comp in converted.items()}
    forced = force or small_host_forced()
    if host_available_mib is None and not forced:
        return SmallHostDecision(False, "host RAM unreadable", dense_host_mib = dense)
    commit = None if host_commit_mib is None else int(host_commit_mib)
    fits = _dense_fits(dense, dense_commit, reserve, host_available_mib, commit)
    commit_note = (
        ""
        if commit is None
        else f", {commit} MiB commit headroom (dense needs ~{dense_commit} MiB)"
    )
    extra = {"commit_mib": commit, "dense_commit_mib": dense_commit}
    if fits and not forced:
        return SmallHostDecision(
            False,
            f"dense {compute} load ({dense} MiB) fits {host_available_mib} MiB available host RAM{commit_note}",
            host_available_mib,
            host_total_mib,
            dense,
            route,
            **extra,
        )
    if lora_active and not forced:
        # the int8 denoiser cannot carry adapters
        return SmallHostDecision(
            False,
            f"LoRA adapters need the dense denoiser (dense load ~{dense} MiB, {host_available_mib} MiB available"
            f"{commit_note})",
            host_available_mib,
            host_total_mib,
            dense,
            route,
            **extra,
        )
    spill, spill_route = (
        (False, route)
        if dense_denoiser
        else _spill_choice(converted, compute, route, reserve, host_available_mib, spill_free_mib)
    )
    need = spill_route if spill else route
    refuse = None
    if (
        host_available_mib is not None
        and need + reserve > int(host_available_mib)
        and not host_ram_check_disabled()
    ):
        refuse = _refusal(need, reserve, host_available_mib, "even the low-memory route")
    why = (
        (
            f"{SMALL_HOST_ENV}=1"
            if small_host_forced()
            else f"forced by the load (dense {compute} would fit)"
        )
        if forced and fits
        else f"dense {compute} load needs ~{dense} MiB + {reserve} MiB reserve of host RAM, "
        f"{host_available_mib} MiB available{commit_note}"
    )
    return SmallHostDecision(
        True,
        why,
        host_available_mib,
        host_total_mib,
        dense,
        route,
        storage_dtypes = storage,
        refuse = refuse,
        int8_spill = spill,
        spill_route_host_mib = spill_route if spill else 0,
        dense_denoiser = bool(dense_denoiser),
        **extra,
    )


def _ineligible_decision(
    skip: str,
    components: dict[str, StoredComponent],
    compute_dtype: Any,
    *,
    host_total_mib: Optional[int],
    host_available_mib: Optional[int],
    host_commit_mib: Optional[int],
    pread_libraries: tuple[str, ...],
) -> SmallHostDecision:
    fits, dense = dense_load_fits(
        components,
        compute_dtype,
        host_total_mib = host_total_mib,
        host_available_mib = host_available_mib,
        host_commit_mib = host_commit_mib,
        pread_libraries = pread_libraries,
    )
    if fits is not False or host_ram_check_disabled():
        return SmallHostDecision(False, skip, dense_host_mib = dense)
    compute = _dtype_name(compute_dtype)
    reserve = host_reserve_mib(host_total_mib)
    return SmallHostDecision(
        False,
        f"{skip}; dense {compute} load needs ~{dense} MiB + {reserve} MiB reserve of host RAM, "
        f"{host_available_mib} MiB available",
        host_available_mib,
        host_total_mib,
        dense,
        refuse = _refusal(dense, reserve, host_available_mib, f"a {compute} load of its weights"),
    )


def _spill_choice(
    converted: dict[str, StoredComponent],
    compute: str,
    route: int,
    reserve: int,
    available: Optional[int],
    spill_free_mib: Optional[int],
) -> tuple[bool, int]:
    """(spill, host MiB of the spilled route). Auto only when the in-RAM route does not fit."""
    dit = sum(c.mib // _itemsize(c.dtype) for n, c in converted.items() if n in INT8_DENOISER_NAMES)
    if not dit or spill_free_mib is None or spill_disabled():
        return False, route
    # route holds a widened encoder embedding only; a same-width one joins here
    embed = sum(
        c.embed_mib * _itemsize(compute) // _itemsize(c.dtype)
        for n, c in converted.items()
        if n.startswith("text_encoder") and not _widened_embed_mib(c, compute)
    )
    short = available is not None and route + _DENSE_TE_EMBED_FACTOR * embed + reserve > int(
        available
    )
    if not (short or spill_forced()) or dit + _SPILL_DISK_MARGIN_MIB > int(spill_free_mib):
        return False, route
    return True, route - dit + embed + _SPILL_TRANSIENT_MIB


def _widened_embed_mib(comp: StoredComponent, compute: str) -> int:
    if _itemsize(compute) <= _itemsize(comp.dtype):
        return 0
    return comp.embed_mib * _itemsize(compute) // _itemsize(comp.dtype)


def _refusal(
    need: int,
    reserve: int,
    available: Optional[int],
    what: str,
    total: Optional[int] = None,
    instead: Optional[str] = None,
) -> str:
    """With ``total``, a need above all the RAM says so: closing other applications would not help there."""
    needs = (
        f"Not enough system RAM to load this model: {what} needs about {(need + reserve) / 1024:.1f} GB "
        f"of host memory and"
    )
    if total and need + reserve > int(total):
        advice = instead or "Pick a smaller or GGUF model"
        return (
            f"{needs} this computer has {int(total) / 1024:.1f} GB. {advice}, or set "
            f"{HOST_RAM_CHECK_ENV}=0 to try anyway."
        )
    return (
        f"{needs} {((available or 0)) / 1024:.1f} GB is available. Close other applications, "
        f"pick a smaller or GGUF model, or set {HOST_RAM_CHECK_ENV}=0 to try anyway."
    )


def torch_dtype_map(decision: SmallHostDecision, compute_dtype: Any) -> Any:
    if not decision.engaged or not decision.storage_dtypes:
        return compute_dtype
    import torch

    mapping: dict[str, Any] = {"default": compute_dtype}
    for name, dtype in decision.storage_dtypes.items():
        mapping[name] = getattr(torch, dtype)
    return mapping


INT8_ACT_ENV = "UNSLOTH_DIFFUSION_SMALL_HOST_INT8_ACT"
# Families with W8A8 quality checked by LPIPS against a bf16 reference.
INT8_ACT_FAMILIES = frozenset({"qwen-image", "qwen-image-edit", "krea-2"})
# Activations too outlier-heavy for plain W8A8: ConvRot (block Hadamard) on weights and inputs.
INT8_ACT_ROTATED_FAMILIES = frozenset({"krea-2"})
# Prompt layers kept weight-only: int8 inputs there added most of the error.
INT8_ACT_WEIGHT_ONLY: dict[str, tuple[str, ...]] = {"krea-2": ("text_fusion.", "txt_in.")}
# torch._int_mm: rows M > 16, K and N multiples of 8.
_INT8_ACT_MIN_ROWS = 17
_INT8_ACT_ALIGN = 8
_INT8_ACT_DEVICE_OK: dict[int, bool] = {}
_INT8_ACT_COUNTS = {"int8_act": 0, "dequant": 0}


def int8_act_disabled() -> bool:
    return _env(INT8_ACT_ENV) in ("0", "off", "false", "no")


def int8_act_family(fam: Any) -> bool:
    if int8_act_disabled():
        return False
    name = str(getattr(fam, "name", fam) or "").strip().lower()
    return name in INT8_ACT_FAMILIES


def int8_act_rot_group(fam: Any) -> int:
    """ConvRot group size; 0 = unrotated."""
    from .diffusion_convrot import DEFAULT_CONVROT_GROUPSIZE

    name = str(getattr(fam, "name", fam) or "").strip().lower()
    return DEFAULT_CONVROT_GROUPSIZE if name in INT8_ACT_ROTATED_FAMILIES else 0


def int8_act_weight_only(fam: Any) -> tuple[str, ...]:
    return INT8_ACT_WEIGHT_ONLY.get(str(getattr(fam, "name", fam) or "").strip().lower(), ())


def _rotate_rows(x2: Any, group: int) -> Any:
    """H is a Kronecker power of H4, so group 256 goes through two 16x16 products."""
    from .diffusion_convrot import (
        build_convrot_hadamard,
        is_power_of_four,
        rotate_convrot_activation,
    )

    root = int(round(group**0.5))
    if root * root != group or not is_power_of_four(root):
        h = build_convrot_hadamard(group, device = x2.device, dtype = x2.dtype)
        return rotate_convrot_activation(x2, h, group)
    h = build_convrot_hadamard(root, device = x2.device, dtype = x2.dtype)
    y = x2.reshape(-1, root) @ h
    return (h @ y.reshape(-1, root, root)).reshape(x2.shape)


def int8_act_counts() -> dict[str, int]:
    return dict(_INT8_ACT_COUNTS)


def int8_act_device_ok(device: Any) -> bool:
    """sm_75 CUDA only (no bf16 W8A8 win on sm_80+; ROCm differs); torch._int_mm must be exact."""
    import torch

    try:
        dev = torch.device(device)
        if dev.type != "cuda" or is_rocm_torch(torch):
            return False
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
    except Exception:  # noqa: BLE001
        return False
    hit = _INT8_ACT_DEVICE_OK.get(idx)
    if hit is not None:
        return hit
    ok = False
    try:
        if tuple(torch.cuda.get_device_capability(idx)) == (7, 5) and hasattr(torch, "_int_mm"):
            g = torch.Generator(device = "cpu").manual_seed(0)
            a = torch.randint(-127, 128, (32, 64), generator = g, dtype = torch.int8)
            b = torch.randint(-127, 128, (48, 64), generator = g, dtype = torch.int8)
            want = a.to(torch.int64) @ b.to(torch.int64).t()
            got = torch._int_mm(a.to(dev), b.to(dev).t())
            ok = bool(torch.equal(got.cpu().to(torch.int64), want))
    except Exception:  # noqa: BLE001 - no usable int8 GEMM: keep the dequantised path
        ok = False
    _INT8_ACT_DEVICE_OK[idx] = ok
    return ok


def enable_int8_act_(module: Any) -> int:
    """Enables W8A8 (the per-call gate still applies); returns the count."""
    if int8_act_disabled() or _INT8_CLS is None:
        return 0
    count = 0
    linears = [sub for sub in module.modules() if isinstance(sub, _INT8_CLS)]
    # rotated builds keep some Linears weight-only by design
    rotated = any(sub.rot_group for sub in linears)
    for sub in linears:
        if rotated and not sub.rot_group:
            continue
        sub.act_int8 = True
        count += 1
    return count


def _int8_linear_class():
    import torch
    import torch.nn.functional as F

    class Int8WeightLinear(torch.nn.Module):
        """Int8 per-output-channel weights; with rot_group the codes are ConvRot-rotated, so inputs rotate first."""

        def __init__(
            self,
            qweight,
            scale,
            bias,
            in_features: int,
            out_features: int,
            rot_group: int = 0,
        ):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.qweight = torch.nn.Parameter(qweight, requires_grad = False)
            self.scale = torch.nn.Parameter(scale, requires_grad = False)
            self.bias = None if bias is None else torch.nn.Parameter(bias, requires_grad = False)
            self.act_int8 = False
            self.rot_group = int(rot_group)

        def _int8_act_ok(self, x) -> bool:
            if not self.act_int8 or x.dtype is not torch.float32 or not x.is_cuda:
                return False
            if self.in_features % _INT8_ACT_ALIGN or self.out_features % _INT8_ACT_ALIGN:
                return False
            if x.numel() // max(1, self.in_features) < _INT8_ACT_MIN_ROWS:
                return False
            return int8_act_device_ok(x.device)

        def _int8_rows(self, x):
            x2 = x.reshape(-1, self.in_features)
            if self.rot_group:
                x2 = _rotate_rows(x2, self.rot_group)
            xs = torch.linalg.vector_norm(x2, ord = float("inf"), dim = 1, keepdim = True)
            xs = xs.clamp_min_(1e-12).div_(127.0)
            return torch.div(x2, xs).round_().clamp_(-127, 127).to(torch.int8), xs

        def _forward_int8_act(
            self,
            x,
            rows = None,
        ):
            xq, xs = self._int8_rows(x) if rows is None else rows
            acc = int_mm_in_taken_sizes(xq, self.qweight.t())
            y = torch.mul(acc, xs).mul_(self.scale.reshape(1, -1).to(torch.float32))
            if self.bias is not None:
                y.add_(self.bias.to(torch.float32))
            return y.reshape(*x.shape[:-1], self.out_features)

        def forward(self, x):
            # Eager-only: mutating a global int under Dynamo recompiles every call.
            count = not _thread_compiling()
            if self._int8_act_ok(x):
                if count:
                    _INT8_ACT_COUNTS["int8_act"] += 1
                return self._forward_int8_act(x)
            if self.act_int8 and count:
                _INT8_ACT_COUNTS["dequant"] += 1
            if self.rot_group:
                x = _rotate_rows(x.reshape(-1, self.in_features), self.rot_group).reshape(x.shape)
            scale = self.scale
            if scale.dtype == x.dtype:
                # int8 * float promotes: cast and scale in one pass, bit-identical.
                w = torch.mul(self.qweight, scale)
            else:
                w = self.qweight.to(x.dtype) * scale.to(x.dtype)
            return F.linear(x, w, None if self.bias is None else self.bias.to(x.dtype))

        def extra_repr(self) -> str:
            rot = f", ConvRot g{self.rot_group}" if self.rot_group else ""
            return f"in_features={self.in_features}, out_features={self.out_features}, int8 weight{rot}"

    return Int8WeightLinear


_INT8_CLS = None


def shared_int8_linears(x: Any, linears: tuple) -> Optional[list]:
    """``[m(x) for m in linears]`` bit for bit, ``x`` rotated and quantised once; None when it does not apply."""
    first = linears[0]
    if _INT8_CLS is None or any(type(m) is not _INT8_CLS for m in linears) or not first.rot_group:
        return None
    if _thread_compiling():
        return None
    from .diffusion_int8_gemm import _hooked

    if any(
        # an offloaded or hooked layer keeps its own forward
        m.rot_group != first.rot_group
        or m.qweight.device != x.device
        or _hooked(m)
        or not m._int8_act_ok(x)
        for m in linears
    ):
        return None
    _INT8_ACT_COUNTS["int8_act"] += len(linears)
    rows = first._int8_rows(x)
    return [m._forward_int8_act(x, rows) for m in linears]


def int8_linear_class():
    global _INT8_CLS
    if _INT8_CLS is None:
        _INT8_CLS = _int8_linear_class()
    return _INT8_CLS


def quantize_int8_weight_(
    module: Any,
    *,
    compute_dtype: Any,
    work_device: Any,
    keep_device: Any = "cpu",
    act_int8: bool = False,
    spill_dir: Any = None,
    stored_dtype: Any = None,
    rot_group: int = 0,
    weight_only: tuple[str, ...] = (),
) -> dict[str, int]:
    """Replace large nn.Linear with per-row int8 weights in place; names with a weight_only prefix skip W8A8."""
    import torch

    sources = _source_dtypes(stored_dtype)
    cls = int8_linear_class()
    work = torch.device(work_device)
    keep = torch.device(keep_device)
    stats = {"linears": 0, "dense_linears": 0, "int8_bytes": 0}
    targets = [
        (name, child) for name, child in module.named_modules() if type(child) is torch.nn.Linear
    ]
    spill = None
    if spill_dir is not None:
        sizes = [
            lin.weight.numel() for _, lin in targets if lin.weight.numel() >= _INT8_MIN_ELEMENTS
        ]
        spill = Int8Spill(spill_dir, spill_bytes_for(sizes))
    for name, lin in targets:
        if lin.weight.numel() < _INT8_MIN_ELEMENTS:
            stats["dense_linears"] += 1
            continue
        with torch.no_grad():
            w = lin.weight.detach().to(work, non_blocking = False).float()
            tiled = lin.in_features % rot_group == 0 if rot_group else False
            rot = rot_group if act_int8 and tiled and not name.startswith(weight_only) else 0
            if rot:
                from .diffusion_convrot import quantize_convrot_int8_weight
                q, scale = quantize_convrot_int8_weight(w, rot)
            else:
                scale = w.abs().amax(dim = 1, keepdim = True).clamp_min(1e-12) / 127.0
                q = torch.round(w / scale).clamp_(-127, 127).to(torch.int8)
            bias = None if lin.bias is None else lin.bias.detach().to(keep, compute_dtype)
            new = cls(
                q.to(keep) if spill is None else spill.store(q),
                scale.to(compute_dtype).to(keep),
                bias,
                lin.in_features,
                lin.out_features,
                rot,
            )
            new.act_int8 = bool(act_int8) and (bool(rot) or not rot_group)
            stats["rotated"] = stats.get("rotated", 0) + bool(rot)
            del w, q, scale
        parent_name, _, attr = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, attr, new)
        stats["linears"] += 1
        stats["int8_bytes"] += new.qweight.numel()
        if spill is not None:
            stats["spilled_bytes"] = stats.get("spilled_bytes", 0) + new.qweight.numel()
    with torch.no_grad():
        for sub in module.modules():
            if isinstance(sub, cls):
                continue
            for pname, p in list(sub.named_parameters(recurse = False)):
                if p.dtype in sources and p.dtype != compute_dtype:
                    p.data = p.data.to(keep, compute_dtype)
                elif p.device != keep:
                    p.data = p.data.to(keep)
            for bname, b in list(sub.named_buffers(recurse = False)):
                if b is not None and b.dtype == torch.bfloat16 and b.dtype != compute_dtype:
                    sub._buffers[bname] = b.to(keep, compute_dtype)
    if work.type == "cuda":
        torch.cuda.empty_cache()
    return stats


def _source_dtypes(stored_dtype: Any) -> tuple:
    import torch
    return (torch.bfloat16, torch.float32) if stored_dtype is torch.float32 else (torch.bfloat16,)


def _keep_fp32_patterns(module: Any) -> tuple[str, ...]:
    pats = getattr(module, "_keep_in_fp32_modules", None) or ()
    strict = getattr(module, "_keep_in_fp32_modules_strict", None) or ()
    return tuple(str(p) for p in (*pats, *strict))


def cast_resident_(
    module: Any,
    device: Any,
    compute_dtype: Any,
    stored_dtype: Any = None,
) -> None:
    import torch

    sources = _source_dtypes(stored_dtype)
    dev = torch.device(device)
    keep = _keep_fp32_patterns(module)
    with torch.no_grad():
        for mname, sub in module.named_modules():
            raise_if_load_stopped()
            want = torch.float32 if keep and any(k in mname for k in keep) else compute_dtype
            for pname, p in list(sub.named_parameters(recurse = False)):
                dt = want if p.dtype in sources else p.dtype
                p.data = p.data.to(dev).to(dt)
            for bname, b in list(sub.named_buffers(recurse = False)):
                if b is None:
                    continue
                dt = want if b.dtype == torch.bfloat16 else b.dtype
                sub._buffers[bname] = b.to(dev).to(dt)


def _mapped_cast_hook_class() -> Any:
    """The stock hook's ``module.to(storage)`` would replace the mapping with anonymous copies."""
    import torch
    from diffusers.hooks.layerwise_casting import LayerwiseCastingHook

    class MappedCastHook(LayerwiseCastingHook):
        def initialize_hook(self, module: Any) -> Any:
            return module

        def pre_forward(self, module: Any, *args: Any, **kwargs: Any) -> Any:
            return args, kwargs

        def post_forward(self, module: Any, output: Any) -> Any:
            return output

        def new_forward(self, module: Any, *args: Any, **kwargs: Any) -> Any:
            if (
                type(module) is torch.nn.Embedding
                and module.max_norm is None
                and module.weight.dtype == self.storage_dtype
                and len(args) + len(kwargs) == 1
            ):
                ids = args[0] if args else next(iter(kwargs.values()))
                table = module.weight
                rows = torch.nn.functional.embedding(
                    ids.to(table.device),
                    table,
                    module.padding_idx,
                    None,
                    module.norm_type,
                    module.scale_grad_by_freq,
                    module.sparse,
                )
                return rows.to(self.compute_dtype).to(ids.device)
            stored = [
                (p, p.data)
                for p in module.parameters(recurse = False)
                if p.dtype == self.storage_dtype
            ]
            try:
                for p, data in stored:
                    p.data = data.to(self.compute_dtype, non_blocking = self.non_blocking)
                return self.fn_ref.original_forward(*args, **kwargs)
            finally:
                for p, data in stored:
                    p.data = data

    return MappedCastHook


def _map_kept_linear_(layer: Any) -> None:
    """T5 casts its input to ``wo.weight.dtype``: that read finds float32 while the bf16 weight stays in its file."""
    import torch
    from diffusers.hooks import HookRegistry

    class KeptCastHook(_mapped_cast_hook_class()):
        def new_forward(self, module: Any, x: Any) -> Any:
            if x.dtype is not self.compute_dtype:
                raise RuntimeError(f"a float32 layer of the text encoder was handed {x.dtype}")
            weight = module._parameters["weight"]
            return torch.nn.functional.linear(x, weight.to(x.dtype))

    HookRegistry.check_if_exists_or_initialize(layer).register_hook(
        KeptCastHook(layer.weight.dtype, torch.float32, False), "layerwise_casting"
    )
    layer.__dict__["weight"] = torch.empty(0, dtype = torch.float32)
    layer._unsloth_mmap_streamed = True


_WEIGHT_DTYPE_READ = re.compile(r"\bself\.([\w.\[\]]+)\.weight\.dtype\b")


def _weight_dtype_reads(cls: type) -> set[str]:
    """Child layers whose ``weight.dtype`` this class's own code reads, so before the child's cast hook runs."""
    found: set[str] = set()
    for base in cls.__mro__:
        if base.__module__.partition(".")[0] in ("torch", "builtins"):
            continue
        for fn in vars(base).values():
            fn = inspect.unwrap(fn) if inspect.isfunction(fn) else None
            if fn is None or not {"weight", "dtype"} <= set(fn.__code__.co_names):
                continue
            try:
                source = inspect.getsource(fn)
            except (OSError, TypeError):
                continue
            found.update(
                re.sub(r"\[(\w+)\]", r".\1", p) for p in _WEIGHT_DTYPE_READ.findall(source)
            )
    return found


def prepare_streamed_encoder_(
    module: Any,
    compute_dtype: Any,
    keep_mapping: bool = True,
    stored_dtype: Any = None,
) -> int:
    """The first float parameter's owner converts now: ``module.dtype`` sets the prompt-embedding dtype."""
    import torch
    from diffusers.hooks import HookRegistry, apply_layerwise_casting

    if keep_mapping:
        merge_tied_token_tables(module)
    sources = _source_dtypes(stored_dtype)
    keep = _keep_fp32_patterns(module)
    streamable = (torch.nn.Linear, torch.nn.Embedding)

    def _kept(mname: str) -> bool:
        return bool(keep) and any(k in mname for k in keep)

    def _want(mname: str) -> Any:
        return torch.float32 if _kept(mname) else compute_dtype

    def _convert(
        sub: Any,
        want: Any,
        every: bool = False,
    ) -> None:
        # fp32 buffers (RoPE ``inv_freq``) stay fp32, as in the dense load
        for pname, p in list(sub.named_parameters(recurse = False)):
            if (p.dtype in sources or (every and p.is_floating_point())) and p.dtype != want:
                p.data = p.data.to(want)
        for bname, b in list(sub.named_buffers(recurse = False)):
            if b is not None and b.dtype == torch.bfloat16 and b.dtype != want:
                sub._buffers[bname] = b.to(want)

    hook_cls = _mapped_cast_hook_class() if keep_mapping else None
    floats = [
        (pname.rpartition(".")[0], p)
        for pname, p in module.named_parameters()
        if p.is_floating_point()
    ]
    first_owner = floats[0][0] if floats else None
    host_table = _host_table_owner(module) if keep_mapping and first_owner is not None else None
    table_want = _want(first_owner) if first_owner is not None else None
    if host_table is not None and host_table[0] == first_owner and table_want != torch.bfloat16:
        # module.dtype reads the next float param once the table leaves
        nxt = next(((o, p) for o, p in floats if o != first_owner), None)
        if (
            nxt is not None
            and (_want(nxt[0]) if nxt[1].dtype == torch.bfloat16 else nxt[1].dtype) == table_want
        ):
            first_owner = nxt[0]
        else:
            host_table = None
    else:
        host_table = None
    # Qwen3-VL's ``pos_embed``, Gemma 4's ``input_proj``, Z-Image's timestep Linear: bf16 inputs would meet fp16 weights (#16375)
    reads = {cls: _weight_dtype_reads(cls) for cls in {type(sub) for sub in module.modules()}}
    read_early = {
        f"{mname}.{path}".lstrip(".")
        for mname, sub in module.named_modules()
        for path in reads[type(sub)]
    }
    streamed = 0
    with torch.no_grad():
        for mname, sub in module.named_modules():
            want = _want(mname)
            if (
                keep_mapping
                and type(sub) is torch.nn.Linear
                and _kept(mname)
                and mname != first_owner
                and sub.bias is None
                and sub.weight.dtype == torch.bfloat16
            ):
                streamed += sub.weight.numel() * sub.weight.element_size()
                _map_kept_linear_(sub)
                continue
            # kept-fp32 Linears convert now: T5 casts its input to ``wo.weight.dtype`` before the hook runs
            if (
                type(sub) in streamable
                and not _kept(mname)
                and mname != first_owner
                and mname not in read_early
                and sub.weight.dtype != want
            ):
                storage = sub.weight.dtype
                streamed += sub.weight.numel() * sub.weight.element_size()
                if hook_cls is not None:
                    HookRegistry.check_if_exists_or_initialize(sub).register_hook(
                        hook_cls(storage, want, False), "layerwise_casting"
                    )
                else:
                    apply_layerwise_casting(
                        sub,
                        storage_dtype = storage,
                        compute_dtype = want,
                        skip_modules_pattern = None,
                        skip_modules_classes = None,
                    )
                sub._unsloth_mmap_streamed = True
                continue
            # fp8 files hold these layers in fp8
            _convert(sub, want, every = mname in read_early and type(sub) in streamable)
    if keep_mapping:
        if not _host_token_table_(module) and host_table is not None:
            _convert(host_table[1], _want(host_table[0]))
        _host_resident_first_layer_(module)
    return streamed // _MIB


HOST_TABLE_ATTR = "_unsloth_host_token_table"


def _host_table_owner(module: Any) -> Optional[tuple[str, Any]]:
    import torch

    try:
        emb = module.get_input_embeddings()
    except Exception:  # noqa: BLE001
        return None
    if type(emb) is not torch.nn.Embedding or emb.max_norm is not None:
        return None
    table = emb._parameters.get("weight")
    if table is None or table.device.type != "cpu" or table.dtype != torch.bfloat16:
        return None
    if sum(1 for m in module.modules() for p in m._parameters.values() if p is table) != 1:
        return None
    return next(((n, m) for n, m in module.named_modules() if m is emb), None)


def _host_token_table_(module: Any) -> int:
    import torch

    try:
        emb = module.get_input_embeddings()
    except Exception:  # noqa: BLE001
        return 0
    if (
        type(emb) is not torch.nn.Embedding
        or not getattr(emb, "_unsloth_mmap_streamed", False)
        or emb.max_norm is not None
        or "weight" not in emb._parameters
    ):
        return 0
    table = emb._parameters["weight"]
    if table is None or table.device.type != "cpu":
        return 0
    owners = sum(1 for m in module.modules() for p in m._parameters.values() if p is table)
    if owners != 1:
        return 0  # tied: lm_head would still stream it
    del emb._parameters["weight"]
    emb.__dict__["weight"] = table
    emb.__dict__[HOST_TABLE_ATTR] = True
    return table.numel() * table.element_size() // _MIB


def _host_resident_first_layer_(module: Any) -> int:
    """Host copy of the first decoder layer: every encode starts there, so it must not wait on the file."""
    import torch

    from .diffusion_te_truncate import _find_stack

    try:
        found = _find_stack(module)
    except Exception:  # noqa: BLE001
        found = None
    if not found or not len(found[1]):
        return 0
    copied = 0
    for sub in found[1][0].modules():
        if not getattr(sub, "_unsloth_mmap_streamed", False):
            continue
        for p in sub.parameters(recurse = False):
            if p.device.type == "cpu":
                p.data = p.data.clone(memory_format = torch.contiguous_format)
                copied += p.numel() * p.element_size()
    return copied // _MIB


# Small hosts drop mmapped encoder pages between prompts, so each prompt re-reads the file.
ENCODER_RESIDENT_ENV = "UNSLOTH_DIFFUSION_SMALL_HOST_TE_RESIDENT"
# Host RAM still taken after the route: pinned DiT staging (~2 GB on FLUX.1) + encoder prefetch ring.
_ENCODER_RESIDENT_RUNTIME_MIB = 2560


def _mmap_streamed_tensors(module: Any) -> list:
    out: list = []
    seen: set = set()
    for sub in module.modules():
        if not getattr(sub, "_unsloth_mmap_streamed", False):
            continue
        for kind, items in (
            ("p", sub.named_parameters(recurse = False)),
            ("b", sub.named_buffers(recurse = False)),
        ):
            for name, t in items:
                if t is None or t.device.type != "cpu" or t.numel() == 0:
                    continue
                key = t.untyped_storage().data_ptr()
                if key in seen:
                    continue
                seen.add(key)
                out.append((sub, kind, name, t))
    return out


def streamed_encoder_mib(module: Any) -> int:
    total = sum(int(t.numel()) * int(t.element_size()) for *_x, t in _mmap_streamed_tensors(module))
    return -(-total // _MIB)


def encoder_resident_mode() -> Optional[bool]:
    value = _env(ENCODER_RESIDENT_ENV)
    if value in ("0", "off", "false", "no"):
        return False
    if value in ("1", "on", "true", "yes"):
        return True
    return None


def encoder_resident_keep_mib(
    host_total_mib: Optional[int], runtime_mib: int = _ENCODER_RESIDENT_RUNTIME_MIB
) -> int:
    return host_reserve_mib(host_total_mib) + int(runtime_mib)


def encoder_resident_share_mib(
    streamed_mib: int,
    *,
    host_total_mib: Optional[int],
    host_available_mib: Optional[int],
    host_commit_mib: Optional[int] = None,
    min_share_mib: int = 0,
    runtime_mib: int = _ENCODER_RESIDENT_RUNTIME_MIB,
) -> tuple[int, str]:
    if streamed_mib <= 0:
        return 0, "no memory-mapped encoder weights"
    if host_available_mib is None:
        return 0, "host RAM unreadable"
    keep = encoder_resident_keep_mib(host_total_mib, runtime_mib)
    room = int(host_available_mib) - keep
    if host_commit_mib is not None:
        room = min(room, int(host_commit_mib) - keep)
    share = max(0, min(int(streamed_mib), room))
    if share <= 0 or share < int(min_share_mib):
        return (
            0,
            f"{host_available_mib} MiB available host RAM leaves {max(0, room)} MiB above the "
            f"{keep} MiB the load keeps",
        )
    return (
        share,
        f"{share} of {streamed_mib} MiB leaves {int(host_available_mib) - share} MiB of "
        f"{host_available_mib} MiB available host RAM (keeps {keep} MiB)",
    )


def decide_encoder_resident(
    streamed_mib: int,
    *,
    host_total_mib: Optional[int],
    host_available_mib: Optional[int],
    host_commit_mib: Optional[int] = None,
    int8_spill: bool = False,
) -> tuple[bool, str]:
    """``host_available_mib`` is read after placement, so already excludes the int8 DiT."""
    mode = encoder_resident_mode()
    if streamed_mib <= 0:
        return False, "no memory-mapped encoder weights"
    if mode is False:
        return False, f"{ENCODER_RESIDENT_ENV}=0"
    if mode is True:
        return True, f"{ENCODER_RESIDENT_ENV}=1"
    if int8_spill:
        return False, "the int8 denoiser already spills to disk"
    if host_available_mib is None:
        return False, "host RAM unreadable"
    keep = encoder_resident_keep_mib(host_total_mib)
    left = int(host_available_mib) - int(streamed_mib)
    if left < keep:
        return (
            False,
            f"{streamed_mib} MiB would leave {left} MiB of {host_available_mib} MiB available host RAM, "
            f"under the {keep} MiB the load keeps",
        )
    if host_commit_mib is not None and int(host_commit_mib) - int(streamed_mib) < keep:
        return (
            False,
            f"{streamed_mib} MiB would leave {int(host_commit_mib) - int(streamed_mib)} MiB of commit headroom, "
            f"under the {keep} MiB the load keeps",
        )
    return (
        True,
        f"{streamed_mib} MiB leaves {left} MiB of {host_available_mib} MiB available host RAM",
    )


def materialize_streamed_encoder_(module: Any, cancel_check: Any = None) -> int:
    """Must run before group offload records the host tensors. Returns MiB copied."""
    import torch

    copied = 0
    with torch.no_grad():
        for sub, kind, name, t in _mmap_streamed_tensors(module):
            fresh = torch.empty_like(t, memory_format = torch.contiguous_format)
            fresh.copy_(t)
            if kind == "p":
                # not getattr: a float32 layer kept in its file shows a float32 stand-in there
                sub._parameters[name].data = fresh
            else:
                sub._buffers[name] = fresh
            copied += int(t.numel()) * int(t.element_size())
            if cancel_check is not None:
                cancel_check()
    return -(-copied // _MIB)


def mark(pipe: Any, info: dict) -> None:
    try:
        setattr(pipe, SMALL_HOST_ATTR, dict(info))
    except Exception:  # noqa: BLE001
        pass


def engaged_on(pipe: Any) -> Optional[dict]:
    return getattr(pipe, SMALL_HOST_ATTR, None)


MAPPED_DENOISER_PREFIX = "memory-mapped"


def mapped_denoiser(pipe: Any) -> bool:
    info = engaged_on(pipe) or {}
    return any(
        name in INT8_DENOISER_NAMES and str(value).startswith(MAPPED_DENOISER_PREFIX)
        for name, value in (info.get("components") or {}).items()
    )


ENCODER_PREFETCH_ENV = "UNSLOTH_DIFFUSION_SMALL_HOST_PREFETCH"
ENCODER_PREFETCH_ATTR = "_unsloth_encoder_prefetch"
_STAGE_SLOT_BYTES = 32 * _MIB
_STAGE_SLOTS = 4
_PREFETCH_MAX_BYTES = 384 * _MIB
_PREFETCH_MIN_BYTES = 128 * _MIB


def encoder_prefetch_disabled() -> bool:
    return _env(ENCODER_PREFETCH_ENV) in ("0", "off", "false", "no")


def _group_tensors(group: Any) -> list:
    out: list = []
    seen: set[int] = set()
    cpu = getattr(group, "cpu_param_dict", None) or {}
    for t in (
        [p for m in group.modules for p in m.parameters()]
        + [b for m in group.modules for b in m.buffers()]
        + list(getattr(group, "parameters", None) or [])
        + list(getattr(group, "buffers", None) or [])
    ):
        if id(t) in seen:
            continue
        seen.add(id(t))
        out.append((t, cpu.get(t, t)))
    return out


def _prefetch_budget_bytes(device: Any) -> int:
    try:
        import torch

        from .diffusion_memory import cuda_mem_get_info, user_budget_reserve_bytes

        free, total = cuda_mem_get_info(device)
        reserve = user_budget_reserve_bytes(device, total)
        free = max(0, int(free) - reserve)
        if reserve > 0 and free < _PREFETCH_MIN_BYTES:
            return 0
        return max(_PREFETCH_MIN_BYTES, min(_PREFETCH_MAX_BYTES, free // 8))
    except Exception:  # noqa: BLE001
        return _PREFETCH_MIN_BYTES


def _prefetch_budget_lowered(device: Any) -> bool:
    try:
        import torch

        from .diffusion_memory import user_budget_reserve_bytes

        _free, total = torch.cuda.mem_get_info(device)
        return user_budget_reserve_bytes(device, total) > 0
    except Exception:  # noqa: BLE001
        return False


class _EncoderPrefetcher:
    """Copies offload groups ahead on a worker thread, in the previous forward's order."""

    def __init__(self, module: Any, groups: list, device: Any):
        import threading

        import torch

        self.module = module
        self.groups = groups
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self.stream = None
        self.compute = None
        self.order: list = []  # group ids in the last forward's onload order
        self.seen: list = []
        self.active = False
        self.cond = threading.Condition()
        self.ready: dict = {}  # id(group) -> (device tensors, event)
        self.inflight = 0
        self.budget = _PREFETCH_MIN_BYTES
        self.strict = False  # lowered Budget: an ahead group must fit the window, else it copies synchronously
        self.skipped: dict = {}
        self.pos = 0
        self.stop = False
        self.worker = None
        self.error: Optional[BaseException] = None
        self.stage: list = []
        self.stage_events: list = []
        self.slot = 0
        # The worker and a synchronous onload copy share the staging ring.
        self.copy_lock = threading.Lock()
        self.stats = {"prefetched": 0, "sync": 0, "passes": 0}
        self.by_id = {id(g): g for g in groups}

    def _side_stream(self) -> Any:
        import torch
        if self.stream is None:
            self.stream = torch.cuda.Stream(device = self.device)
        return self.stream

    def _ensure_stage(self) -> None:
        import torch
        if not self.stage:
            # inference_mode is thread-local: the worker cannot write the forward thread's inference tensors.
            with torch.inference_mode(False):
                self.stage = [
                    torch.empty(_STAGE_SLOT_BYTES, dtype = torch.uint8, pin_memory = True)
                    for _ in range(_STAGE_SLOTS)
                ]
            self.stage_events = [None] * _STAGE_SLOTS

    def _copy_group(self, group: Any) -> tuple:
        # Held through the slot event so the other thread cannot reuse a slot early.
        with self.copy_lock:
            return self._copy_group_locked(group)

    def _copy_group_locked(self, group: Any) -> tuple:
        import torch

        self._ensure_stage()
        stream = self._side_stream()
        compute = self.compute or torch.cuda.current_stream(self.device)
        moved: list = []
        nbytes = 0
        with torch.cuda.stream(stream):
            for _t, src in _group_tensors(group):
                n = int(src.numel()) * int(src.element_size())
                if src.device.type != "cpu" or n == 0 or not src.is_contiguous() or src.is_pinned():
                    with torch.cuda.stream(compute):
                        moved.append(
                            src.to(
                                self.device,
                                non_blocking = src.device.type != "cpu" or src.is_pinned(),
                            )
                        )
                    continue
                nbytes += n
                # Copy waits on the compute stream so it covers the last user of a freed block.
                with torch.cuda.stream(compute):
                    dst = torch.empty(src.shape, dtype = src.dtype, device = self.device)
                    queued = torch.cuda.Event()
                    queued.record(compute)
                stream.wait_event(queued)
                sb = src.reshape(-1).view(torch.uint8)
                db = dst.reshape(-1).view(torch.uint8)
                off = 0
                while off < n:
                    k = min(_STAGE_SLOT_BYTES, n - off)
                    i = self.slot
                    self.slot = (i + 1) % _STAGE_SLOTS
                    ev = self.stage_events[i]
                    if ev is not None:
                        ev.synchronize()
                    buf = self.stage[i][:k]
                    buf.copy_(sb[off : off + k])
                    db[off : off + k].copy_(buf, non_blocking = True)
                    ev = torch.cuda.Event()
                    ev.record(stream)
                    self.stage_events[i] = ev
                    off += k
                # A dropped entry (halt, exception) frees dst before the copy lands.
                dst.record_stream(stream)
                moved.append(dst)
            done = torch.cuda.Event()
            done.record(stream)
        return moved, done, nbytes

    def _group_bytes(self, group: Any) -> int:
        n = 0
        for _t, src in _group_tensors(group):
            if src.device.type == "cpu" and src.is_contiguous() and not src.is_pinned():
                n += int(src.numel()) * int(src.element_size())
        return n

    def _attach(self, group: Any, moved: list, done: Any) -> None:
        import torch

        cur = torch.cuda.current_stream(self.device)
        cur.wait_event(done)
        if getattr(group, "stream", None) is not None:
            # diffusers fences its own-stream prefetch only in the next group's onload_, which this replaces.
            cur.wait_stream(group.stream)
        for (t, _src), dev in zip(_group_tensors(group), moved):
            t.data = dev
            dev.record_stream(cur)

    def _run(self, order: list) -> None:
        import torch
        try:
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)
            for gid in order:
                group = self.by_id.get(gid)
                need = self._group_bytes(group) if self.strict and group is not None else 0
                with self.cond:
                    if need > self.budget:
                        self.skipped[gid] = self.skipped.get(gid, 0) + 1
                        self.cond.notify_all()
                        continue
                    # A group the forward onloads twice waits for its first copy to be taken.
                    while not self.stop and (
                        (
                            self.inflight + need > self.budget
                            if self.strict
                            else self.inflight > 0 and self.inflight >= self.budget
                        )
                        or gid in self.ready
                    ):
                        self.cond.wait(0.05)
                    if self.stop:
                        return
                if group is None:
                    continue
                moved, done, n = self._copy_group(group)
                with self.cond:
                    if self.stop:
                        return
                    self.ready[gid] = (moved, done, n)
                    self.inflight += n
                    self.cond.notify_all()
        except BaseException as exc:  # noqa: BLE001 - every group falls back to a synchronous copy
            with self.cond:
                self.error = exc
                self.cond.notify_all()

    def _halt(self) -> None:
        with self.cond:
            self.stop = True
            self.cond.notify_all()
        if self.worker is not None:
            self.worker.join()
        self.worker = None
        with self.cond:
            self.ready.clear()
            self.skipped.clear()
            self.inflight = 0

    def begin(self) -> None:
        import threading

        import torch

        self._halt()
        self.stop = False
        self.error = None
        self.seen = []
        self.pos = 0
        self.active = True
        self.stats["passes"] += 1
        self.compute = (
            torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        )
        if not self.order:
            return  # first forward: synchronous copies, and it records the order
        self.budget = _prefetch_budget_bytes(self.device)
        if self.budget <= 0:
            return
        self.strict = _prefetch_budget_lowered(self.device)
        self._order_after_compute()
        self.worker = threading.Thread(
            target = self._run, args = (list(self.order),), daemon = True, name = "unsloth-encoder-prefetch"
        )
        self.worker.start()

    def _order_after_compute(self) -> None:
        """The worker's copies must not overtake work the compute stream already queued."""
        import torch
        self._side_stream().wait_stream(torch.cuda.current_stream(self.device))

    def end(self, aborted: bool = False) -> None:
        """``aborted``: the encode raised, so the layers it reached are no prefetch order."""
        if not self.active:
            return
        self.active = False
        self._halt()
        if self.seen and not aborted:
            self.order = list(self.seen)

    def onload(self, group: Any) -> None:
        gid = id(group)
        if self.active:
            self.seen.append(gid)
        entry = None
        if self.worker is not None:
            expected = self.order[self.pos] if self.pos < len(self.order) else None
            if expected == gid:
                self.pos += 1
                with self.cond:
                    while (
                        gid not in self.ready
                        and not self.skipped.get(gid)
                        and self.error is None
                        and self.worker.is_alive()
                    ):
                        self.cond.wait(0.05)
                    entry = self.ready.pop(gid, None)
                    if entry is None and self.skipped.get(gid):
                        self.skipped[gid] -= 1
                    if entry is not None:
                        self.inflight -= entry[2]
                        self.cond.notify_all()
            else:
                self._halt()
        if entry is None:
            moved, done, _n = self._copy_group(group)
            self.stats["sync"] += 1
        else:
            moved, done, _n = entry
            self.stats["prefetched"] += 1
        self._attach(group, moved, done)


def install_encoder_prefetch(
    module: Any,
    device: Any,
    logger: Any = None,
) -> int:
    if encoder_prefetch_disabled():
        return 0
    try:
        import torch

        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            return 0
        from .diffusion_memory import GROUP_OFFLOAD_PIN_ENV, _offload_groups
        from .diffusion_offload_prefetch import forward_raised

        if _env(GROUP_OFFLOAD_PIN_ENV) in ("0", "off", "false", "no"):
            return 0  # the ring is pinned memory: the user's "pin nothing" override wins
        from .host_pinning import host_pinning_allowed

        if not host_pinning_allowed(device):
            return 0  # integrated GPU: pinned memory only takes RAM from the GPU

        groups = [
            g
            for g in _offload_groups(module)
            if not getattr(g, "_unsloth_resident", False)
            and getattr(g, "stream", None) is not None
            and not getattr(g, "offload_to_disk_path", None)
        ]
        if not groups:
            return 0
        pf = _EncoderPrefetcher(module, groups, device)
        pf._ensure_stage()  # a pinned allocation failing here keeps diffusers' onload, not a failed render
        disable = getattr(getattr(torch, "compiler", None), "disable", None)
        for group in groups:

            def onload_(
                *_a: Any,
                _g: Any = group,
                **_k: Any,
            ) -> None:
                pf.onload(_g)

            group.onload_ = disable(onload_) if callable(disable) else onload_
        module.register_forward_pre_hook(lambda *_a, **_k: pf.begin())
        module.register_forward_hook(
            lambda _m, _a, out: pf.end(aborted = forward_raised(out)), always_call = True
        )
        setattr(module, ENCODER_PREFETCH_ATTR, pf)
        if logger is not None:
            logger.info(
                "diffusion.small_host: %s streams %d offload groups through a prefetching copy",
                type(module).__name__,
                len(groups),
            )
        return len(groups)
    except Exception as exc:  # noqa: BLE001 - keep diffusers' own onload
        if logger is not None:
            logger.warning("diffusion.small_host: encoder prefetch unavailable (%s)", exc)
        return 0
