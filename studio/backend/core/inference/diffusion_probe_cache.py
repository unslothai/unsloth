# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cross-process cache of quant probe verdicts, keyed by torch/CUDA/driver/card; mismatch is a miss."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

_ENV = "UNSLOTH_DIFFUSION_PROBE_CACHE"
_FILE_NAME = "diffusion_quant_probe.json"
_FORMAT = 1
_MAX_ENTRIES = 32
# Env prefixes that can change a verdict.
_ENV_PREFIXES = (
    "UNSLOTH_DIFFUSION_",
    "UNSLOTH_NVFP4",
    "UNSLOTH_INT8",
    "UNSLOTH_NATIVE_INT8",
    "TORCHAO",
    "TORCHINDUCTOR_",
)
# ROCm switches that change which kernels a probe sees: the gfx target torch reports, AOTriton's experimental SDPA
# kernels and Studio's fused-SDPA opt-in; Windows PAL copy switches (a user override returns stale D2H bytes, so a
# verdict taken under it must not outlive it); interpreted Triton (a CPU-interpreted pass proves nothing on the GPU).
# ROCm fingerprints only: Studio sets the AOTriton one on every platform.
_ROCM_ENV_PREFIXES = (
    "HSA_OVERRIDE_GFX_VERSION",
    "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL",
    "UNSLOTH_ALLOW_ROCM_",
    "PAL_DISABLE_SDMA",
    "AMD_SERIALIZE_COPY",
    "TRITON_INTERPRET",
)
_ENV_IGNORED = frozenset(
    {
        _ENV,
        "UNSLOTH_DIFFUSION_COMPILE_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        # Compile-pool lifetime only; never changes a verdict.
        "TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL",
    }
)
# Any edit to these invalidates every entry.
_PROBE_SOURCES = (
    "diffusion_transformer_quant.py",
    "diffusion_torchao_patches.py",
    "diffusion_native_quant.py",
    # The fp8 probe passes or fails on the unit-scale fallback this installs (no row-wise kernel on Windows builds).
    "diffusion_fp8_unit_scale.py",
)

_LOCK = threading.Lock()
_SOURCE_DIGEST: Optional[str] = None
_DRIVER: list = []  # [identity or None], read once per process


def enabled() -> bool:
    raw = (os.environ.get(_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _cache_file() -> Optional[Path]:
    try:
        from utils.paths.storage_roots import cache_root
    except ImportError:
        return None
    try:
        return Path(cache_root()) / _FILE_NAME
    except Exception:  # noqa: BLE001 - no resolvable root is a miss
        return None


def has_file() -> bool:
    """A verdict file exists (stdlib only, no key check): a later start that will most likely read its table."""
    path = _cache_file() if enabled() else None
    try:
        return path is not None and path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _source_digest() -> str:
    global _SOURCE_DIGEST
    if _SOURCE_DIGEST is None:
        h = hashlib.sha256()
        here = Path(__file__).resolve().parent
        for name in _PROBE_SOURCES:
            try:
                h.update(name.encode())
                h.update((here / name).read_bytes())
            except OSError:
                h.update(b"<missing>")
        _SOURCE_DIGEST = h.hexdigest()
    return _SOURCE_DIGEST


_LOOSE = ""  # the code of a file outside its definitions, such as kernels below ``if triton is not None:``


def _without_docstrings(node: ast.AST) -> ast.AST:
    for x in ast.walk(node):
        if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = x.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                x.body = x.body[1:] or [ast.Pass()]
    return node


@lru_cache(maxsize = None)
def _definitions(file: str) -> dict:
    """name -> (digest, names it uses, names it may use of another file) for a file's top level, blind to
    comments, docstrings and line numbers."""
    found: dict = {}

    def add(name: str, code: str, node: ast.AST) -> None:
        digest, own, other = found.get(name) or ("", frozenset(), frozenset())
        names, attributes = set(), set()
        for x in ast.walk(node):
            if isinstance(x, ast.Name):
                names.add(x.id)
            elif isinstance(x, ast.Attribute):
                attributes.add(x.attr)
            elif isinstance(x, ast.ImportFrom):
                attributes.update(alias.name for alias in x.names)
        digest = hashlib.sha256(f"{digest}{code}".encode()).hexdigest()
        found[name] = (digest, own | names, other | attributes)

    source = (Path(__file__).resolve().parent / file).read_text(encoding = "utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            origin = f"{node.level} {node.module}" if isinstance(node, ast.ImportFrom) else ""
            for a in node.names:  # one by one: a new name beside it changes nothing for the others
                one = ast.ImportFrom(node.module, [a], node.level) if origin else ast.Import([a])
                add((a.asname or a.name).split(".")[0], f"{origin} {a.name} {a.asname}", one)
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        node = _without_docstrings(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = {node.name}
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {x.id for t in targets for x in ast.walk(t) if isinstance(x, ast.Name)}
        else:
            names = {_LOOSE}
        code = ast.dump(node)
        for name in names:
            add(name, code, node)
    return found


def reached_code(files: tuple, roots: dict) -> dict:
    """{(file, name): digest} of what ``roots`` ({file: names}) use inside ``files``, followed too far rather
    than too little. Raises if a file cannot be read or a root is gone."""
    tables = {file: _definitions(file) for file in files}
    todo = [(file, name) for file, names in roots.items() for name in names]
    for file, name in todo:
        if name not in tables[file]:
            raise KeyError(f"{file}: {name}")
    seen: dict = {}
    while todo:
        file, name = at = todo.pop()
        if at in seen or name not in tables[file]:
            continue
        seen[at], own, other = tables[file][name]
        todo.append((file, _LOOSE))
        todo.extend((file, n) for n in own)
        todo.extend((f, n) for f in files if f != file for n in other)
    return seen


def code_digest(files: tuple, roots: dict) -> str:
    found = sorted(reached_code(files, roots).items())
    return hashlib.sha256(json.dumps(found).encode()).hexdigest()


def _version(module: str) -> Optional[str]:
    try:
        from importlib.metadata import version
        return version(module)
    except Exception:  # noqa: BLE001
        return None


# Distributions that install the ``triton`` module: Windows, ROCm and XPU wheels (current names and the older
# pytorch-triton-* ones) are not named ``triton``, and kernels are chosen by the Triton version (the INT8 attention
# rotation on 3.3), so verdicts must key on it there too.
_TRITON_DISTS = (
    "triton",
    "triton-windows",
    "triton-rocm",
    "triton-xpu",
    "pytorch-triton-rocm",
    "pytorch-triton",
    "pytorch-triton-xpu",
)


def _triton_version() -> Optional[str]:
    for dist in _TRITON_DISTS:
        found = _version(dist)
        if found is not None:
            return found if dist == "triton" else f"{dist}=={found}"
    return None


def _ordinal(card: str) -> Optional[int]:
    if card == "cuda":
        return None
    if card.startswith("cuda:"):
        try:
            return int(card.split(":", 1)[1])
        except ValueError:
            return None
    return None


def _nvidia_driver() -> Optional[str]:
    """Driver build (no CUDA context): kernel module version (Linux), else user-mode driver
    library's name, size, mtime (WSL/Windows), plus the supported CUDA version; None if unknown."""
    import ctypes

    parts = []
    try:
        lib = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        version = ctypes.c_int(0)
        if lib.cuDriverGetVersion(ctypes.byref(version)) == 0 and version.value > 0:
            parts.append(f"cuda{version.value}")
    except Exception:  # noqa: BLE001
        pass
    build = None
    try:
        with open("/proc/driver/nvidia/version", encoding = "utf-8", errors = "replace") as f:
            line = f.readline()
        match = re.search(r"\s(\d+\.\d+(?:\.\d+)*)\s", line)
        build = f"nvrm{match.group(1)}" if match else None
    except OSError:
        pass
    if build is None:
        paths = []
        if os.name == "nt":
            paths.append(
                os.path.join(
                    os.environ.get("SystemRoot") or r"C:\Windows", "System32", "nvcuda.dll"
                )
            )
        else:
            try:
                with open("/proc/self/maps", encoding = "utf-8", errors = "replace") as f:
                    paths = sorted({ln.split()[-1] for ln in f if "/libcuda.so" in ln})
            except OSError:
                pass
        for path in paths:
            try:
                info = os.stat(path)
                build = (
                    f"{os.path.basename(os.path.realpath(path))}:{info.st_size}:{info.st_mtime_ns}"
                )
                break
            except OSError:
                continue
    if build is None:
        return None
    return ",".join(parts + [build])


def _rocm_driver() -> Optional[str]:
    from .diffusion_attention import _rocm_driver_version
    found = _rocm_driver_version()
    return None if not found or found.endswith(":?") else found


def _is_rocm(torch: Any, hip: Any) -> bool:
    """ROCm build, AMD SDK / Radeon wheels included: they leave ``torch.version.hip`` unset."""
    if hip:
        return True
    try:
        from .rocm_bf16 import is_rocm_torch
        return bool(is_rocm_torch(torch))
    except Exception:  # noqa: BLE001
        return False


_ROCM_DIST_PREFIXES = ("rocm", "amd-torch-device", "amd_torch_device")
_ROCM_DISTS: list = []  # [sorted "name==version" list], read once per process


def _rocm_distributions() -> list[str]:
    """Installed ROCm SDK / AMD per-arch device packages: ``unsloth studio update`` can repair them under the same
    torch version, and a verdict taken on a broken set must not outlive the repair."""
    if not _ROCM_DISTS:
        found: set = set()
        try:
            from importlib.metadata import distributions
            dists = list(distributions())
        except Exception:  # noqa: BLE001 - unreadable metadata keys as an empty set
            dists = []
        for dist in dists:
            try:  # one broken .dist-info must not truncate the list
                meta = dist.metadata
                name = str((meta.get("Name") if meta is not None else None) or "").strip().lower()
                if name.startswith(_ROCM_DIST_PREFIXES):
                    found.add(f"{name}=={dist.version}")
            except Exception:  # noqa: BLE001
                continue
        _ROCM_DISTS.append(sorted(found))
    return _ROCM_DISTS[0]


def _driver_identity(hip: bool) -> Optional[str]:
    """The GPU driver this process runs on, read once per process; None when it cannot be read, so a verdict that a
    driver update could change is never adopted on an unknown driver."""
    if not _DRIVER:
        try:
            found = _rocm_driver() if hip else _nvidia_driver()
        except Exception:  # noqa: BLE001
            found = None
        _DRIVER.append(found)
    return _DRIVER[0]


_MPS_IDENTITY: list = []  # [identity or None], read once per process


def _mac_read(argv: list, timeout: float = 5.0) -> str:
    import subprocess
    try:
        out = subprocess.run(
            argv,
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = timeout,
        )
        return (out.stdout or "").strip() if out.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


def _mac_gpu_cores() -> Optional[int]:
    found = re.search(
        r'"gpu-core-count"\s*=\s*(\d+)', _mac_read(["ioreg", "-rc", "AGXAccelerator", "-d", "1"])
    )
    if found is None:
        found = re.search(
            r'"sppci_cores"\s*:\s*"?(\d+)',
            _mac_read(["system_profiler", "SPDisplaysDataType", "-json"], timeout = 20.0),
        )
    cores = int(found.group(1)) if found else 0
    return cores if cores > 0 else None


def _read_mps_identity() -> Optional[dict[str, Any]]:
    import platform
    import sys

    if sys.platform != "darwin":
        return None
    chip = _mac_read(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        memory = int(_mac_read(["sysctl", "-n", "hw.memsize"]) or 0)
    except ValueError:
        memory = 0
    cores = _mac_gpu_cores()
    macos = platform.mac_ver()[0]
    build = _mac_read(["sysctl", "-n", "kern.osversion"])
    if not chip.startswith("Apple") or memory <= 0 or cores is None or not macos or not build:
        return None
    return {
        "chip": chip,
        "gpu_cores": cores,
        "memory_bytes": memory,
        "macos": macos,
        "macos_build": build,
    }


def mps_identity() -> Optional[dict[str, Any]]:
    """Chip, GPU cores, unified memory and macOS build, read once without Metal; None if any field is unreadable."""
    if not _MPS_IDENTITY:
        try:
            found = _read_mps_identity()
        except Exception:  # noqa: BLE001
            found = None
        _MPS_IDENTITY.append(found)
    return _MPS_IDENTITY[0]


def mps_label(identity: Optional[dict[str, Any]] = None) -> Optional[str]:
    found = identity if identity is not None else mps_identity()
    if not found:
        return None
    gib = int(round(int(found["memory_bytes"]) / (1 << 30)))
    return f"{found['chip']}, {int(found['gpu_cores'])}-core GPU, {gib} GB"


def _env_switches(rocm: bool = False) -> dict[str, str]:
    prefixes = _ENV_PREFIXES + _ROCM_ENV_PREFIXES if rocm else _ENV_PREFIXES
    return {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(prefixes) and k not in _ENV_IGNORED
    }


# Each picks the attention kernel an MPS race measured.
_MPS_ENV = (
    "PYTORCH_MPS_DISABLE_PREFILL_ATTENTION",
    "UNSLOTH_MPS_ATTENTION_GUARD",
    "UNSLOTH_MPS_MATMUL_ATTENTION",
)


def _mps_fingerprint() -> Optional[dict[str, Any]]:
    try:
        import torch

        if not torch.backends.mps.is_available():
            return None
        found = mps_identity()
        if found is None:  # an unidentified Mac: never persisted
            return None
        return {
            "format": _FORMAT,
            "backend": "mps",
            "torch": str(torch.__version__),
            "torchao": _version("torchao"),
            # The Metal driver is part of macOS: a macOS update is a driver update.
            "driver": f"macos{found['macos']}({found['macos_build']})",
            "gpu_name": found["chip"],
            "gpu_cores": int(found["gpu_cores"]),
            "memory_bytes": int(found["memory_bytes"]),
            "probe_source": _source_digest(),
            "env": dict(
                sorted(
                    {
                        **_env_switches(),
                        **{k: os.environ[k] for k in _MPS_ENV if k in os.environ},
                    }.items()
                )
            ),
        }
    except Exception:  # noqa: BLE001 - unidentifiable: never persisted
        return None


def fingerprint(card: str) -> Optional[dict[str, Any]]:
    """Everything a verdict for ``card`` depends on, or None. Creates no CUDA context."""
    if str(card) in ("mps", "mps:0"):
        return _mps_fingerprint()
    if not str(card).startswith("cuda"):
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        ordinal = _ordinal(str(card))
        index = torch.cuda.current_device() if ordinal is None else ordinal
        props = torch.cuda.get_device_properties(index)
        uuid = str(getattr(props, "uuid", "") or "")
        if not uuid:
            return None
        hip = getattr(torch.version, "hip", None)
        rocm = _is_rocm(torch, hip)
        driver = _driver_identity(rocm)
        if driver is None:  # a driver change could not be seen: never persisted
            return None
        env = _env_switches(rocm)
        fp = {
            "format": _FORMAT,
            "torch": str(torch.__version__),
            "torch_cuda": str(torch.version.cuda),
            "hip": str(hip),
            "torchao": _version("torchao"),
            "triton": _triton_version(),
            "driver": driver,
            "gpu_name": str(props.name),
            "gpu_uuid": uuid,
            "capability": f"{props.major}.{props.minor}",
            "probe_source": _source_digest(),
            "env": env,
        }
        if rocm:  # NVIDIA fingerprints stay byte-identical
            fp["rocm_packages"] = _rocm_distributions()
            from utils.rocm_blas_env import protect_torch_matmuls

            matmuls = protect_torch_matmuls(torch)
            if matmuls in ("tables", "rocblas"):
                # A check compares with a 16-bit matmul. What the kernels before these found is checked again, once.
                fp["matmuls"] = matmuls
        return fp
    except Exception:  # noqa: BLE001 - unidentifiable card: never persisted
        return None


def _key(fp: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(fp, sort_keys = True).encode()).hexdigest()[:32]


def _read_all(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding = "utf-8"))
    except Exception:  # noqa: BLE001 - absent / torn / unreadable reads as empty
        return {}
    return data if isinstance(data, dict) else {}


def load(card: str) -> Optional[dict[str, bool]]:
    """The persisted verdict table for ``card`` in this exact environment, or None."""
    if not enabled():
        return None
    path = _cache_file()
    fp = fingerprint(card)
    if path is None or fp is None:
        return None
    entry = _read_all(path).get(_key(fp))
    if not isinstance(entry, dict) or entry.get("fingerprint") != fp:
        return None
    verdicts = entry.get("verdicts")
    if not isinstance(verdicts, dict):
        return None
    table = {str(k): v for k, v in verdicts.items() if isinstance(v, bool)}
    return table or None


def store(card: str, table: dict[str, Any]) -> bool:
    """Persist the definite (bool) verdicts of a clean child table. Best-effort; returns whether it was written."""
    if not enabled() or not isinstance(table, dict):
        return False
    verdicts = {str(k): v for k, v in table.items() if isinstance(v, bool)}
    # No scheme passed: a busy / unavailable device fails every scheme alike, so nothing durable was learned.
    if not any(verdicts.values()):
        return False
    path = _cache_file()
    fp = fingerprint(card)
    if path is None or fp is None:
        return False
    with _LOCK:
        try:
            data = _read_all(path)
            data[_key(fp)] = {"fingerprint": fp, "verdicts": verdicts, "t": time.time()}
            if len(data) > _MAX_ENTRIES:
                oldest = sorted(
                    data,
                    key = lambda k: (data[k] or {}).get("t", 0) if isinstance(data[k], dict) else 0,
                )
                for k in oldest[: len(data) - _MAX_ENTRIES]:
                    data.pop(k, None)
            path.parent.mkdir(parents = True, exist_ok = True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(data, sort_keys = True), encoding = "utf-8")
            os.replace(tmp, path)
            return True
        except Exception:  # noqa: BLE001 - a cache write never fails a load
            try:
                tmp.unlink()  # type: ignore[possibly-undefined]
            except Exception:  # noqa: BLE001
                pass
            return False


class Namespace:
    """Per-card decisions in ``diffusion_<name>.json``, keyed by the probe fingerprint plus a digest of ``sources``,
    or, with ``roots``, of the part of them that these names reach (``code_digest``). Unreadable files read as empty;
    writes never raise."""

    def __init__(
        self,
        name: str,
        sources: tuple,
        max_cards: int = _MAX_ENTRIES,
        extra: Optional[Any] = None,
        quant_sources: bool = True,
        roots: Optional[dict] = None,
    ) -> None:
        self.name = str(name)
        self.roots = roots
        # False: the check runs none of _PROBE_SOURCES, so an update that edits only those keeps its result.
        self.quant_sources = bool(quant_sources)
        self.sources = tuple(sources)
        self.max_cards = int(max_cards)
        self.extra = extra  # () -> dict of extra key components
        self._digest: Optional[str] = None
        self._tables: dict = {}  # (file, card) -> (slot key, fingerprint, table)

    def _source_digest(self) -> Optional[str]:
        if self._digest is None and self.roots:
            try:
                self._digest = code_digest(self.sources, self.roots)
            except Exception:  # noqa: BLE001 - whole files then, which only repeats a check more often
                pass
        if self._digest is None:
            h = hashlib.sha256()
            here = Path(__file__).resolve().parent
            for name in self.sources:
                try:
                    h.update(name.encode())
                    h.update((here / name).read_bytes())
                except OSError:
                    if self.roots:
                        return None  # an update could not be seen: nothing is stored
                    h.update(b"<missing>")
            self._digest = h.hexdigest()
        return self._digest

    def _path(self) -> Optional[Path]:
        path = _cache_file()
        return None if path is None else path.with_name(f"diffusion_{self.name}.json")

    def _slot(self, card: str) -> Optional[tuple]:
        if not enabled():
            return None
        path = self._path()
        if path is None:
            return None
        found = self._tables.get((str(path), card))
        if found is not None:
            return found
        fp = fingerprint(card)
        if fp is None:
            return None
        source = self._source_digest()
        if source is None:
            return None
        fp = dict(fp, namespace = self.name, source = source)
        if not self.quant_sources:
            fp.pop("probe_source", None)
        if self.extra is not None:
            try:
                more = self.extra()
            except Exception:  # noqa: BLE001
                return None
            if not isinstance(more, dict):
                return None
            fp["extra"] = json.loads(json.dumps(more, sort_keys = True, default = str))
        key = _key(fp)
        entry = _read_all(path).get(key)
        table = (
            dict(entry.get("decisions") or {})
            if isinstance(entry, dict) and entry.get("fingerprint") == fp
            else {}
        )
        found = self._tables[(str(path), card)] = (key, fp, table)
        return found

    def get(self, card: str, key: str) -> Any:
        slot = self._slot(card)
        return None if slot is None else slot[2].get(str(key))

    def put(self, card: str, key: str, value: Any) -> bool:
        slot = self._slot(card)
        if slot is None:
            return False
        slot_key, fp, table = slot
        table[str(key)] = value
        path = self._path()
        if path is None:
            return False
        tmp: Optional[Path] = None
        with _LOCK:
            try:
                data = _read_all(path)
                entry = data.get(slot_key)
                merged = (
                    dict(entry.get("decisions") or {})
                    if isinstance(entry, dict) and entry.get("fingerprint") == fp
                    else {}
                )
                merged.update(table)
                data[slot_key] = {"fingerprint": fp, "decisions": merged, "t": time.time()}
                if len(data) > self.max_cards:
                    oldest = sorted(
                        data,
                        key = lambda k: (data[k] or {}).get("t", 0)
                        if isinstance(data[k], dict)
                        else 0,
                    )
                    for k in oldest[: len(data) - self.max_cards]:
                        data.pop(k, None)
                path.parent.mkdir(parents = True, exist_ok = True)
                tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_text(json.dumps(data, sort_keys = True), encoding = "utf-8")
                os.replace(tmp, path)
                return True
            except Exception:  # noqa: BLE001
                if tmp is not None:
                    try:
                        tmp.unlink()
                    except Exception:  # noqa: BLE001
                        pass
                return False

    def forget(self) -> None:
        self._tables.clear()


# A close or broken race is used in this process only and re-measured by the next one.
RACE_STORE_MARGIN = 0.05
# Triton switches that change how a stored kernel verdict was compiled or run; part of each kernel module's key.
TRITON_KERNEL_ENVS = ("TRITON_INTERPRET", "TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH")


def race_clear(
    a: Any,
    b: Any,
    margin: float = RACE_STORE_MARGIN,
) -> bool:
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)):
        return False
    if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
        return False
    return abs(a - b) >= margin * max(a, b)


# Host CPU load can lose a first-call race the exact fast path would win: a loss is re-timed at RACE_RECHECK_DELAYS,
# with the fast path serving meanwhile; stock is stored only once every race loses.
RACE_RECHECK_ENV = "UNSLOTH_DIFFUSION_RACE_RECHECK"
RACE_RECHECK_DELAYS = (1.0, 4.0, 15.0)


def race_recheck_enabled() -> bool:
    return (os.environ.get(RACE_RECHECK_ENV) or "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


class RaceRecheck:
    """Callers hold their own lock around ``arm`` / ``lost_again`` / ``clear``; ``due`` is a lock-free read."""

    def __init__(self, delays: tuple = RACE_RECHECK_DELAYS) -> None:
        self.delays = tuple(float(d) for d in delays)
        self._pending: dict = {}

    def __bool__(self) -> bool:
        return bool(self._pending)

    def arm(
        self,
        key: Any,
        now: Optional[float] = None,
    ) -> bool:
        if not self.delays or not race_recheck_enabled():
            return False
        now = time.monotonic() if now is None else now
        self._pending[key] = (now + self.delays[0], 1, now)
        return True

    def pending(self, key: Any) -> bool:
        return key in self._pending

    def due(
        self,
        key: Any,
        now: Optional[float] = None,
    ) -> bool:
        got = self._pending.get(key)
        if got is None:
            return False
        return (time.monotonic() if now is None else now) >= got[0]

    def lost_again(self, key: Any) -> bool:
        got = self._pending.get(key)
        if got is None:
            return False
        _due, n, first = got
        if n >= len(self.delays):
            self._pending.pop(key, None)
            return False
        self._pending[key] = (first + self.delays[n], n + 1, first)
        return True

    def clear(self, key: Any = None) -> None:
        if key is None:
            self._pending.clear()
        else:
            self._pending.pop(key, None)


class CardStore:
    """Any error in ``get`` is a miss and in ``put`` a skipped write: the check then runs as if nothing were stored."""

    def __init__(
        self,
        name: str,
        sources: tuple,
        extra: Optional[Any] = None,
        **options: Any,
    ) -> None:
        self._args = (str(name), tuple(sources), dict(options, extra = extra))
        self._ns: list = []  # [Namespace or None]

    def _namespace(self) -> Optional[Namespace]:
        if not self._ns:
            try:
                name, sources, options = self._args
                self._ns.append(Namespace(name, sources, **options))
            except Exception:  # noqa: BLE001
                self._ns.append(None)
        return self._ns[0]

    def get(self, index: Any, slot: str) -> Any:
        try:
            ns = self._namespace()
            return None if ns is None else ns.get(f"cuda:{int(index)}", str(slot))
        except Exception:  # noqa: BLE001 - a miss, never an error
            return None

    def put(self, index: Any, slot: str, value: Any) -> bool:
        try:
            ns = self._namespace()
            return bool(ns is not None and ns.put(f"cuda:{int(index)}", str(slot), value))
        except Exception:  # noqa: BLE001 - a cache write never fails a load
            return False

    def forget(self) -> None:
        self._ns.clear()
