# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import argparse
import datetime
import errno
import fnmatch
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import tarfile
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Sequence

if __package__:
    from . import prebuilt_core as core
    from .install_sd_cpp_prebuilt import (
        GitHubRateLimited,
        _is_rate_limited,
        _rate_limit_message,
        _safe_extractall,
    )
else:
    _STUDIO_DIR = os.path.dirname(os.path.abspath(__file__))
    if _STUDIO_DIR not in sys.path:
        sys.path.insert(0, _STUDIO_DIR)
    import prebuilt_core as core  # type: ignore[no-redef]
    from install_sd_cpp_prebuilt import (  # type: ignore[no-redef]
        GitHubRateLimited,
        _is_rate_limited,
        _rate_limit_message,
        _safe_extractall,
    )

DEFAULT_REPO = "unslothai/audio.cpp"

# Read by prebuilt_core through _OPS.
COMPONENT = "audio.cpp"
MANIFEST_ASSET_NAME = "audio-cpp-prebuilt-manifest.json"
SHA256_ASSET_NAME = "audio-cpp-prebuilt-sha256.json"

INSTALL_RECORD = "UNSLOTH_AUDIO_CPP_PREBUILT_INFO.json"
OWNERSHIP_MARKER = ".unsloth-studio-owned"
SERVER_NAME = "audiocpp_server.exe" if sys.platform == "win32" else "audiocpp_server"

ACCELERATORS = ("auto", "cpu", "cuda", "vulkan", "metal")
SMOKE_TIMEOUT_SECONDS = 30.0
USER_AGENT = "unsloth-audio-cpp-installer"

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_BUSY = 3

KEPT_EXISTING_LINE = "audio.cpp: keeping the existing complete install"
# setup.sh and setup.ps1 show the line that starts with this.
CPU_FALLBACK_LINE = "audio.cpp: audio runs on the CPU"
_NO_VULKAN_LOADER = "libvulkan.so.1 missing"

FULL_DIR = "full"
# Studio touches it when a model runs on full/; the next release drops an unused full/.
FULL_USED_MARKER = ".used"


class ReleaseLookupUnavailable(RuntimeError):
    """No release lookup answered; says nothing about the tree on disk."""


def log(message: str) -> None:
    print(f"audio.cpp: {message}", file = sys.stderr, flush = True)


# prebuilt_core reads globals through this late-bound seam, so patches apply.
_OPS = core.ModuleOps(globals())

_OS_TOKENS = {
    "windows": ("windows", "win"),
    "linux": ("ubuntu", "linux"),
    "darwin": ("macos", "darwin"),
}
_ARCH_TOKENS = {
    "x86_64": "x64",
    "amd64": "x64",
    "x64": "x64",
    "arm64": "arm64",
    "aarch64": "arm64",
}
# "-cuda12.8" (upstream) or "-cuda12" (unslothai fork).
_CUDA_LINE = re.compile(r"-cuda(\d+)(?:\.(\d+))?(?=[-.]|$)")


def _repo() -> str:
    return (os.environ.get("UNSLOTH_AUDIO_CPP_REPO") or "").strip() or DEFAULT_REPO


def _pinned_tag() -> Optional[str]:
    val = (os.environ.get("UNSLOTH_AUDIO_CPP_TAG") or "").strip()
    return None if not val or val.lower() == "latest" else val


def _user_picked_release() -> bool:
    return (
        bool((os.environ.get("UNSLOTH_AUDIO_CPP_REPO") or "").strip()) or _pinned_tag() is not None
    )


_RELEASE_VERSION = re.compile(r"v?(\d+)\.(\d+)(?:\.(\d+))?(?:-\S*)?")
_UNSLOTH_SERIAL = re.compile(r"-unsloth\.(\d+)$")


def release_version_key(tag: Optional[str]) -> Optional[tuple[int, int, int, int]]:
    """Keep in step with audio_cpp_freshness.parse_release_version."""
    if not isinstance(tag, str):
        return None
    tag = tag.strip()
    match = _RELEASE_VERSION.fullmatch(tag)
    if not match:
        return None
    serial = _UNSLOTH_SERIAL.search(tag)
    return (
        int(match.group(1)),
        int(match.group(2)),
        int(match.group(3) or 0),
        int(serial.group(1)) if serial else 0,
    )


def _record_is_current(record_tag: Optional[str], latest_tag: Optional[str]) -> bool:
    """A newer installed tag counts as current: "latest" lookups can name an older release."""
    if not record_tag or not latest_tag:
        return False
    if record_tag == latest_tag:
        return True
    installed, latest = release_version_key(record_tag), release_version_key(latest_tag)
    return installed is not None and latest is not None and installed > latest


# Same line as utils.prebuilt.freshness_flow, which this script runs too early to import.
_WITHDRAWN_LINE = re.compile(r"^[ \t]*withdrawn:[ \t]*\S", re.IGNORECASE | re.MULTILINE)


def _was_withdrawn(record: dict, latest_tag: Optional[str], token: Optional[str]) -> bool:
    tag = record.get("release_tag")
    if (
        not latest_tag
        or tag == latest_tag
        or record.get("published_repo") != _repo()
        or record.get("release_pinned")
        or os.environ.get("UNSLOTH_KEEP_WITHDRAWN_ENGINE") == "1"
        or not _record_is_current(tag, latest_tag)
    ):
        return False
    token = token or os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    try:
        release = _fetch_release(_repo(), tag, token) or {}
    except Exception as exc:  # noqa: BLE001 - offline or rate-limited says nothing about the release
        print(f"audio.cpp: could not look up {tag} ({exc})", file = sys.stderr, flush = True)
        return False
    if not release.get("prerelease") or not _WITHDRAWN_LINE.search(release.get("body") or ""):
        return False
    print(f"audio.cpp: {tag} has a fault and was taken back; returning to {latest_tag}", flush = True)
    return True


_GLIBC_MIN_OS = re.compile(r"glibc-(\d+)\.(\d+)")


def _glibc_below(min_os: Optional[str]) -> Optional[str]:
    if not sys.platform.startswith("linux") or not isinstance(min_os, str):
        return None
    floor = _GLIBC_MIN_OS.fullmatch(min_os.strip())
    if not floor:
        return None
    name, version = platform.libc_ver()
    try:
        parsed = tuple(int(x) for x in version.split(".")[:2])
    except ValueError:
        return None
    if name != "glibc" or len(parsed) != 2 or parsed >= (int(floor.group(1)), int(floor.group(2))):
        return None
    return version


def _accelerator_from_env(install_dir: Path) -> str:
    """An explicit accelerator is never downgraded; unset or invalid keeps the install's original request."""
    raw = (os.environ.get("UNSLOTH_AUDIO_CPP_ACCELERATOR") or "").strip().lower()
    if raw in ACCELERATORS:
        return raw
    if raw:
        print(
            f"audio.cpp: ignoring UNSLOTH_AUDIO_CPP_ACCELERATOR={raw!r} (expected one of {', '.join(ACCELERATORS)})",
            file = sys.stderr,
            flush = True,
        )
    recorded = read_install_record(install_dir).get("accelerator_request")
    return recorded if recorded in ACCELERATORS else "auto"


def _expected_sha256(release: dict, asset: dict) -> Optional[str]:
    """Uncovered assets raise; GitHub's digest is used only for user-picked releases without an index."""
    checksums = release.get("checksums")
    if checksums is None:
        return core.normalize_sha256_digest(asset.get("digest"))
    return core.expected_sha256_for(
        _OPS, checksums, asset["name"], manifest_sha256 = asset.get("manifest_sha256")
    )


def default_install_dir() -> Path:
    """Keep in step with audio_cpp_server.managed_audio_cpp_dir; the backend isn't importable yet."""
    master = (os.environ.get("UNSLOTH_HOME") or "").strip()
    if master:
        return Path(master).expanduser().resolve() / "audio.cpp"
    home = (os.environ.get("UNSLOTH_STUDIO_HOME") or os.environ.get("STUDIO_HOME") or "").strip()
    legacy = Path.home() / ".unsloth" / "audio.cpp"
    if not home:
        return legacy
    root = Path(home).expanduser().resolve()
    return legacy if root == (Path.home() / ".unsloth" / "studio").resolve() else root / "audio.cpp"


# Memo is keyed on nvidia-smi mtime and runner (stubs); a failed query is not cached.
_DRIVER_CUDA_MEMO: Optional[tuple] = None
_DRIVER_CUDA_MEMO_TTL_S = 300.0


def nvidia_driver_cuda_version() -> Optional[tuple[int, int]]:
    global _DRIVER_CUDA_MEMO
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        stamp = os.stat(exe).st_mtime_ns
    except OSError:
        stamp = None
    runner = subprocess.run
    memo = _DRIVER_CUDA_MEMO
    if (
        memo is not None
        and memo[:2] == (exe, stamp)
        and memo[2] is runner
        and time.monotonic() - memo[4] < _DRIVER_CUDA_MEMO_TTL_S
    ):
        return memo[3]
    try:
        # The process table cuts paths mid-character, so decode errors are replaced.
        out = runner(
            [exe],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 15,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"CUDA(?: UMD)? Version:\s*(\d+)\.(\d+)", out or "")
    if not match:
        return None
    version = (int(match.group(1)), int(match.group(2)))
    _DRIVER_CUDA_MEMO = (exe, stamp, runner, version, time.monotonic())
    return version


def _nvidia_driver_too_old() -> bool:
    """The fork's CUDA bundles stop below CUDA 12.4 ("device kernel image is invalid", #12842)."""
    if _repo().casefold() != DEFAULT_REPO.casefold():
        return False
    driver = nvidia_driver_cuda_version()
    return driver is not None and driver < core._COMPRESSED_FATBIN_MIN_DRIVER


def _nvidia_driver_hint() -> str:
    version = ".".join(map(str, nvidia_driver_cuda_version() or ()))
    return (
        f"{CPU_FALLBACK_LINE}: the NVIDIA driver supports CUDA {version} and the CUDA build needs "
        "12.4; update the driver to version 550 or newer, then run unsloth studio update"
    )


def _nvidia_has_prebuilt_arch() -> Optional[bool]:
    """sm_75 is the lowest CUDA arch in unsloth-prebuilt-build.yml; None if unreadable."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    caps = []
    for line in (out.stdout or "").splitlines() if out.returncode == 0 else ():
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", line)
        if not match:
            # Old driver ("[N/A]"): unknown, keep the CUDA answer.
            return None
        caps.append((int(match.group(1)), int(match.group(2))))
    return any(cap >= (7, 5) for cap in caps) if caps else None


def _nvidia_gpu_present() -> bool:
    if shutil.which("nvidia-smi"):
        return True
    try:
        return sys.platform.startswith("linux") and bool(os.listdir("/proc/driver/nvidia/gpus"))
    except OSError:
        return False


def _amd_gpu_present() -> bool:
    """0x1002 is AMD's PCI vendor id."""
    if sys.platform.startswith("linux"):
        for path in glob.glob("/sys/class/drm/card*/device/vendor"):
            try:
                if Path(path).read_text(encoding = "utf-8").strip().lower() == "0x1002":
                    return True
            except (OSError, UnicodeDecodeError):
                continue
        return False
    if sys.platform != "win32":
        return False
    try:
        if __package__:
            from .install_llama_prebuilt import windows_amd_gpu_in_registry
        else:
            from install_llama_prebuilt import windows_amd_gpu_in_registry  # type: ignore[no-redef]
        return bool(windows_amd_gpu_in_registry())
    except Exception:  # noqa: BLE001 - no registry answer: keep the CPU build
        return False


def _vulkan_driver_manifests() -> list[str]:
    try:
        if __package__:
            from .install_llama_prebuilt import _amd_vulkan_icd_manifest_paths
        else:
            from install_llama_prebuilt import _amd_vulkan_icd_manifest_paths  # type: ignore[no-redef]
        return list(_amd_vulkan_icd_manifest_paths())
    except Exception:  # noqa: BLE001
        return []


def _vulkan_host_state() -> list[str]:
    state, nodes = [], []
    files = _vulkan_driver_manifests()
    if sys.platform == "win32":
        system_root = os.environ.get("SystemRoot") or r"C:\Windows"
        files.append(os.path.join(system_root, "System32", "vulkan-1.dll"))
    else:
        import ctypes
        try:
            ctypes.CDLL("libvulkan.so.1")
            state.append("libvulkan.so.1 found")
        except OSError:
            state.append(_NO_VULKAN_LOADER)
        nodes = glob.glob("/dev/dri/renderD*")
    for path in files:
        try:
            state.append(f"{path} {int(os.stat(path).st_mtime)}")
        except OSError:
            state.append(f"{path} missing")
    state += [f"{n} {'open' if os.access(n, os.R_OK | os.W_OK) else 'closed'}" for n in nodes]
    return sorted(state)


def _vulkan_missing_hint(state: Sequence[str]) -> str:
    if sys.platform == "win32":
        fix = "update the AMD graphics driver"
    elif _NO_VULKAN_LOADER in state or not any(".json " in s for s in state):
        fix = "install the Vulkan loader and Mesa driver (Ubuntu/Debian: sudo apt install libvulkan1 mesa-vulkan-drivers)"
    elif any(s.endswith(" closed") for s in state):
        fix = "give this account access to /dev/dri/renderD* (usually the render group)"
    elif not any(s.startswith("/dev/dri/") for s in state):
        fix = "make the GPU's /dev/dri/renderD* available here (in a container: --device /dev/dri)"
    else:
        fix = "update the Vulkan driver (Mesa)"
    return f"{CPU_FALLBACK_LINE}: Vulkan finds no GPU; {fix}, then run unsloth studio update"


def detect_accelerator() -> str:
    system = platform.system().lower()
    if system == "darwin":
        return "metal"
    # The fork's bundles have no Pascal or Volta kernels; other publishers set their own archs.
    if (
        nvidia_driver_cuda_version() is not None
        and not _nvidia_driver_too_old()
        and (
            _repo().casefold() != DEFAULT_REPO.casefold()
            or _nvidia_has_prebuilt_arch() is not False
        )
    ):
        return "cuda"
    # No HIP bundle is published (#13042); Vulkan could enumerate an NVIDIA card first.
    if _amd_gpu_present() and not _nvidia_gpu_present():
        return "vulkan"
    return "cpu"


def torch_cuda_major() -> Optional[int]:
    try:
        import importlib.metadata as md
        version = md.version("torch")
    except Exception:  # noqa: BLE001 - no torch
        return None
    match = re.search(r"\+cu(\d+)", version)
    if match:
        digits = match.group(1)
        return int(digits[:-1]) if len(digits) >= 3 else int(digits[:2])
    return None


def resolve_release_asset(
    asset_names: Sequence[str],
    *,
    system: str,
    machine: str,
    accelerator: str,
    driver_cuda: Optional[tuple[int, int]] = None,
    prefer_cuda_major: Optional[int] = None,
) -> Optional[str]:
    """CUDA prefers the torch line to reuse its DLLs; CPU prefers portable builds (no host-ISA features)."""
    system = system.lower()
    accel = (accelerator or "cpu").lower()
    os_tokens = _OS_TOKENS.get(system)
    arch = _ARCH_TOKENS.get(machine.lower())
    if not os_tokens or not arch:
        return None
    bundles = [
        n
        for n in asset_names
        if "-bin-" in n
        and (n.endswith(".zip") or n.endswith(".tar.gz"))
        and any(f"-bin-{tok}-{arch}-" in n for tok in os_tokens)
    ]

    def backend_of(name: str) -> str:
        stem = name[: -len(".tar.gz")] if name.endswith(".tar.gz") else name[: -len(".zip")]
        return stem.split(f"-{arch}-", 1)[1]

    if accel == "metal":
        pool = [n for n in bundles if backend_of(n).startswith("metal")]
        return pool[0] if pool else None
    if accel == "cuda":
        candidates = []
        for n in bundles:
            match = _CUDA_LINE.search("-" + backend_of(n))
            if not match:
                continue
            line = (int(match.group(1)), int(match.group(2) or 0))
            if driver_cuda is not None and line > driver_cuda:
                continue
            candidates.append((line, n))
        if not candidates:
            return None
        preferred = [
            c for c in candidates if prefer_cuda_major is not None and c[0][0] == prefer_cuda_major
        ]
        # At equal lines, prefer general builds: upstream's Colab ones carry sm_75 kernels only.
        return max(preferred or candidates, key = lambda c: (c[0], "colab" not in c[1]))[1]
    if accel == "vulkan":
        pool = sorted(
            (n for n in bundles if backend_of(n).startswith("vulkan")),
            key = lambda n: "portable" not in n,
        )
        return pool[0] if pool else None
    pool = sorted(
        (n for n in bundles if backend_of(n).startswith("cpu")), key = lambda n: "portable" not in n
    )
    return pool[0] if pool else None


def cudart_asset_for(
    asset_names: Sequence[str],
    bundle: str,
    kind: str = "cudart",
) -> Optional[str]:
    """kind is "cudart" (cudart, cuBLAS, cuFFT) or "cufft" (cuFFT alone)."""
    host = re.search(r"-bin-(?:windows|win)-([^-]+)-", bundle, re.IGNORECASE)
    arch = _ARCH_TOKENS.get(host.group(1).lower()) if host else None
    if host is None or arch is None:
        return None
    match = _CUDA_LINE.match("-" + bundle[host.end() :])
    if not match:
        return None
    line = match.group(0)[1:]
    for name in asset_names:
        runtime = re.search(rf"-{kind}-(?:windows|win)-([^-]+)-", name, re.IGNORECASE)
        if (
            runtime is not None
            and _ARCH_TOKENS.get(runtime.group(1).lower()) == arch
            and name.endswith(f"-{line}.zip")
        ):
            return name
    return None


def _torch_lib_dir() -> Optional[Path]:
    try:
        import importlib.util
        spec = importlib.util.find_spec("torch")
    except Exception:  # noqa: BLE001
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0]) / "lib"


def links_cufft(asset: Optional[dict]) -> bool:
    """The fork marks bundles without cuFFT with manifest "cufft": false."""
    return not (isinstance(asset, dict) and asset.get("cufft") is False)


def torch_provides_cuda_runtime(cuda_major: int, *, cufft: bool = True) -> bool:
    if sys.platform != "win32":
        return False
    lib = _torch_lib_dir()
    if lib is None:
        return False
    needed = [f"cudart64_{cuda_major}*.dll", f"cublas64_{cuda_major}*.dll"]
    if cufft:
        needed.append("cufft64_*.dll")
    return all(glob.glob(str(lib / pattern)) for pattern in needed)


def _llama_cpp_install() -> tuple[Optional[int], Optional[Path]]:
    """CUDA major and bin dir of the managed llama.cpp install."""
    try:
        if __package__:
            from . import install_llama_prebuilt as llama
        else:
            import install_llama_prebuilt as llama  # type: ignore[no-redef]
        root = llama.default_managed_llama_dir()
        line = str((llama.load_prebuilt_metadata(root) or {}).get("runtime_line") or "")
        runtime = llama.installed_llama_runtime(root)
    except Exception:  # noqa: BLE001 - no llama.cpp install to share with
        return None, None
    match = re.fullmatch(r"cuda(\d+)", line)
    if match is None or runtime is None:
        return None, None
    return int(match.group(1)), runtime[0]


def preferred_cuda_major() -> Optional[int]:
    major = torch_cuda_major()
    return major if major is not None else _llama_cpp_install()[0]


def _llama_runtime_dlls(bin_dir: Optional[Path], major: Optional[int]) -> list[Path]:
    if bin_dir is None or major is None:
        return []
    found = [bin_dir / f"{name}64_{major}.dll" for name in ("cudart", "cublas", "cublasLt")]
    return found if all(p.is_file() for p in found) else []


def _link_shared_dlls(dlls: Sequence[Path], dest: Path) -> list[Path]:
    made = []
    for src in dlls:
        out = dest / src.name
        try:
            os.link(src, out)
        except OSError:
            shutil.copy2(src, out)
        made.append(out)
    return made


def _fetch_release(
    repo: str,
    tag: Optional[str],
    token: Optional[str],
    timeout: float = 30.0,
) -> Optional[dict]:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"https://api.github.com/repos/{repo}/releases/" + (f"tags/{tag}" if tag else "latest")
    req = urllib.request.Request(url, headers = headers)
    attempts = core.JSON_FETCH_ATTEMPTS
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout = timeout) as resp:  # noqa: S310
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if _is_rate_limited(exc):
                raise GitHubRateLimited(_rate_limit_message()) from exc
            if exc.code == 404:
                return None
            if attempt >= attempts or not core.is_retryable_url_error(exc):
                raise
            core.sleep_backoff(attempt, exc = exc)
        except Exception as exc:  # noqa: BLE001 - classified below
            if attempt >= attempts or not core.is_retryable_url_error(exc):
                raise
            core.sleep_backoff(attempt, exc = exc)
    return None  # pragma: no cover - the loop returns or raises


_LATEST_TAG_MEMO: dict[str, Optional[str]] = {}
_RELEASE_INDEX_MEMO: dict[tuple[str, Optional[str]], Optional[dict]] = {}


def _latest_tag_via_download_host(repo: str) -> Optional[str]:
    if repo not in _LATEST_TAG_MEMO:
        try:
            _LATEST_TAG_MEMO[repo] = _OPS._download_host_latest_release_tag(repo)
        except Exception as exc:  # noqa: BLE001 - offline, DNS, 5xx: no shortcut
            print(
                f"audio.cpp: {repo} latest release lookup failed ({exc})",
                file = sys.stderr,
                flush = True,
            )
            _LATEST_TAG_MEMO[repo] = None
    return _LATEST_TAG_MEMO[repo]


def _release_index(
    repo: str,
    tag: Optional[str],
    *,
    token: Optional[str] = None,
    allow_unindexed: bool = False,
) -> Optional[dict]:
    """With allow_unindexed, checksums may be None and a missing release returns None; failed lookups raise."""
    key = (repo, tag)
    if key in _RELEASE_INDEX_MEMO:
        return _RELEASE_INDEX_MEMO[key]
    try:
        bundle, checksums = _OPS.fetch_release_for_install(repo, published_release_tag = tag)
    except core.ReleaseIntegrityError:
        raise
    except core.PrebuiltFallback:
        if not allow_unindexed:
            raise
        release = _fetch_release(repo, tag, token)
        if release is not None:
            names = {a.get("name") for a in release.get("assets") or [] if isinstance(a, dict)}
            if SHA256_ASSET_NAME in names:
                # An index exists, so the lookup failed for another reason: never skip the index.
                raise
            print(
                f"audio.cpp: {repo} {release.get('tag_name')} publishes no {SHA256_ASSET_NAME}; "
                "using GitHub's asset digests",
                file = sys.stderr,
                flush = True,
            )
            release = {
                "tag_name": release.get("tag_name"),
                "assets": [
                    {
                        "name": a["name"],
                        "browser_download_url": a.get("browser_download_url"),
                        "digest": a.get("digest"),
                        "manifest_sha256": None,
                        "min_os": None,
                    }
                    for a in release.get("assets") or []
                    if isinstance(a, dict) and isinstance(a.get("name"), str)
                ],
                "checksums": None,
                "source_commit": None,
            }
    else:
        release = {
            "tag_name": bundle.release_tag,
            "assets": [
                {
                    "name": a["asset"],
                    "browser_download_url": _OPS.asset_download_url(bundle, a["asset"]),
                    "manifest_sha256": a.get("sha256"),
                    "min_os": a.get("min_os"),
                    "cufft": a.get("cufft"),
                    "artifact": a,
                }
                for a in bundle.manifest.get("artifacts") or []
            ],
            "checksums": checksums,
            "source_commit": bundle.manifest.get("source_commit"),
        }
    _RELEASE_INDEX_MEMO[key] = release
    return release


def _rate_limit_text(exc: BaseException) -> bool:
    # prebuilt_core.fetch_json turns an API 403/429 into a RuntimeError with this text.
    return bool(re.search(r"GitHub API returned (403|429)\b", str(exc)))


def resolve(
    accelerator: str,
    token: Optional[str],
    tag: Optional[str] = None,
) -> tuple[str, Optional[dict], Optional[str]]:
    repo = _repo()
    explicit = (tag or "").strip() or None
    pin = explicit or _pinned_tag()
    want = pin or _latest_tag_via_download_host(repo)
    driver = nvidia_driver_cuda_version() if accelerator == "cuda" else None
    prefer = preferred_cuda_major()
    try:
        release = _release_index(
            repo,
            want,
            token = token,
            # Only a user-picked repo or tag may be unindexed.
            allow_unindexed = _user_picked_release(),
        )
    except core.ReleaseIntegrityError:
        raise
    except GitHubRateLimited:
        raise
    except (core.PrebuiltFallback, urllib.error.URLError, OSError, RuntimeError) as exc:
        if _is_rate_limited(exc) or _rate_limit_text(exc):
            raise GitHubRateLimited(_rate_limit_message()) from exc
        print(f"audio.cpp: {repo} release lookup failed ({exc})", file = sys.stderr, flush = True)
        raise ReleaseLookupUnavailable(
            f"no audio.cpp release lookup answered ({repo} {want or 'latest'}: {exc})"
        ) from exc
    if not release:
        return repo, None, None
    names = [a["name"] for a in release.get("assets") or []]
    chosen = resolve_release_asset(
        names,
        system = platform.system(),
        machine = platform.machine(),
        accelerator = accelerator,
        driver_cuda = driver,
        prefer_cuda_major = prefer,
    )
    return repo, release, chosen


def resolve_for_request(
    requested: str,
    detected: Optional[str],
    token: Optional[str],
    tag: Optional[str] = None,
    supply_runtime: bool = True,
    missing_bundles: Optional[list[str]] = None,
) -> tuple[str, str, Optional[dict], Optional[str]]:
    """An auto-detected GPU may fall back to CPU; an explicit request is never downgraded."""
    accel = detected if requested == "auto" and detected else requested
    repo, release, chosen = resolve(accel, token, tag)
    if requested == "auto" and accel == "cuda" and chosen:
        major = _cuda_major(chosen)
        cufft = links_cufft(next((a for a in release["assets"] if a["name"] == chosen), None))
        if supply_runtime and not _linux_cuda_runtime_available(major, cufft = cufft):
            _install_linux_cuda_runtime_wheels(major, cufft = cufft)
        if not _linux_cuda_runtime_available(major, cufft = cufft):
            # Linux CUDA bundles load cudart / cuBLAS from torch's nvidia-* wheels.
            print(
                f"audio.cpp: no CUDA {major} runtime (cudart, cuBLAS) for {chosen}; installing the CPU build",
                flush = True,
            )
            accel = "cpu"
            repo, release, chosen = resolve(accel, token, tag)
    if (release is None or not chosen) and requested == "auto" and accel != "cpu":
        print(f"audio.cpp: no {accel} bundle for this host; installing the CPU build", flush = True)
        if missing_bundles is not None:
            missing_bundles.append(accel)
        accel = "cpu"
        repo, release, chosen = resolve(accel, token, tag)
    return accel, repo, release, chosen


def _download(url: str, dest: Path) -> bool:
    return core.download_file(_OPS, url, dest)


def _fetch_asset(
    cache: core.DownloadCache, staging: Path, name: str, url: str, expected: Optional[str]
) -> tuple[Path, str]:
    dest = cache.destination(name, expected, staging)
    if dest.is_file():
        try:
            return dest, _verify(dest, expected)
        except RuntimeError:
            dest.unlink()
    resumed = _download(url, dest) is True
    try:
        return dest, _verify(dest, expected)
    except RuntimeError:
        dest.unlink()
        if not resumed:
            raise
    print(f"audio.cpp: {name} was wrong after a resume; downloading it again", flush = True)
    _download(url, dest)
    try:
        return dest, _verify(dest, expected)
    except RuntimeError:
        dest.unlink()
        raise


def _verify(path: Path, expected_sha256: Optional[str]) -> str:
    got = core.sha256_file(path)
    if expected_sha256:
        if expected_sha256.lower() != got:
            raise RuntimeError(
                f"sha256 mismatch for {path.name}: expected {expected_sha256.lower()}, got {got}"
            )
    else:
        print(f"audio.cpp: WARNING no published digest for {path.name}", flush = True)
    return got


def _extract(archive: Path, target: Path) -> None:
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            _safe_extractall(zf, target)
        return
    with tarfile.open(archive, "r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(target, filter = "data")
            return
        # Pythons without extraction filters need the containment rules checked by hand.
        base = target.resolve()
        for member in tf.getmembers():
            dest = (base / member.name).resolve()
            if dest != base and base not in dest.parents:
                raise RuntimeError(f"unsafe path in archive: {member.name!r}")
            if member.isdev() or member.isfifo():
                raise RuntimeError(f"special file in archive: {member.name!r}")
            if member.issym() or member.islnk():
                link = (
                    (dest.parent / member.linkname).resolve()
                    if member.issym()
                    else (base / member.linkname).resolve()
                )
                if link != base and base not in link.parents:
                    raise RuntimeError(f"unsafe link in archive: {member.name!r}")
        tf.extractall(target)


MODEL_SPECS_DIR = "model_specs"
_COMMIT = re.compile(r"[0-9a-f]{7,40}")
_REPO_NAME = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_SPEC_NAME = re.compile(r"[a-z0-9_]+\.json")
# The specs are optional, so a blocked GitHub costs one short try.
_SPEC_TIMEOUT = 10


def _spec_tree(repo: str, commit: str) -> object:
    url = f"https://api.github.com/repos/{repo}/git/trees/{commit}:{MODEL_SPECS_DIR}"
    data = core.download_bytes(
        _OPS, url, timeout = _SPEC_TIMEOUT, attempts = 1, headers = _OPS.github_api_headers(url)
    )
    return json.loads(data.decode("utf-8"))


def _spec_blob(repo: str, commit: str, name: str) -> bytes:
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{MODEL_SPECS_DIR}/{name}"
    return core.download_bytes(_OPS, url, timeout = _SPEC_TIMEOUT, attempts = 1)


def _spec_bytes(repo: str, commit: str, name: str, blob_sha: str) -> bytes:
    data = _spec_blob(repo, commit, name)
    got = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    if got != blob_sha:
        raise RuntimeError(f"{name}: git blob sha {got} != {blob_sha}")
    if not isinstance(json.loads(data.decode("utf-8")), dict):
        raise RuntimeError(f"{name} is not a JSON object")
    return data


def _fetch_model_specs(repo: str, commit: Optional[str], dest_dir: Path) -> bool:
    """Never raises; fetch by source_commit, as fork release tags have older specs."""
    dest_dir = Path(dest_dir)
    dest = dest_dir / MODEL_SPECS_DIR
    if dest.is_dir():
        return True
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        log("no source commit for this release; model specs not fetched")
        return False
    if not isinstance(repo, str) or not _REPO_NAME.fullmatch(repo):
        log(f"unexpected repo {repo!r}; model specs not fetched")
        return False
    tmp = None
    try:
        tree = _spec_tree(repo, commit)
        if not isinstance(tree, dict) or tree.get("truncated") or not tree.get("tree"):
            raise RuntimeError("empty or truncated model_specs listing")
        entries = {
            e["path"]: e["sha"]
            for e in tree["tree"]
            if isinstance(e, dict)
            and e.get("type") == "blob"
            and isinstance(e.get("path"), str)
            and _SPEC_NAME.fullmatch(e["path"])
            and isinstance(e.get("sha"), str)
        }
        if not entries:
            raise RuntimeError("no spec files in the model_specs listing")
        with ThreadPoolExecutor(max_workers = 8) as pool:
            blobs = dict(
                zip(
                    entries,
                    pool.map(lambda item: _spec_bytes(repo, commit, *item), entries.items()),
                )
            )
        tmp = core.make_staging_dir(dest_dir, ".model_specs-")
        for name, data in blobs.items():
            (tmp / name).write_bytes(data)
        core.replace_with_retry(tmp, dest)
        tmp = None
    except Exception as exc:  # noqa: BLE001 - offline, 404, rate limit, bad blob: install goes on
        log(f"model specs at {commit[:12]} not fetched ({exc})")
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors = True)
    return dest.is_dir()


def _locate_server(root: Path) -> Optional[Path]:
    for p in sorted(root.rglob(SERVER_NAME), key = lambda p: len(p.parts)):
        if p.is_file():
            return p
    return None


def read_install_record(root: Path) -> dict:
    try:
        with open(root / INSTALL_RECORD, "r", encoding = "utf-8") as f:
            rec = json.load(f)
        return rec if isinstance(rec, dict) else {}
    except (OSError, ValueError):
        return {}


def _backend_of(asset: str) -> str:
    # The Intel macOS bundle is named "-metal" but is CPU only.
    if "-macos-x64-" in asset:
        return "cpu"
    if "-metal" in asset:
        return "metal"
    if "-cuda" in asset:
        return "cuda"
    if "-vulkan" in asset:
        return "vulkan"
    return "cpu"


# Leftovers of older Studio builds; a tree holding only these is Studio's, not the user's.
_STUDIO_LEFTOVERS = frozenset({".child_home"})


def _sweep_retired_trees(target: Path) -> None:
    for old in target.parent.glob(target.name + ".old-*"):
        try:
            owned = old.is_dir() and (old / OWNERSHIP_MARKER).is_file()
        except OSError:
            # Unreadable (an elevated run's tree, #14052): only an elevated run can remove it.
            owned = False
        if owned:
            shutil.rmtree(old, ignore_errors = True)
    for staging in target.parent.glob(".audio.cpp-staging-*"):
        if staging.is_dir() and not staging.is_symlink():
            shutil.rmtree(staging, ignore_errors = True)


def _retire_tree(target: Path, retired: Path) -> None:
    """Copies aside on EXDEV: overlayfs cannot rename a Docker image layer dir (#17638)."""
    try:
        core.replace_with_retry(target, retired)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV or target.is_symlink():
            raise
        print(f"audio.cpp: {exc.strerror}; copying {target} aside instead", flush = True)
    # Renamed to retired only once whole, so a rollback never restores a partial copy.
    copying = retired.with_name(retired.name + ".copying")
    shutil.rmtree(copying, ignore_errors = True)
    try:
        shutil.copytree(target, copying, symlinks = True)
        core.replace_with_retry(copying, retired)
    except BaseException:
        shutil.rmtree(copying, ignore_errors = True)
        raise
    try:
        shutil.rmtree(target)
    except OSError:
        # A half-removed tree is no install: put the copy back.
        shutil.rmtree(target, ignore_errors = True)
        if not target.exists():
            core.replace_with_retry(retired, target)
        raise


def _is_unreadable(target: Path) -> bool:
    """Owned by Administrators (#14052): renames fail too; only an elevated shell clears it."""
    try:
        os.stat(target / OWNERSHIP_MARKER)
    except PermissionError:
        return True
    except OSError:
        pass
    return False


def _server_in_use(server: Optional[Path]) -> bool:
    """Windows refuses write-opening a running image; elsewhere replacing is safe."""
    if server is None or sys.platform != "win32":
        return False
    try:
        with open(server, "r+b"):
            return False
    except PermissionError:
        return True
    except OSError:
        return False


def _cuda_runtime_satisfied(record: dict) -> bool:
    if (
        record.get("backend") != "cuda"
        or record.get("cudart_asset")
        or record.get("cuda_runtime_shared")
        or record.get("os") != "windows"
    ):
        return True
    match = _CUDA_LINE.search(str(record.get("asset") or ""))
    major = int(match.group(1)) if match else record.get("cuda_major")
    if not isinstance(major, int):
        return False
    cufft = record.get("cufft") is not False
    return torch_provides_cuda_runtime(major, cufft = cufft) or _windows_wheel_runtime_present(
        major, cufft = cufft
    )


def _intact_install(target: Path, record: dict) -> Optional[Path]:
    if not record or not (target / OWNERSHIP_MARKER).is_file():
        return None
    rel = record.get("server_relpath")
    want = core.normalize_sha256_digest(record.get("server_sha256"))
    if not isinstance(rel, str) or not rel or not want:
        return None
    server = target / rel
    try:
        if not server.is_file() or core.sha256_file(server) != want:
            return None
    except OSError:
        return None
    if record.get("espeak") is True and not (server.parent / "espeak-ng-data.bin").is_file():
        return None
    if not all((server.parent / str(n)).is_file() for n in record.get("linked_libraries") or ()):
        return None
    return server if _cuda_runtime_satisfied(record) else None


def _vulkan_fell_back(record: dict) -> bool:
    return (
        record.get("accelerator_request") == "auto"
        and record.get("detected_accelerator") == "vulkan"
        and record.get("accelerator") == "cpu"
    )


def _record_fits_request(record: dict, requested: str, detected: Optional[str]) -> bool:
    if record.get("accelerator_request") != requested:
        return False
    if requested == "auto" and record.get("detected_accelerator") != detected:
        return False
    if (
        requested == "auto"
        and detected == "cuda"
        and record.get("accelerator") == "cpu"
        and (
            _linux_cuda_runtime_available(torch_cuda_major())
            or (_cuda_runtime_wheels_installable() and not record.get("cuda_runtime_wheels_tried"))
        )
    ):
        # Retry CUDA: its runtime is here now, or the CPU fallback predates the wheel step.
        return False
    if _vulkan_fell_back(record):
        # False: no Vulkan failure was recorded. Absent: the record predates this check.
        tried = record.get("vulkan_unusable")
        return tried is False or _vulkan_host_state() in (tried or [])
    return True


def _current_install_matches(
    target: Path,
    record: dict,
    requested: str,
    detected: Optional[str],
    latest_tag: Optional[str],
    *,
    pinned: bool = False,
) -> Optional[Path]:
    if not record or not latest_tag or record.get("published_repo") != _repo():
        return None
    tag = record.get("release_tag")
    if not (tag == latest_tag if pinned else _record_is_current(tag, latest_tag)):
        return None
    if not _record_fits_request(record, requested, detected):
        return None
    return _intact_install(target, record)


_WINDOWS_LOADER_FAILURES = {
    0xC0000135: "a DLL it needs was not found",
    0xC000007B: "a DLL it loads is built for another architecture",
    0xC0000139: "a DLL it loads lacks an entry point it needs",
}


def _scrubbed_environ() -> dict:
    """os.environ without secrets, via child_env.scrub_env, so the staged server sees Studio's launch environment."""
    import importlib.util

    path = Path(__file__).resolve().parent / "backend" / "utils" / "prebuilt" / "child_env.py"
    try:
        spec = importlib.util.spec_from_file_location("_unsloth_audio_cpp_child_env", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.scrub_env(os.environ)
    except Exception:  # noqa: BLE001 - a partial checkout: drop the obvious secret names
        markers = ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "API_KEY", "PROXY")
        return {k: v for k, v in os.environ.items() if not any(m in k.upper() for m in markers)}


def _loader_env(server: Path, extra_dirs: Sequence[Path] = ()) -> dict:
    env = _scrubbed_environ()
    if sys.platform == "win32":
        var = "PATH"
    elif sys.platform == "darwin":
        var = "DYLD_LIBRARY_PATH"
    else:
        var = "LD_LIBRARY_PATH"
    existing = [p for p in env.get(var, "").split(os.pathsep) if p]
    env[var] = os.pathsep.join([str(server.parent), *(str(d) for d in extra_dirs), *existing])
    return env


def _cuda_runtime_dirs(backend: str) -> list[str]:
    """Must match the dirs the backend's child_env adds after the bundle."""
    if backend != "cuda" or sys.platform == "darwin":
        return []
    try:
        if __package__:
            from .install_llama_prebuilt import python_runtime_dirs
        else:
            from install_llama_prebuilt import python_runtime_dirs  # type: ignore[no-redef]

        return list(python_runtime_dirs())
    except Exception:  # noqa: BLE001 - no wheel runtime to offer
        return []


def _cuda_major(asset: str) -> Optional[int]:
    match = _CUDA_LINE.search(asset)
    return int(match.group(1)) if match else None


def _ldconfig_libs() -> set[str]:
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output = True, text = True, timeout = 10).stdout
    except Exception:  # noqa: BLE001 - no ldconfig: only the wheel dirs count
        return set()
    return {line.split()[0] for line in out.splitlines()[1:] if line.strip()}


# Chat-only (no torch) installs lack nvidia-* wheels; CUDA bundles link these.
_LINUX_CUDA_RUNTIME_WHEELS = {
    12: ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12", "nvidia-cufft-cu12"),
    13: ("nvidia-cuda-runtime", "nvidia-cublas", "nvidia-cufft"),
}


def _cuda_runtime_wheels_installable() -> bool:
    return (
        sys.platform.startswith("linux")
        and platform.machine().lower() in ("x86_64", "amd64", "aarch64", "arm64")
        and torch_cuda_major() is None
    )


def _install_linux_cuda_runtime_wheels(major: Optional[int], *, cufft: bool = True) -> None:
    wheels = _LINUX_CUDA_RUNTIME_WHEELS.get(major or 0)
    if not wheels or not _cuda_runtime_wheels_installable():
        return
    if not cufft:
        wheels = wheels[:2]
    _pip_install_wheels(wheels, f"CUDA {major} runtime")


def _pip_install_wheels(wheels: Sequence[str], what: str) -> None:
    try:
        if __package__:
            from .install_llama_prebuilt import _uv_for_wheels
        else:
            from install_llama_prebuilt import _uv_for_wheels  # type: ignore[no-redef]
        uv = _uv_for_wheels()
    except Exception:  # noqa: BLE001
        uv = shutil.which("uv")
    cmd = (
        [uv, "pip", "install", "--python", sys.executable]
        if uv
        else [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    )
    print(f"audio.cpp: no {what}; installing {', '.join(wheels)}", flush = True)
    try:
        result = subprocess.run([*cmd, "--only-binary", ":all:", *wheels], timeout = 1800)
        if result.returncode != 0:
            print(
                f"audio.cpp: CUDA runtime wheel install failed (exit {result.returncode})",
                flush = True,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"audio.cpp: CUDA runtime wheel install failed ({exc})", flush = True)


# Windows x64 chat-only: llama.cpp's step installs cudart and cuBLAS; cuFFT is separate.
_WINDOWS_CUFFT_WHEELS = {12: "nvidia-cufft-cu12", 13: "nvidia-cufft"}
_CUFFT_DLL = {12: "cufft64_11", 13: "cufft64_12"}


def _windows_wheel_runtime_present(major: int, *, cufft: bool = True) -> bool:
    if sys.platform != "win32":
        return False
    dirs = [Path(d) for d in _cuda_runtime_dirs("cuda")]
    patterns = [f"cudart64_{major}*.dll", f"cublas64_{major}*.dll", f"cublasLt64_{major}*.dll"]
    if cufft:
        patterns.append(f"{_CUFFT_DLL.get(major, 'cufft64_')}*.dll")
    return all(any(any(d.glob(pattern)) for d in dirs) for pattern in patterns)


def _llama_windows_runtime_wheels(major: int) -> tuple[str, ...]:
    """Uses llama.cpp's wheel pins, so both engines share one copy."""
    try:
        if __package__:
            from .install_llama_prebuilt import _CUDA_RUNTIME_WHEELS
        else:
            from install_llama_prebuilt import _CUDA_RUNTIME_WHEELS  # type: ignore[no-redef]
        return tuple(_CUDA_RUNTIME_WHEELS[("windows-cuda", major)])
    except Exception:  # noqa: BLE001
        return _LINUX_CUDA_RUNTIME_WHEELS[major][:2]


def _windows_wheel_route(major: Optional[int]) -> bool:
    """Windows x64 without torch uses NVIDIA's wheels for the CUDA runtime, never a cudart zip."""
    return (
        major in _WINDOWS_CUFFT_WHEELS
        and sys.platform == "win32"
        and platform.machine().lower() in ("amd64", "x86_64")
        and torch_cuda_major() is None
    )


def shared_runtime_asset(asset_names: Sequence[str], bundle: str) -> Optional[str]:
    """None when torch or wheels carry the runtime; cuFFT-only zip if llama.cpp's DLLs are shareable."""
    cudart = cudart_asset_for(asset_names, bundle)
    match = _CUDA_LINE.search(bundle)
    major = int(match.group(1)) if match else None
    if not cudart or not major or torch_provides_cuda_runtime(major) or _windows_wheel_route(major):
        return None
    cufft = cudart_asset_for(asset_names, bundle, kind = "cufft")
    llama_major, llama_bin = _llama_cpp_install()
    if cufft and llama_major == major and _llama_runtime_dlls(llama_bin, major):
        return cufft
    return cudart


def _windows_runtime_from_wheels(major: Optional[int], *, cufft: bool = True) -> bool:
    if not _windows_wheel_route(major):
        return False
    if not _windows_wheel_runtime_present(major, cufft = cufft):
        wheels: tuple[str, ...] = (_WINDOWS_CUFFT_WHEELS[major],) if cufft else ()
        if not _windows_wheel_runtime_present(major, cufft = False):
            wheels = (*_llama_windows_runtime_wheels(major), *wheels)
        _pip_install_wheels(wheels, f"CUDA {major} runtime")
    return _windows_wheel_runtime_present(major, cufft = cufft)


def _runtime_wheels_marker(requested: str, detected: Optional[str]) -> bool:
    return requested == "auto" and detected == "cuda" and _cuda_runtime_wheels_installable()


def _refresh_kept_record(
    target: Path, record: dict, requested: str, detected: Optional[str], cuda_bundle_missing: bool
) -> None:
    updated = {**record, "accelerator_request": requested, "detected_accelerator": detected}
    if _vulkan_fell_back(updated):
        updated["vulkan_unusable"] = record.get("vulkan_unusable") or False
    if (
        record.get("accelerator") == "cpu"
        and not record.get("cuda_runtime_wheels_tried")
        and _runtime_wheels_marker(requested, detected)
    ):
        updated["cuda_runtime_wheels_tried"] = True
        updated["cuda_bundle_missing"] = cuda_bundle_missing
    if updated != record:
        _write_record(target, updated)


def _note_vulkan_tried(target: Path, state: list[str]) -> None:
    """Keeps every state that failed, not the last: ssh and the desktop can differ on one host."""
    record = read_install_record(target)
    if record.get("accelerator") != "cpu":
        return
    record.update(
        accelerator_request = "auto",
        detected_accelerator = "vulkan",
        vulkan_unusable = [*(record.get("vulkan_unusable") or []), state],
    )
    _write_record(target, record)


def _linux_cuda_runtime_available(major: Optional[int], *, cufft: bool = True) -> bool:
    if not sys.platform.startswith("linux"):
        return True
    if major is None:
        return False
    dirs = [Path(d) for d in _cuda_runtime_dirs("cuda")]
    system = _ldconfig_libs()

    def present(pattern: str) -> bool:
        if any(any(d.glob(pattern)) for d in dirs):
            return True
        return any(fnmatch.fnmatch(name, pattern) for name in system)

    patterns = [f"libcudart.so.{major}", f"libcublas.so.{major}"]
    if cufft:
        patterns.append("libcufft.so.*")
    return all(present(pattern) for pattern in patterns)


def _run_staged(server: Path, arg: str, env: dict, timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(server), arg],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = timeout,
        env = env,
        cwd = str(server.parent),
        **core.windows_hidden_subprocess_kwargs(),
    )


class NoVulkanDevice(RuntimeError):
    """The staged Vulkan server loads but enumerates no Vulkan GPU, so every model load would fail."""


# `--list-devices` prints one `Vulkan:<n>` row per device ggml-vulkan accepts.
_VULKAN_DEVICE_ROW = re.compile(r"^Vulkan:\d+\s", re.MULTILINE)


def smoke_test_staged_server(
    server: Path,
    *,
    backend: str,
    extra_dirs: Sequence[Path] = (),
    require_vulkan_device: bool = False,
) -> Optional[str]:
    env = _loader_env(server, extra_dirs)
    if require_vulkan_device:
        try:
            listed = _run_staged(server, "--list-devices", env, SMOKE_TIMEOUT_SECONDS)
            rows = (listed.stdout or "") if listed.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            rows = ""
        if not _VULKAN_DEVICE_ROW.search(rows):
            raise NoVulkanDevice("the Vulkan build finds no Vulkan GPU on this host")
    try:
        result = _run_staged(server, "--help", env, SMOKE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"staged {SERVER_NAME} --help did not exit within {SMOKE_TIMEOUT_SECONDS:.0f}s; keeping the existing install"
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            f"staged {SERVER_NAME} could not be started ({exc}); keeping the existing install"
        ) from exc
    if result.returncode != 0:
        output = "\n".join(s.strip() for s in (result.stderr, result.stdout) if s and s.strip())
        if backend == "cuda" and "libcuda.so" in output and nvidia_driver_cuda_version() is None:
            # Without an NVIDIA driver (Docker build), libcuda only arrives at run time.
            print(
                "audio.cpp: no NVIDIA driver here to load the CUDA build; skipping its start check",
                flush = True,
            )
            return None
        hint = (
            _WINDOWS_LOADER_FAILURES.get(result.returncode & 0xFFFFFFFF)
            if sys.platform == "win32"
            else None
        )
        detail = "\n".join(output.splitlines()[-20:]) or hint or "no output"
        if core.LIBGOMP_ABSENT in detail:
            detail += f"\n{core.LIBGOMP_INSTALL_HINT}"
        raise RuntimeError(
            f"staged {SERVER_NAME} --help exited {result.returncode}; this host cannot run the bundle, "
            f"keeping the existing install:\n{detail}"
        )
    try:
        version = _run_staged(server, "--version", env, 10.0)
    except (OSError, subprocess.SubprocessError):
        return None
    text = (version.stdout or "").strip()
    return text[:2000] if version.returncode == 0 and text else None


def _tree_in_use(target: Path) -> bool:
    return any(_server_in_use(_locate_server(d)) for d in (target, target / FULL_DIR) if d.is_dir())


def _swap_in(tree: Path, target: Path) -> Optional[Path]:
    """Returns where the replaced tree is now, if there was one."""
    # A running server would keep serving the old build; the caller stops it.
    if target.exists() and _tree_in_use(target):
        raise PermissionError(f"audiocpp_server in {target} is running")
    retired = None
    if target.exists():
        retired = target.with_name(target.name + f".old-{os.getpid()}")
        _retire_tree(target, retired)
    try:
        core.replace_with_retry(tree, target)
    except BaseException:  # also Ctrl+C during a wait
        if retired is not None and not target.exists():
            core.replace_with_retry(retired, target)
        raise
    return retired


# The slim package has no ggml: it runs on the installed llama.cpp's, paired by ggml tree id like whisper.cpp.
# Each pair is a prerelease <full release>-slim-<ggml tree>: no search, and invisible to older Studios.
class SlimSelfTestFailed(RuntimeError):
    """The slim server does not start here, or finds no backend for the accelerator."""


def _whisper():
    if __package__:
        from . import install_whisper_prebuilt as whisper
    else:
        import install_whisper_prebuilt as whisper  # type: ignore[no-redef]
    return whisper


def slim_fits(accel: Optional[str]) -> bool:
    """Pairing needs the accelerator's backend in llama.cpp's package: AMD beside a ROCm llama.cpp, which has no
    Vulkan, keeps the full one while Vulkan works."""
    # macOS waits for llama.cpp's Metal patches. On the CPU slim is 5 to 20 % slower (v0.9.9 on b13656).
    if platform.system().lower() not in ("linux", "windows"):
        return False
    if accel == "hip":
        return os.access("/dev/kfd", os.R_OK | os.W_OK)
    return accel == "cuda" or (accel == "vulkan" and _amd_gpu_present())


def _slim_accel(
    accel: str,
    record: dict,
    detected: Optional[str],
    vulkan_state: Optional[list[str]] = None,
) -> str:
    if detected != "vulkan":
        return accel
    rocm = vulkan_state or record.get("accelerator") == "hip" or _vulkan_fell_back(record)
    return "hip" if rocm else accel


def _full_package_requested() -> bool:
    return (os.environ.get("UNSLOTH_AUDIO_CPP_PACKAGE") or "").strip().lower() == "full"


_NO_SLIM_RELEASE: set[tuple[str, str]] = set()
# Install dir -> slim release that failed its self test in this process, for the record of a first install.
_REFUSED_SLIM: dict[Path, str] = {}


def _slim_release(repo: str, tag: str) -> Optional[dict]:
    """Without a slim release a run makes a single request: no API call, no retry."""
    if (repo, tag) in _NO_SLIM_RELEASE:
        return None
    try:
        if (repo, tag) not in _RELEASE_INDEX_MEMO:
            url = core.release_asset_download_url(repo, tag, MANIFEST_ASSET_NAME)
            core.download_bytes(_OPS, url, timeout = 10, attempts = 1)
        return _release_index(repo, tag)
    except Exception:  # noqa: BLE001 - never built for this pair, or no answer: the full package it is
        _NO_SLIM_RELEASE.add((repo, tag))
        return None


def _slim_cuda_dlls(llama_bin: Path, major: Optional[int]) -> Optional[list[Path]]:
    """Windows DLLs that llama.cpp's CUDA backend needs beside it; None without a CUDA runtime."""
    if major is None:
        return None
    if sys.platform == "win32":
        dlls = _llama_runtime_dlls(llama_bin, major)
        if dlls or torch_provides_cuda_runtime(major, cufft = False):
            return dlls
        return [] if _windows_runtime_from_wheels(major, cufft = False) else None
    if not _linux_cuda_runtime_available(major, cufft = False):
        _install_linux_cuda_runtime_wheels(major, cufft = False)
    return [] if _linux_cuda_runtime_available(major, cufft = False) else None


def _refusal_key(tag: str, accel: str) -> str:
    """ROCm depends on which cards this account may open, so a refusal there ends when that changes."""
    if accel != "hip":
        return tag
    nodes = (n for n in glob.glob("/dev/dri/renderD*") if os.access(n, os.R_OK | os.W_OK))
    return " ".join([tag, accel, *sorted(nodes)])


def _llama_name(accel: str) -> str:
    return "rocm" if accel == "hip" else accel


def _rocm_lists_gpu(server: Path) -> bool:
    try:
        listed = _run_staged(
            server, "--list-devices", _loader_env(server, ()), SMOKE_TIMEOUT_SECONDS
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return listed.returncode == 0 and "\nROCm:0 " in f"\n{listed.stdout or ''}"


def _try_slim(
    target: Path,
    existing: dict,
    repo: str,
    full_tag: Optional[str],
    accel: str,
    requested: str,
    detected: Optional[str],
    force: bool,
) -> Optional[Path]:
    """None: use the full package. A failed self test is remembered per slim release."""
    if not slim_fits(accel) or _full_package_requested():
        return None
    if _user_picked_release() or not full_tag:
        return None
    try:
        whisper = _whisper()
        ggml_tree = whisper.installed_llama_ggml_tree()
        if not ggml_tree:
            return None
        tag = f"{full_tag}-slim-{ggml_tree[:12]}"
        if not force:
            if existing.get("slim_release_tag") == tag and existing.get("accelerator") == accel:
                server = _intact_install(target, existing)
                if server is not None:
                    print(f"audio.cpp: already matches {existing.get('asset')}", flush = True)
                    return server
            if existing.get("slim_refused") == _refusal_key(tag, accel):
                return None
        release = _slim_release(repo, tag)
        if release is None:
            return None
        arch = _ARCH_TOKENS.get(platform.machine().lower())
        ends = tuple(
            f"-bin-{token}-{arch}-slim{ext}"
            for token in _OS_TOKENS.get(platform.system().lower(), ())
            for ext in (".zip", ".tar.gz")
        )
        asset = (
            next((a for a in release["assets"] if a["name"].endswith(ends)), None) if ends else None
        )
        artifact = (asset or {}).get("artifact") or {}
        if (
            artifact.get("install_kind") != "slim"
            or artifact.get("requires_ggml_tree") != ggml_tree
        ):
            return None
        host = whisper.detect_host()
        min_os = asset.get("min_os")
        if _glibc_below(min_os) or (host.is_macos and not whisper.macos_min_os_ok(host, min_os)):
            return None
        paired = whisper.slim_pairing_for_artifact(artifact, host, _llama_name(accel), note = log)
        if paired is None:
            return None
        major = _llama_cpp_install()[0] if accel == "cuda" else None
        dlls = _slim_cuda_dlls(paired[0], major) if accel == "cuda" else []
        if dlls is None:
            return None
        return _install_slim(
            target,
            existing,
            repo,
            full_tag,
            release,
            asset,
            paired,
            accel,
            requested,
            detected,
            dlls,
            major,
        )
    except SlimSelfTestFailed as exc:
        log(f"the slim package failed its self test ({exc}); using the full package")
        _REFUSED_SLIM[target] = _refusal_key(tag, accel)
        if existing:
            _write_record(target, {**existing, "slim_refused": _REFUSED_SLIM[target]})
    except Exception as exc:  # noqa: BLE001 - offline, in use, disk full: the full package decides what to report
        log(f"the slim package was not installed ({exc}); using the full package")
    return None


def _write_record(target: Path, record: dict) -> None:
    try:
        (target / INSTALL_RECORD).write_text(json.dumps(record, indent = 2), encoding = "utf-8")
    except OSError:
        pass


def _install_slim(
    target: Path,
    existing: dict,
    repo: str,
    full_tag: str,
    release: dict,
    asset: dict,
    paired: tuple[Path, str],
    accel: str,
    requested: str,
    detected: Optional[str],
    dlls: Sequence[Path],
    cuda_major: Optional[int],
) -> Path:
    if target.exists() and _tree_in_use(target):
        raise PermissionError(f"audiocpp_server in {target} is running")
    whisper = _whisper()
    name, artifact = asset["name"], asset["artifact"]
    target.parent.mkdir(parents = True, exist_ok = True)
    staging = core.make_staging_dir(target.parent, ".audio.cpp-staging-")
    cache = core.DownloadCache(target, core.INSTALL_STAGING_ROOT_NAME, log)
    cache.begin(release["tag_name"])
    try:
        print(f"audio.cpp: downloading {name} from {repo} {release['tag_name']}", flush = True)
        archive, digest = _fetch_asset(
            cache, staging, name, asset["browser_download_url"], _expected_sha256(release, asset)
        )
        tree = staging / "tree"
        tree.mkdir()
        _extract(archive, tree)
        server = _locate_server(tree)
        if server is None:
            raise RuntimeError(f"{name} contains no {SERVER_NAME}")
        linked = whisper.link_ggml_runtime(paired[0], server.parent, backend = _llama_name(accel))
        whisper.link_runtime_directories(
            paired[0], server.parent, backend = _llama_name(accel), host = whisper.detect_host()
        )
        linked += [p.name for p in _link_shared_dlls(dlls, server.parent)]
        if sys.platform != "win32":
            server.chmod(server.stat().st_mode | 0o111)
        try:
            version = smoke_test_staged_server(
                server,
                backend = accel,
                extra_dirs = _cuda_runtime_dirs(accel),
                require_vulkan_device = requested == "auto" and accel == "vulkan",
            )
        except RuntimeError as exc:
            raise SlimSelfTestFailed(str(exc)) from exc
        line = re.search(r"^backends:(.*)$", version or "", re.MULTILINE)
        found = {b.strip() for b in line.group(1).split(",")} if line else set()
        if not {"cpu", accel} <= found:
            raise SlimSelfTestFailed(
                f"no {accel} backend, only {', '.join(sorted(found)) or 'none'}"
            )
        if accel == "hip" and not _rocm_lists_gpu(server):
            raise SlimSelfTestFailed("ROCm finds no GPU")
        source_commit = release.get("source_commit")
        _fetch_model_specs(repo, source_commit, server.parent)
        (tree / OWNERSHIP_MARKER).touch()
        record = {
            "schema_version": 1,
            "component": "audio.cpp",
            "install_kind": "slim",
            "published_repo": repo,
            # The full release it was built from: version checks go by it.
            "release_tag": full_tag,
            "slim_release_tag": release["tag_name"],
            "llama_release_tag": paired[1],
            "requires_ggml_tree": artifact["requires_ggml_tree"],
            "linked_libraries": linked,
            "source_commit": source_commit,
            "asset": name,
            "asset_sha256": digest,
            "cudart_asset": None,
            "cuda_runtime_shared": bool(dlls),
            "cuda_major": cuda_major,
            "cufft": False,
            "backend": accel,
            "accelerator": accel,
            "accelerator_request": requested,
            "detected_accelerator": detected,
            "cuda_runtime_wheels_tried": _runtime_wheels_marker(requested, detected),
            "cuda_bundle_missing": False,
            "espeak": (server.parent / "espeak-ng-data.bin").is_file(),
            "server_relpath": server.relative_to(tree).as_posix(),
            "server_sha256": core.sha256_file(server),
            "server_version": version,
            "os": platform.system().lower(),
            "arch": _ARCH_TOKENS.get(platform.machine().lower(), platform.machine().lower()),
            "installed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        _write_record(tree, record)
        retired = _swap_in(tree, target)
        cache.finish()
        if retired is not None:
            _keep_full_beside(target, retired, existing, full_tag)
            shutil.rmtree(retired, ignore_errors = True)
    finally:
        shutil.rmtree(staging, ignore_errors = True)
        cache.close()
    _update_used_full(target, requested, full_tag)
    installed = target / record["server_relpath"]
    print(f"audio.cpp: installed {installed} on the ggml of llama.cpp {paired[1]}", flush = True)
    return installed


def _keep_full_beside(target: Path, retired: Path, existing: dict, full_tag: str) -> None:
    """So a model only the full package runs works offline too."""
    if existing.get("install_kind") == "slim":
        source = retired / FULL_DIR
        keep = existing.get("release_tag") == full_tag or (source / FULL_USED_MARKER).is_file()
    else:
        source, keep = retired, _intact_install(retired, existing) is not None
    if not keep or not source.is_dir():
        return
    try:
        core.replace_with_retry(source, target / FULL_DIR)
    except OSError as exc:
        log(
            f"the full package was not kept beside the slim one ({exc}); it is downloaded when needed"
        )


def _update_used_full(target: Path, requested: str, full_tag: str) -> None:
    full = target / FULL_DIR
    if (
        not (full / FULL_USED_MARKER).is_file()
        or read_install_record(full).get("release_tag") == full_tag
    ):
        return
    try:
        _install_locked(full, requested, None, False, release_tag = full_tag, package = "full")
        (full / FULL_USED_MARKER).touch()
    except Exception as exc:  # noqa: BLE001 - the slim install is done
        log(f"the full package in {full} was not updated ({exc})")


def install_full_beside(install_dir: Optional[Path] = None) -> Path:
    target = (install_dir or default_install_dir()).resolve()
    with core.install_lock(core.install_lock_path(target)):
        record = read_install_record(target)
        if record.get("install_kind") != "slim":
            server = _intact_install(target, record)
            if server is None:
                raise RuntimeError(f"{target} holds no complete audio.cpp install")
            return server
        requested = record.get("accelerator_request")
        args = (target / FULL_DIR, requested if requested in ACCELERATORS else "auto", None)
        options = {"release_tag": record.get("release_tag"), "package": "full"}
        try:
            return _install_locked(*args, False, **options)
        except NoVulkanDevice:
            return _install_locked(*args, True, vulkan_state = _vulkan_host_state(), **options)


def install(
    *,
    install_dir: Optional[Path] = None,
    accelerator: str = "auto",
    token: Optional[str] = None,
    force: bool = False,
    release_tag: Optional[str] = None,
    keep_newer: bool = False,
) -> Path:
    """keep_newer keeps an intact newer install of this repo."""
    if accelerator not in ACCELERATORS:
        raise RuntimeError(
            f"unknown accelerator {accelerator!r}; expected one of {', '.join(ACCELERATORS)}"
        )
    target = (install_dir or default_install_dir()).resolve()
    if target.exists() and not target.is_dir():
        raise RuntimeError(f"audio.cpp install target is not a directory: {target}")
    if _is_unreadable(target):
        # setup.ps1 matches this message to show the repair.
        repair = (
            f'from an elevated PowerShell with Remove-Item -Recurse -Force "{target}"'
            if sys.platform == "win32"
            else f"with sudo rm -rf '{target}'"
        )
        raise RuntimeError(
            f"{target} cannot be read by this account (left by an elevated run); remove it "
            f"{repair}, then run the install again"
        )
    if target.exists() and not (target / OWNERSHIP_MARKER).is_file():
        entries = {p.name for p in target.iterdir()}
        if entries - _STUDIO_LEFTOVERS:
            raise RuntimeError(
                f"{target} already exists and is not an Unsloth-managed directory; refusing to replace it. "
                "Move it away or pass a different --install-dir."
            )
    with core.install_lock(core.install_lock_path(target)):
        try:
            server = _install_locked(
                target, accelerator, token, force, release_tag = release_tag, keep_newer = keep_newer
            )
        except NoVulkanDevice as exc:
            print(f"audio.cpp: {exc}; installing the CPU build", flush = True)
            state = _vulkan_host_state()
            _note_vulkan_tried(target, state)
            server = _install_locked(
                target,
                accelerator,
                token,
                force,
                vulkan_state = state,
                release_tag = release_tag,
                keep_newer = keep_newer,
            )
        record = read_install_record(target)
        if _vulkan_fell_back(record) and record.get("vulkan_unusable"):
            print(_vulkan_missing_hint(_vulkan_host_state()), flush = True)
        elif (
            accelerator == "auto"
            and record.get("accelerator") == "cpu"
            and _nvidia_driver_too_old()
            and _nvidia_has_prebuilt_arch() is not False
        ):
            print(_nvidia_driver_hint(), flush = True)
        return server


def _install_locked(
    target: Path,
    requested: str,
    token: Optional[str],
    force: bool,
    vulkan_state: Optional[list[str]] = None,
    release_tag: Optional[str] = None,
    keep_newer: bool = False,
    package: str = "auto",
) -> Path:
    _sweep_retired_trees(target)
    detected = detect_accelerator() if requested == "auto" else None
    existing = read_install_record(target)
    release_tag = (release_tag or "").strip() or None
    pin = release_tag or _pinned_tag()
    if (
        keep_newer
        and release_tag
        and not force
        and existing.get("published_repo") == _repo()
        and existing.get("release_tag") != release_tag
        and _record_is_current(existing.get("release_tag"), release_tag)
        and _record_fits_request(existing, requested, detected)
    ):
        # Under the install lock, a newer release from setup beats a stale in-app update offer.
        server = _intact_install(target, existing)
        if server is not None:
            print(f"audio.cpp: already matches {existing.get('asset')}", flush = True)
            return server
    withdrawn = False
    if not force:
        latest = pin or _latest_tag_via_download_host(_repo())
        withdrawn = pin is None and _was_withdrawn(existing, latest, token)
        server = _current_install_matches(
            target, existing, requested, detected, latest, pinned = pin is not None or withdrawn
        )
        if existing.get("install_kind") == "slim" and _full_package_requested():
            server = None
        if server is not None:
            slim = package != "full" and _try_slim(
                target,
                existing,
                _repo(),
                existing.get("release_tag"),
                _slim_accel(existing.get("accelerator"), existing, detected),
                requested,
                detected,
                False,
            )
            if slim:
                return slim
            print(f"audio.cpp: already matches {existing.get('asset')}", flush = True)
            return server
    token = token or os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    missing_bundles: list[str] = []
    try:
        accel, repo, release, chosen = resolve_for_request(
            requested,
            "cpu" if vulkan_state else detected,
            token,
            release_tag,
            # Skip wheels only if a CPU fallback already tried them on a release with a CUDA bundle.
            supply_runtime = not (
                existing.get("accelerator") == "cpu"
                and existing.get("cuda_runtime_wheels_tried")
                and not existing.get("cuda_bundle_missing")
            ),
            missing_bundles = missing_bundles,
        )
    except (ReleaseLookupUnavailable, GitHubRateLimited) as exc:
        # On lookup failure keep a complete tree, unless --force, a pin or another explicit accelerator.
        kept = None if force or pin else _intact_install(target, existing)
        if kept is None or (requested != "auto" and existing.get("accelerator") != requested):
            raise
        # setup.sh and setup.ps1 grep for "keeping the existing complete install".
        print(KEPT_EXISTING_LINE, flush = True)
        print(
            f"audio.cpp: {existing.get('release_tag')} stays; release lookup unavailable ({exc})",
            file = sys.stderr,
            flush = True,
        )
        return kept
    if release is None or not chosen:
        raise RuntimeError(
            f"No prebuilt audiocpp_server for {platform.system()}/{platform.machine()} "
            f"(accelerator={accel}) from {repo}. Build it from source: https://github.com/{repo}"
        )
    cuda_bundle_missing = "cuda" in missing_bundles
    assets = {a["name"]: a for a in release.get("assets") or []}
    asset = assets[chosen]
    tag = release.get("tag_name")
    expected = _expected_sha256(release, asset)
    if (
        not force
        and pin is None
        and not withdrawn
        and existing.get("published_repo") == repo
        and existing.get("release_tag") != tag
        and _record_is_current(existing.get("release_tag"), tag)
        and _record_fits_request(existing, requested, detected)
        and _intact_install(target, existing) is not None
    ):
        # The lookup named an older release than the one installed: never downgrade.
        print(f"audio.cpp: already matches {existing.get('asset')}", flush = True)
        _refresh_kept_record(target, existing, requested, detected, cuda_bundle_missing)
        return _intact_install(target, existing)
    if package != "full":
        slim_accel = _slim_accel(accel, existing, detected, vulkan_state)
        slim = _try_slim(target, existing, repo, tag, slim_accel, requested, detected, force)
        if slim:
            return slim
        existing = read_install_record(target)
        on_rocm = existing.get("accelerator") == "hip" and not _full_package_requested()
        if vulkan_state and on_rocm and not force:
            # The slim package of a new release comes a little later: stay on the card until then.
            server = _intact_install(target, existing)
            if server is not None:
                print(f"audio.cpp: already matches {existing.get('asset')}", flush = True)
                return server
    if (
        not force
        and expected
        and existing.get("asset") == chosen
        and existing.get("asset_sha256") == expected
        and _intact_install(target, existing) is not None
    ):
        print(f"audio.cpp: already matches {chosen}", flush = True)
        _refresh_kept_record(target, existing, requested, detected, cuda_bundle_missing)
        return _intact_install(target, existing)

    cudart = cudart_asset_for(list(assets), chosen)
    cuda_match = _CUDA_LINE.search(chosen)
    cuda_major = int(cuda_match.group(1)) if cuda_match else None
    cufft = links_cufft(asset)
    torch_runtime = bool(cuda_major and torch_provides_cuda_runtime(cuda_major, cufft = cufft))
    if cuda_major and not torch_runtime and _windows_runtime_from_wheels(cuda_major, cufft = cufft):
        skipped = f"; skipping {cudart}" if cudart else ""
        print(f"audio.cpp: CUDA runtime from this env's nvidia wheels{skipped}", flush = True)
        cudart = None
    # Windows ARM64 has no wheel runtime: share llama.cpp's DLLs (plus cuFFT zip if linked); full zip is fallback.
    full_cudart, shared_dlls = None, []
    cufft_only = cudart_asset_for(list(assets), chosen, kind = "cufft") if cudart and cufft else None
    if cudart and not torch_runtime and (cufft_only or not cufft):
        llama_major, llama_bin = _llama_cpp_install()
        if llama_major == cuda_major:
            shared_dlls = _llama_runtime_dlls(llama_bin, cuda_major)
        if shared_dlls:
            full_cudart, cudart = cudart, cufft_only
    if cudart and not torch_runtime:
        _expected_sha256(release, assets[cudart])
    old_glibc = _glibc_below(asset.get("min_os"))
    if old_glibc:
        raise RuntimeError(
            f"audio.cpp prebuilt bundles need {asset['min_os'].strip().replace('-', ' ', 1)}+; "
            f"this host has {old_glibc}. Set UNSLOTH_AUDIO_CPP_PATH to a local build instead."
        )

    if target.exists() and _tree_in_use(target):
        raise PermissionError(f"audiocpp_server in {target} is running")
    target.parent.mkdir(parents = True, exist_ok = True)
    staging = core.make_staging_dir(target.parent, ".audio.cpp-staging-")
    cache = core.DownloadCache(target, core.INSTALL_STAGING_ROOT_NAME, log)
    cache.begin(tag)
    try:
        print(f"audio.cpp: downloading {chosen} from {repo} {tag}", flush = True)
        archive, digest = _fetch_asset(
            cache, staging, chosen, asset["browser_download_url"], expected
        )
        tree = staging / "tree"
        tree.mkdir()
        _extract(archive, tree)
        server = _locate_server(tree)
        if server is None:
            raise RuntimeError(f"{chosen} contains no {SERVER_NAME}")
        cudart_used = None

        def fetch_runtime(name: str) -> None:
            print(f"audio.cpp: downloading CUDA runtime {name}", flush = True)
            rt_archive, _ = _fetch_asset(
                cache,
                staging,
                name,
                assets[name]["browser_download_url"],
                _expected_sha256(release, assets[name]),
            )
            with zipfile.ZipFile(rt_archive) as zf:
                _safe_extractall(zf, server.parent)

        linked: list[Path] = []
        if (cudart or shared_dlls) and not torch_runtime:
            if cudart:
                fetch_runtime(cudart)
                cudart_used = cudart
            if shared_dlls:
                print(
                    f"audio.cpp: sharing llama.cpp's CUDA runtime in {shared_dlls[0].parent}",
                    flush = True,
                )
                linked = _link_shared_dlls(shared_dlls, server.parent)
        if sys.platform != "win32":
            server.chmod(server.stat().st_mode | 0o111)
        backend = _backend_of(chosen)

        def smoke() -> Optional[str]:
            return smoke_test_staged_server(
                server,
                backend = backend,
                extra_dirs = _cuda_runtime_dirs(backend),
                require_vulkan_device = requested == "auto" and backend == "vulkan",
            )

        try:
            version = smoke()
        except RuntimeError as exc:
            if not linked:
                raise
            # Unlink first: extracting over a hard link would rewrite llama.cpp's own DLL.
            print(
                f"audio.cpp: llama.cpp's CUDA runtime did not load ({exc}); using {full_cudart}",
                flush = True,
            )
            for p in linked:
                p.unlink()
            fetch_runtime(full_cudart)
            cudart_used = full_cudart
            version = smoke()
        # Studio reads specs beside the server; a failed fetch never fails the install.
        source_commit = release.get("source_commit")
        if _fetch_model_specs(repo, source_commit, server.parent):
            specs = len(list((server.parent / MODEL_SPECS_DIR).glob("*.json")))
            print(f"audio.cpp: {specs} model specs beside the server", flush = True)
        (tree / OWNERSHIP_MARKER).touch()
        record = {
            "schema_version": 1,
            "component": "audio.cpp",
            "published_repo": repo,
            "release_tag": tag,
            **({"release_pinned": True} if tag and tag == _pinned_tag() else {}),
            "source_commit": source_commit,
            "asset": chosen,
            "asset_sha256": digest,
            "cudart_asset": cudart_used,
            "cuda_runtime_shared": bool(linked) and cudart_used is None,
            "cufft": cufft,
            "backend": backend,
            "accelerator": accel,
            "accelerator_request": requested,
            "detected_accelerator": detected,
            "cuda_runtime_wheels_tried": _runtime_wheels_marker(requested, detected),
            "cuda_bundle_missing": cuda_bundle_missing,
            "vulkan_unusable": [vulkan_state] if vulkan_state else False,
            **({"slim_refused": _REFUSED_SLIM[target]} if target in _REFUSED_SLIM else {}),
            "espeak": (server.parent / "espeak-ng-data.bin").is_file(),
            "server_relpath": server.relative_to(tree).as_posix(),
            "server_sha256": core.sha256_file(server),
            "server_version": version,
            "os": platform.system().lower(),
            "arch": _ARCH_TOKENS.get(platform.machine().lower(), platform.machine().lower()),
            "installed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        (tree / INSTALL_RECORD).write_text(json.dumps(record, indent = 2), encoding = "utf-8")
        retired = _swap_in(tree, target)
        cache.finish()
        if retired is not None:
            shutil.rmtree(retired, ignore_errors = True)
    finally:
        shutil.rmtree(staging, ignore_errors = True)
        cache.close()
    installed = target / record["server_relpath"]
    print(f"audio.cpp: installed {installed}", flush = True)
    return installed


def _report_denied(exc: PermissionError, target: Path) -> int:
    try:
        in_use = _tree_in_use(target)
        kept = _intact_install(target, read_install_record(target)) is not None
    except OSError:
        in_use = kept = False
    if in_use:
        print(
            f"error: the audio.cpp runtime is in use ({exc}); stop Unsloth Studio and retry",
            file = sys.stderr,
        )
        return EXIT_BUSY
    if kept:
        # setup.sh and setup.ps1 match this line.
        print("audio.cpp: update failed; keeping the installed runtime", flush = True)
    cause = (
        " Another program, such as a virus scanner, may hold the files."
        if sys.platform == "win32"
        else ""
    )
    print(
        f"error: the audio.cpp runtime could not be installed ({exc}).{cause} "
        "Try again, or run: unsloth studio update",
        file = sys.stderr,
    )
    return EXIT_FAILED


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description = "Install a prebuilt audiocpp_server (audio.cpp).")
    p.add_argument(
        "--accelerator",
        default = None,
        type = lambda value: value.strip().lower(),
        choices = list(ACCELERATORS),
        help = "default: UNSLOTH_AUDIO_CPP_ACCELERATOR, else the installed request, else auto (detect; CPU when no bundle covers the GPU)",
    )
    p.add_argument("--install-dir", default = None)
    p.add_argument("--force", action = "store_true", help = "reinstall even when the bundle matches")
    p.add_argument("--print-asset", action = "store_true", help = "resolve and print the asset only")
    p.add_argument(
        "--published-release-tag",
        default = None,
        help = "install exactly this release of the repo (default: UNSLOTH_AUDIO_CPP_TAG, else the newest)",
    )
    p.add_argument(
        "--keep-newer",
        action = "store_true",
        help = "with --published-release-tag: keep an intact install of a newer release of the repo",
    )
    p.add_argument(
        "--full-beside",
        action = "store_true",
        help = "add the full package to a slim install, for the models the slim one cannot run",
    )
    args = p.parse_args(argv)
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    release_tag = (args.published_release_tag or "").strip() or None
    install_dir = Path(args.install_dir).expanduser() if args.install_dir else None
    accelerator = args.accelerator or _accelerator_from_env(install_dir or default_install_dir())
    try:
        if args.print_asset:
            detected = detect_accelerator() if accelerator == "auto" else None
            _, repo, release, chosen = resolve_for_request(
                accelerator, detected, token, release_tag, supply_runtime = False
            )
            print(f"{repo} {release.get('tag_name') if release else '-'} {chosen or '(none)'}")
            return EXIT_OK if chosen else EXIT_FAILED
        if args.full_beside:
            install_full_beside(install_dir)
            return EXIT_OK
        install(
            install_dir = install_dir,
            accelerator = accelerator,
            force = args.force,
            release_tag = release_tag,
            keep_newer = args.keep_newer,
        )
    except GitHubRateLimited as exc:
        print(f"error: {exc}", file = sys.stderr)
        return EXIT_FAILED
    except core.BusyInstallConflict as exc:
        print(f"error: another audio.cpp install is running ({exc})", file = sys.stderr)
        return EXIT_BUSY
    except PermissionError as exc:
        return _report_denied(exc, (install_dir or default_install_dir()).resolve())
    except (RuntimeError, OSError) as exc:
        print(f"error: {exc}", file = sys.stderr)
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
