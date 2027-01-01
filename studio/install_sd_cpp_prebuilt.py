# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, NamedTuple, Optional, Sequence

if __package__:
    from . import prebuilt_core as _core
    from .backend.utils.auth_safe import auth_safe_open
    from .backend.utils.subprocess_compat import windows_loader_error_boxes_suppressed
else:
    _STUDIO_DIR = os.path.dirname(os.path.abspath(__file__))
    if _STUDIO_DIR not in sys.path:
        sys.path.insert(0, _STUDIO_DIR)
    import prebuilt_core as _core
    from backend.utils.auth_safe import auth_safe_open
    from backend.utils.subprocess_compat import windows_loader_error_boxes_suppressed

DEFAULT_REPO = "unslothai/stable-diffusion.cpp"
UPSTREAM_FALLBACK_REPO = "leejet/stable-diffusion.cpp"
# UNSLOTH_SD_CPP_TAG overrides. The base needs every family's sd_cpp_*_marker, as some hosts use upstream.
DEFAULT_TAG = "master-982-0518b34-u948c5de"

# sha256 pins let DEFAULT_TAG install without the releases API; refresh them with the tag.
PINNED_RELEASE_ASSETS: dict[str, dict[str, str]] = {
    DEFAULT_TAG: {
        "sd-master-982-0518b34-u948c5de-bin-Darwin-macOS-arm64.zip": "ac79738dd5a10d27129b4f779ccdb4c0c86bccf2fd05886b5598ca5f10f87917",
        "sd-master-982-0518b34-u948c5de-bin-Darwin-macOS-x86_64.zip": "2f435ff51145d7d8de011e28b3f661b64445e0b9cb0c3ac51f3eab042d19218d",
        "sd-master-982-0518b34-u948c5de-bin-Linux-Ubuntu-22.04-x86_64-cuda12.zip": "5fd229e8916893c6b3927af398493007a97f841e305fb90a3a96b6a4c1e83291",
        "sd-master-982-0518b34-u948c5de-bin-Linux-Ubuntu-22.04-x86_64-cuda13.zip": "f6844069e0bc005f8e9a454de3c04b5b028e48221360731cce4d81692bcf135f",
        "sd-master-982-0518b34-u948c5de-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip": "2cc0c00b2423db7f6598af5a0e5334cac7d238dceeb4480efad9cd4d7dd1e8b6",
        "sd-master-982-0518b34-u948c5de-bin-Linux-Ubuntu-22.04-x86_64.zip": "49f4a8c8669c95e1e2130aafe0db5deae2cc22388eff8b2b068c8a2cafc85e13",
        "sd-master-982-0518b34-u948c5de-bin-Linux-Ubuntu-24.04-aarch64-cuda13.zip": "860c5cfd6f54157c7bc05ff6f4c60db825bdf2b82637d2a16b5bb508a0a213ae",
        "sd-master-982-0518b34-u948c5de-bin-Linux-Ubuntu-24.04-aarch64.zip": "48e7304f92860a16e4a921945a7aac732142b9654c5b9ff70c888a5c7b139fca",
        "sd-master-982-0518b34-u948c5de-bin-win-cpu-arm64.zip": "bce1f95960df5316611694cba88d839bc54c7f8ae7aeb52b4e597af228f52be1",
        "sd-master-982-0518b34-u948c5de-bin-win-cpu-x64.zip": "767e8ada849779adb067d1e1ac33768ed1c226954d63aae000ac6a33014a10b8",
        "sd-master-982-0518b34-u948c5de-bin-win-cuda12-x64.zip": "31736525ad07adcfc445e826b81db9a0adc39cf8cc2ae6262c3c9d97ddc27ffa",
        "sd-master-982-0518b34-u948c5de-bin-win-cuda13-x64.zip": "8b7afd70a3ef35cb9b8954dbb3b4d352d64f24cc05cdbd461b7876a0565a8f1a",
        "sd-master-982-0518b34-u948c5de-bin-win-vulkan-arm64.zip": "47c6889f38d25fb3dbeb025b55d57f95222bca41a495da18b6bc766b39b4f7d6",
        "sd-master-982-0518b34-u948c5de-bin-win-vulkan-x64.zip": "c1086b11c0abf225b510e537754e29aa5fcab9eb80c3d31ab066a57a1cb2d0d8",
        "sd-master-982-0518b34-u948c5de-linux-x64-cuda12-newer.tar.gz": "d1a2efcb0176a978ce539483619362cc487533faed2eeac66f224f36d7046f3f",
        "sd-master-982-0518b34-u948c5de-linux-x64-cuda12-older.tar.gz": "093d938b408a79575855687f68f01550b7c4f1399d6991f9d25ea23506c62ad1",
        "sd-master-982-0518b34-u948c5de-linux-x64-cuda13-newer.tar.gz": "b6b5068adb60678140b7f7363bbb6ac00c5406dd66d02ffe0aa9b0747c12682d",
        "sd-master-982-0518b34-u948c5de-linux-x64-cuda13-older.tar.gz": "f85797f0fdfb6e71ffb135aea55f3d981af9f4b0ace29225199a05bea22d595c",
        "sd-master-982-0518b34-u948c5de-windows-x64-cuda12-newer.zip": "470e765048fc79da5bf3efda56320d64fcbb02f7d638ad336dbf18d7d64aeebf",
        "sd-master-982-0518b34-u948c5de-windows-x64-cuda12-older.zip": "7b282800a45cb2467aeb72613a5ba5114c8754e4f2f986a13f2a6ab695b5ec8a",
        "sd-master-982-0518b34-u948c5de-windows-x64-cuda13-newer.zip": "87829767fca5b223c8d295c043d8660c0217583f63588700122b6bb813acc991",
        "sd-master-982-0518b34-u948c5de-windows-x64-cuda13-older.zip": "82aaf4ffad9385ef4b6832af8366e1a687b6e8990d5d041cf718cbeab97b9eb8",
        "sd-prebuilt-manifest.json": "e14da8b73a5b6bbc451f852101eb2968d39ad52c722fbbd0d52e18cd95640438",
        "sd-prebuilt-sha256.json": "3c2659c0672c75f8bd322ae04ec79259924aed4fd340e9600f8b3924c4efcb2c",
    },
}

# The oldest compute capability each CUDA line of DEFAULT_TAG has code for (GTX 900 / 10 are 5.2 / 6.1).
PINNED_CUDA_MIN_SM: dict[str, int] = {"12": 70, "13": 75}

REPO = DEFAULT_REPO

_MIRROR_ONLY_TAG_RE = re.compile(r"^master-\d+-[0-9a-f]+-u[0-9a-f]+$")

INSTALL_RECORD = ".unsloth-sd-cpp-install.json"

OWNERSHIP_MARKER = ".unsloth-studio-owned"


def accelerator_class(accelerator: Optional[str]) -> str:
    accel = (accelerator or "auto").strip().lower()
    return "cpu" if accel in ("auto", "cpu", "") else accel


def read_install_record(root: Path) -> dict:
    try:
        with open(root / INSTALL_RECORD, "r", encoding = "utf-8") as f:
            rec = json.load(f)
        return rec if isinstance(rec, dict) else {}
    except (OSError, ValueError):
        return {}


def installed_accelerator(root: Path) -> Optional[str]:
    """The memo wins unless a successful read shows the record file changed since the failed write."""
    memo = _INSTALLED_ACCELERATOR_MEMO.get(str(root))
    val = None
    if memo is not None:
        raw = _raw_install_record(root)
        if raw is None or raw == memo[1]:
            val = memo[0]
        else:
            _INSTALLED_ACCELERATOR_MEMO.pop(str(root), None)
    val = val or read_install_record(root).get("accelerator")
    return val if isinstance(val, str) and val else None


# Set only when the record could not be written, else every engine pick re-downloads.
_INSTALLED_ACCELERATOR_MEMO: dict[str, tuple[str, Optional[str]]] = {}


def _raw_install_record(root: Path) -> Optional[str]:
    """None means "cannot tell", so callers must not treat it as differing from a snapshot."""
    try:
        with open(root / INSTALL_RECORD, "r", encoding = "utf-8") as f:
            return f.read()
    except Exception:  # noqa: BLE001 -- absent / unreadable / a directory: all "cannot tell"
        return None


# Memoised with the accelerator or not at all, or a serverless install looks server-capable.
_INSTALLED_SHIPS_SERVER_MEMO: dict[str, bool] = {}
_INSTALLED_PIN_MEMO: dict[str, tuple[Optional[str], Optional[str]]] = {}
_INSTALLED_CUDA_SMS_MEMO: dict[str, tuple[Optional[list], Optional[str]]] = {}


def installed_ships_server(root: Path) -> Optional[bool]:
    """None means unknown, not serverless."""
    memo = _INSTALLED_SHIPS_SERVER_MEMO.get(str(root))
    val = memo if memo is not None else read_install_record(root).get("ships_server")
    return val if isinstance(val, bool) else None


def _write_install_record(
    root: Path,
    *,
    accelerator: str,
    repo: str,
    tag: Optional[str],
    ships_server: Optional[bool] = None,
    asset: Optional[str] = None,
    cuda_sms: Optional[list[str]] = None,
    slim: Optional[dict] = None,
) -> None:
    klass = accelerator_class(accelerator)
    # The requested pin; a fallback tag never equals it.
    rec: dict = {"accelerator": klass, "repo": repo, "tag": tag, "requested_tag": _pinned_tag()}
    if cuda_sms:
        rec["asset"] = asset
        rec["cuda_sms"] = list(cuda_sms)
    rec.update(slim or {})
    refused = _refused_slim(root)
    if refused:
        rec["slim_refused"] = refused
    if ships_server is not None:
        rec["ships_server"] = ships_server
        _INSTALLED_SHIPS_SERVER_MEMO[str(root)] = ships_server
    else:
        _INSTALLED_SHIPS_SERVER_MEMO.pop(str(root), None)
    try:
        with open(root / INSTALL_RECORD, "w", encoding = "utf-8") as f:
            json.dump(rec, f)
    except OSError as exc:
        snapshot = _raw_install_record(root)
        _INSTALLED_ACCELERATOR_MEMO[str(root)] = (klass, snapshot)
        _INSTALLED_PIN_MEMO[str(root)] = (rec["requested_tag"], snapshot)
        _INSTALLED_CUDA_SMS_MEMO[str(root)] = (rec.get("cuda_sms"), snapshot)
        print(
            f"sd-cli: WARNING could not write the install record in {root}: {exc}; "
            f"remembering {klass} for this process only",
            flush = True,
        )
    else:
        _INSTALLED_ACCELERATOR_MEMO.pop(str(root), None)
        _INSTALLED_PIN_MEMO.pop(str(root), None)
        _INSTALLED_CUDA_SMS_MEMO.pop(str(root), None)


def _repo() -> str:
    return (os.environ.get("UNSLOTH_SD_CPP_REPO") or DEFAULT_REPO).strip() or DEFAULT_REPO


def _pinned_tag() -> Optional[str]:
    """An empty string from the env override means latest (returned as None)."""
    val = os.environ.get("UNSLOTH_SD_CPP_TAG", DEFAULT_TAG).strip()
    return val or None


def install_is_stale(root: Path) -> bool:
    """True for another pin or a CUDA bundle no usable GPU matches; unknown is not stale."""
    if _full_package_requested() and read_install_record(root).get("install_kind") == "slim":
        return True
    return _pin_is_stale(root) or _cuda_coverage_is_stale(root)


def _cuda_coverage_is_stale(root: Path) -> bool:
    rec = read_install_record(root)
    sms = rec.get("cuda_sms")
    memo = _INSTALLED_CUDA_SMS_MEMO.get(str(root))
    if memo is not None:
        raw = _raw_install_record(root)
        if raw is None or raw == memo[1]:
            rec, sms = {"accelerator": "cuda", "asset": None}, memo[0]
        else:
            _INSTALLED_CUDA_SMS_MEMO.pop(str(root), None)
    if rec.get("accelerator") != "cuda" or not isinstance(sms, list) or not sms:
        return False
    # Visible GPUs only: masked cards reinstall forever; no visible GPU is unknown, not stale.
    _physical, visible = host_cuda_sms()
    missing = [sm for sm in visible if sm not in {str(v) for v in sms}]
    if missing:
        lacks = "is not used on" if rec.get("install_kind") == "slim" else "has no kernels for"
        print(
            f"sd-cli: installed {rec.get('asset') or 'CUDA bundle'} {lacks} sm_{',sm_'.join(missing)}; "
            "reinstalling for this GPU",
            flush = True,
        )
    return bool(missing)


def _pin_is_stale(root: Path) -> bool:
    want = _pinned_tag()
    if not want:
        return False
    memo = _INSTALLED_PIN_MEMO.get(str(root))
    if memo is not None:
        raw = _raw_install_record(root)
        if raw is None or raw == memo[1]:
            return memo[0] != want
        _INSTALLED_PIN_MEMO.pop(str(root), None)
    rec = read_install_record(root)
    requested = rec.get("requested_tag")
    if isinstance(requested, str) and requested:
        return requested != want
    have = rec.get("tag")
    if not isinstance(have, str) or not have:
        return False
    # Pre-requested_tag records: the mirror tag, or its upstream release.
    return have not in (want, upstream_tag_for(want))


def is_mirror_only_tag(tag: Optional[str]) -> bool:
    """A -u<id> tag exists only on the Unsloth mirror, never upstream."""
    return bool(tag) and bool(_MIRROR_ONLY_TAG_RE.match(tag))


_MIRROR_TAG_SUFFIX = re.compile(r"-u[0-9a-f]{7,}$")


def upstream_tag_for(tag: Optional[str]) -> Optional[str]:
    """Drops the mirror's fork suffix, so hosts the mirror does not build still get the pinned release."""
    if not tag:
        return tag
    return _MIRROR_TAG_SUFFIX.sub("", tag) or tag


_LINUX_ACCEL_TOKEN = {"rocm": "rocm", "vulkan": "vulkan"}
_WINDOWS_ACCEL_TOKEN = {
    "cuda": "cuda",
    "vulkan": "vulkan",
    "rocm": "rocm",
    "cpu": "avx2",
    "auto": "avx2",
}
_ACCEL_MARKERS = ("rocm", "vulkan", "cuda", "sycl", "musa")

_ARCH_TOKENS = {
    "x86_64": ("x86_64", "x64", "amd64"),
    "amd64": ("x86_64", "x64", "amd64"),
    "arm64": ("arm64", "aarch64"),
    "aarch64": ("arm64", "aarch64"),
}


def _arch_tokens(machine: str) -> tuple[str, ...]:
    return _ARCH_TOKENS.get(machine.lower(), (machine.lower(),))


def _prefer_cuda_major(names: list[str], cuda_major: Optional[str]) -> list[str]:
    """Mirror CUDA bundles load the host's cudart, so prefer a matching major; others remain as fallback."""
    if not cuda_major:
        return names
    want = f"cuda{cuda_major}"
    exact = [a for a in names if re.search(rf"{want}(?!\d)", a.lower())]
    return exact + [a for a in names if a not in exact]


def resolve_release_asset(
    asset_names: Sequence[str],
    *,
    system: str,
    machine: str,
    accelerator: str = "auto",
    cuda_major: Optional[str] = None,
) -> Optional[str]:
    system = system.lower()
    accel = accelerator.lower()
    arch = _arch_tokens(machine)
    zips = [
        a for a in asset_names if a.lower().endswith(".zip") and not a.lower().startswith("cudart")
    ]

    if system == "darwin":
        pool = [
            a
            for a in zips
            if ("darwin" in a.lower() or "macos" in a.lower()) and any(t in a.lower() for t in arch)
        ]
        return pool[0] if pool else None

    if system == "windows":
        # Filter by host arch: arm64 must not install an x64 sd-cli.
        pool = [a for a in zips if "bin-win" in a.lower() and any(t in a.lower() for t in arch)]
        if accel in ("auto", "cpu"):
            pool = [a for a in pool if not any(m in a.lower() for m in _ACCEL_MARKERS)]
        token = _WINDOWS_ACCEL_TOKEN.get(accel, accel)
        sel = [a for a in pool if token in a.lower()]
        if accel == "cuda":
            sel = _prefer_cuda_major(sel, cuda_major or "12")
        if sel:
            return sel[0]
        # Explicit GPU accelerator with no asset returns None, so the caller falls back.
        if accel in ("cuda", "vulkan", "rocm"):
            return None
        cpu = [a for a in pool if "avx2" in a.lower()]
        return cpu[0] if cpu else (pool[0] if pool else None)

    pool = [a for a in zips if "linux" in a.lower() and any(t in a.lower() for t in arch)]
    if accel in ("cuda", "vulkan", "rocm"):
        marker = _LINUX_ACCEL_TOKEN.get(accel, accel)
        sel = [a for a in pool if marker in a.lower()]
        if accel == "cuda":
            sel = _prefer_cuda_major(sel, cuda_major)
    else:
        sel = [a for a in pool if not any(m in a.lower() for m in _ACCEL_MARKERS)]
    return sel[0] if sel else None


# MiniMax-H3-Image: leejet/stable-diffusion.cpp#2324, first released in master-1088.
UPSTREAM_MARKER_FIRST_BUILD: dict[str, int] = {"MiniMax-H3-Image": 1088}

_UPSTREAM_BUILD_RE = re.compile(r"^master-(\d+)-")


def upstream_fallback_lacks_marker(marker: Optional[str], tag: Optional[str] = None) -> bool:
    first = UPSTREAM_MARKER_FIRST_BUILD.get(marker or "")
    if first is None:
        return False
    match = _UPSTREAM_BUILD_RE.match(upstream_tag_for(tag or DEFAULT_TAG) or "")
    return bool(match) and int(match.group(1)) < first


def arm64_cuda_shortfall(asset: Optional[str], cuda_major: Optional[str] = None) -> Optional[str]:
    """Static on purpose: CUDA bundles are not started before install, so they cannot be probed."""
    name = (asset or "").lower()
    if not ("linux" in name and "cuda" in name and any(t in name for t in _ARCH_TOKENS["arm64"])):
        return None
    if cuda_major and not re.search(rf"cuda{cuda_major}(?!\d)", name):
        return "CUDA 13 (NVIDIA driver 580 or newer)"
    if _llama_installer()._glibc_below_arm64_cuda():
        return "Ubuntu 24.04 or newer"
    return None


def pinned_release_ships(
    *,
    system: str,
    machine: str,
    accelerator: str,
    cuda_major: Optional[str] = None,
) -> Optional[bool]:
    tag = _pinned_tag()
    if _repo() != DEFAULT_REPO or not tag or tag not in PINNED_RELEASE_ASSETS:
        return None
    names = list(PINNED_RELEASE_ASSETS[tag])
    chosen = resolve_release_asset(names, system = system, machine = machine, accelerator = accelerator)
    return chosen is not None and not arm64_cuda_shortfall(chosen, cuda_major)


def pinned_arm64_cuda_shortfall(
    *,
    system: str,
    machine: str,
    accelerator: str,
    cuda_major: Optional[str] = None,
) -> Optional[str]:
    names = list(PINNED_RELEASE_ASSETS.get(_pinned_tag() or "") or ())
    chosen = resolve_release_asset(names, system = system, machine = machine, accelerator = accelerator)
    return arm64_cuda_shortfall(chosen, cuda_major)


_UPSTREAM_PACKAGES = {
    ("linux", "x64"): ("auto", "cpu", "vulkan", "rocm"),
    ("windows", "x64"): ("auto", "cpu", "cuda", "vulkan", "rocm"),
    ("darwin", "arm64"): ("auto", "cpu"),
}


def host_has_package(
    *,
    system: str,
    machine: str,
    accelerator: str,
    cuda_major: Optional[str] = None,
) -> Optional[bool]:
    """Whether an install can find a build for this host; None when only the release itself knows."""
    ships = pinned_release_ships(
        system = system, machine = machine, accelerator = accelerator, cuda_major = cuda_major
    )
    if ships is not False:
        return ships
    host = (system.lower(), _MANIFEST_ARCH.get(machine.lower(), machine.lower()))
    return accelerator_class(accelerator) in _UPSTREAM_PACKAGES.get(host, ())


# Per-GPU CUDA bundles follow linux_cuda_choice_from_release in install_llama_prebuilt.py.
SD_MANIFEST_ASSET = "sd-prebuilt-manifest.json"
# Overrides the detected compute capabilities, e.g. "75" or "7.5,8.9".
_CUDA_SMS_ENV = "UNSLOTH_SD_CPP_CUDA_SMS"
_MANIFEST_MAX_BYTES = 4 * 1024 * 1024
_MANIFEST_OS = {"linux": "linux", "windows": "windows"}
_MANIFEST_ARCH = {"x86_64": "x64", "amd64": "x64", "arm64": "arm64", "aarch64": "arm64"}


class CudaBundle(NamedTuple):
    """Field names match PublishedLlamaArtifact; not a dataclass, as spec loading would break it."""

    asset_name: str
    runtime_line: str
    coverage_class: str
    rank: int
    supported_sms: list[str]
    min_sm: Optional[int]
    max_sm: Optional[int]
    ptx_sms: list[str]


def cuda_bundles_from_manifest(manifest: Any, *, system: str, machine: str) -> list[CudaBundle]:
    os_token = _MANIFEST_OS.get(system.lower())
    arch_token = _MANIFEST_ARCH.get(machine.lower())
    assets = manifest.get("assets") if isinstance(manifest, dict) else None
    if not os_token or not arch_token or not isinstance(assets, list):
        return []
    out: list[CudaBundle] = []
    for raw in assets:
        if not isinstance(raw, dict) or raw.get("backend") != "cuda":
            continue
        if raw.get("os") != os_token or raw.get("arch") != arch_token:
            continue
        name, line, klass = raw.get("name"), raw.get("runtime_line"), raw.get("coverage_class")
        raw_sms, raw_ptx = raw.get("supported_sms"), raw.get("ptx_sms") or []
        if not (isinstance(raw_sms, list) and isinstance(raw_ptx, list)):
            continue
        sms = _core.normalize_compute_caps(raw_sms)
        min_sm, max_sm, rank = raw.get("min_sm"), raw.get("max_sm"), raw.get("rank")
        if not (isinstance(name, str) and isinstance(line, str) and isinstance(klass, str) and sms):
            continue
        if not (isinstance(min_sm, int) and isinstance(max_sm, int) and isinstance(rank, int)):
            continue
        out.append(
            CudaBundle(
                asset_name = name,
                runtime_line = line,
                coverage_class = klass,
                rank = rank,
                supported_sms = sms,
                min_sm = min_sm,
                max_sm = max_sm,
                ptx_sms = _core.normalize_compute_caps(raw_ptx),
            )
        )
    return out


def _jit_covers(bundle: CudaBundle, host_sms: Sequence[str]) -> bool:
    """Host SM needs SASS or PTX at or below it; only for cards no bundle covers natively."""
    supported = set(bundle.supported_sms)
    return all(
        (sm in supported and bundle.min_sm <= int(sm) <= bundle.max_sm)
        or any(int(p) <= int(sm) for p in bundle.ptx_sms)
        for sm in host_sms
    )


def select_cuda_bundles(
    bundles: Sequence[CudaBundle],
    asset_names: Sequence[str],
    *,
    cuda_major: Optional[str],
    host_sms: Sequence[str],
) -> tuple[list[CudaBundle], list[str]]:
    """Unknown SMs get portable only; uncovered newer cards use PTX JIT; an empty result keeps the name pick."""
    line = f"cuda{cuda_major or '12'}"
    present = set(asset_names)
    host_sms = _core.normalize_compute_caps(host_sms)
    log = [f"sd_cuda_selection: runtime_line={line} detected_sms={','.join(host_sms) or 'unknown'}"]
    native: list[CudaBundle] = []
    portable: list[CudaBundle] = []
    jit: list[CudaBundle] = []
    for b in bundles:
        if b.runtime_line != line:
            continue
        if b.asset_name not in present:
            log.append(f"sd_cuda_selection: reject {b.asset_name} missing asset")
            continue
        if not host_sms:
            if b.coverage_class == "portable":
                portable.append(b)
            else:
                log.append(
                    f"sd_cuda_selection: reject {b.asset_name} reason=unknown_compute_caps_prefer_portable"
                )
            continue
        if _core.artifact_covers_sms(b, host_sms):
            (portable if b.coverage_class == "portable" else native).append(b)
            log.append(
                f"sd_cuda_selection: accept {b.asset_name} coverage_class={b.coverage_class} "
                f"coverage={b.min_sm}-{b.max_sm}"
            )
        elif _jit_covers(b, host_sms):
            jit.append(b)
            log.append(
                f"sd_cuda_selection: jit-only {b.asset_name} ptx={','.join(b.ptx_sms)} "
                f"coverage={b.min_sm}-{b.max_sm}"
            )
        else:
            log.append(
                f"sd_cuda_selection: reject {b.asset_name} coverage={b.min_sm}-{b.max_sm} "
                f"supported={','.join(b.supported_sms)}"
            )
    by_coverage = lambda b: (_core.sm_range(b), b.rank, b.max_sm or 0)  # noqa: E731
    attempts = sorted(native, key = by_coverage)[:1] + sorted(portable, key = lambda b: b.rank)[:1]
    if not attempts and jit:
        # Newest-PTX family and portable only; an older family's PTX would lose newer kernels.
        newest_ptx = lambda b: (-max(map(int, b.ptx_sms), default = 0), by_coverage(b))  # noqa: E731
        best = min(newest_ptx(b)[0] for b in jit)
        attempts = sorted(
            (b for b in jit if b.coverage_class != "portable" and newest_ptx(b)[0] == best),
            key = newest_ptx,
        )[:1]
        attempts += sorted((b for b in jit if b.coverage_class == "portable"), key = newest_ptx)[:1]
        log.append("sd_cuda_selection: no bundle lists these SMs; using PTX JIT")
    log.append(
        "sd_cuda_selection: attempt_order=" + (",".join(b.asset_name for b in attempts) or "none")
    )
    return attempts, log


def _sms_from_env() -> Optional[tuple[list[str], list[str]]]:
    raw = (os.environ.get(_CUDA_SMS_ENV) or "").strip()
    if not raw:
        return None
    sms = _core.normalize_compute_caps(t for t in re.split(r"[ ,;]+", raw) if t)
    return sms, sms


_HOST_CACHE: list[Any] = []


def _llama_installer() -> Any:
    if __package__:
        from . import install_llama_prebuilt as llama
    else:
        import install_llama_prebuilt as llama  # type: ignore[no-redef]
    return llama


def _detected_host() -> Any:
    if not _HOST_CACHE:
        try:
            _HOST_CACHE.append(_llama_installer().detect_host())
        except Exception as exc:  # noqa: BLE001
            print(f"sd-cli: NVIDIA card and driver detection failed ({exc})", flush = True)
            _HOST_CACHE.append(None)
    return _HOST_CACHE[0]


def host_cuda_sms() -> tuple[list[str], list[str]]:
    """Returns (all physical GPUs' SMs, visible GPUs' SMs); ([], []) when unknown."""
    override = _sms_from_env()
    if override is not None:
        return override
    host = _detected_host()
    if host is None:
        return [], []
    visible = _core.normalize_compute_caps(host.compute_caps)
    return _core.normalize_compute_caps(list(host.physical_compute_caps) + visible), visible


def pinned_cuda_needs_newer_driver() -> bool:
    """Pinned CUDA builds fail below CUDA 12.4 with "device kernel image is invalid"; an unknown driver is False."""
    if _repo() != DEFAULT_REPO or _pinned_tag() != DEFAULT_TAG:
        return False
    host = _detected_host()
    return host is not None and _core.driver_below_cuda_prebuilt_floor(host)


def pinned_cuda_lacks_host(cuda_major: Optional[str] = None) -> bool:
    """True when no usable NVIDIA GPU here can run the pinned CUDA build; unknown GPUs and other pins are False."""
    if _repo() != DEFAULT_REPO or _pinned_tag() != DEFAULT_TAG:
        return False
    floor = PINNED_CUDA_MIN_SM.get(cuda_major or "12")
    _physical, visible = host_cuda_sms()
    return bool(floor and visible) and all(int(sm) < floor for sm in visible)


def _fetch_manifest(release: dict, *, timeout: float = 30.0) -> Optional[dict]:
    asset = next(
        (a for a in (release.get("assets") or []) if a.get("name") == SD_MANIFEST_ASSET), None
    )
    if asset is None or not asset.get("browser_download_url"):
        return None
    try:
        return _read_manifest(
            asset["browser_download_url"], timeout = timeout, digest = asset.get("digest")
        )
    except Exception as exc:  # noqa: BLE001 -- any manifest failure -> the pre-split pick
        print(f"sd-cli: {SD_MANIFEST_ASSET} unusable ({exc}); picking by asset name", flush = True)
        return None


def _read_manifest(
    url: str,
    *,
    timeout: float,
    digest: Optional[str] = None,
) -> Optional[dict]:
    req = urllib.request.Request(url, headers = {"User-Agent": "unsloth-sd-cpp-installer"})
    with urllib.request.urlopen(req, timeout = timeout) as resp:  # noqa: S310
        data = resp.read(_MANIFEST_MAX_BYTES + 1)
    if len(data) > _MANIFEST_MAX_BYTES:
        raise ValueError("manifest too large")
    algo, _, want = (digest or "").partition(":")
    if algo.lower() == "sha256" and want and hashlib.sha256(data).hexdigest() != want.lower():
        raise ValueError("sha256 mismatch")
    payload = json.loads(data.decode("utf-8"))
    return payload if isinstance(payload, dict) else None


_SELECTED_CUDA_SMS: dict[str, list[str]] = {}


def _resolve_cuda_bundle(
    release: dict, names: Sequence[str], *, system: str, machine: str, cuda_major: Optional[str]
) -> Optional[str]:
    if SD_MANIFEST_ASSET not in names:
        return None
    if not any(n.endswith(".tar.gz") or "-x64-cuda" in n for n in names):
        return None
    bundles = cuda_bundles_from_manifest(
        _fetch_manifest(release) or {}, system = system, machine = machine
    )
    if not bundles:
        return None
    physical, visible = host_cuda_sms()
    attempts, log = select_cuda_bundles(bundles, names, cuda_major = cuda_major, host_sms = physical)
    if visible != physical:
        # Try covering every card, including masked ones, first, as llama.cpp does.
        more, more_log = select_cuda_bundles(
            bundles, names, cuda_major = cuda_major, host_sms = visible
        )
        attempts += [b for b in more if b not in attempts]
        log += more_log
    for line in log:
        print(line, file = sys.stderr, flush = True)
    if not attempts:
        return None
    chosen = attempts[0]
    _SELECTED_CUDA_SMS[chosen.asset_name] = _core.normalize_compute_caps(
        list(chosen.supported_sms) + (physical if _jit_covers(chosen, physical) else visible)
    )
    return chosen.asset_name


def _tar_gz_to_zip(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:gz") as tf, zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED) as zf:
        for m in tf:
            name = m.name
            parts = PurePosixPath(name).parts
            if name.startswith("/") or "\\" in name or ".." in parts or PureWindowsPath(name).drive:
                raise RuntimeError(f"archive {archive.name} has an unsafe member path: {name!r}")
            if m.isdir():
                continue
            if not m.isfile():
                raise RuntimeError(f"archive {archive.name} has a non-regular member: {name!r}")
            info = zipfile.ZipInfo(name, date_time = (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | (m.mode & 0o777)) << 16
            src = tf.extractfile(m)
            if src is None:
                raise RuntimeError(f"archive {archive.name}: cannot read {name!r}")
            with src, zf.open(info, "w", force_zip64 = True) as out:
                shutil.copyfileobj(src, out, 1 << 20)


_API_BASE = "https://api.github.com"
# Marks a PINNED_RELEASE_ASSETS release, whose direct URLs the API never confirmed.
_SHIPPED_KEY = "_unsloth_shipped_asset_list"


def _pinned_release_offline(repo: str, tag: Optional[str]) -> Optional[dict]:
    assets = PINNED_RELEASE_ASSETS.get(tag or "") if repo == DEFAULT_REPO else None
    if not assets:
        return None
    return {
        "tag_name": tag,
        _SHIPPED_KEY: True,
        "assets": [
            {
                "name": name,
                "browser_download_url": f"https://github.com/{repo}/releases/download/{tag}/{name}",
                "digest": f"sha256:{digest}",
            }
            for name, digest in assets.items()
        ],
    }


def _fetch_release(
    tag: Optional[str] = None,
    *,
    repo: Optional[str] = None,
    token: Optional[str] = None,
    timeout: float = 30.0,
    allow_latest: bool = True,
) -> Optional[dict]:
    """A missing tag with allow_latest=False returns None, so the same pin is tried on another repo."""
    repo = repo or _repo()
    token = token or os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")

    def _get(url: str) -> dict:
        req = urllib.request.Request(url, headers = {"Accept": "application/vnd.github+json"})
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with auth_safe_open(req, timeout = timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    base = f"{_API_BASE}/repos/{repo}/releases"
    if tag:
        try:
            return _get(f"{base}/tags/{tag}")
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            if not allow_latest:
                return None
            print(
                f"sd-cli: pinned tag {tag} not found on {repo}; falling back to latest", flush = True
            )
    return _get(f"{base}/latest")


def _fetch_latest_release(*, token: Optional[str] = None, timeout: float = 30.0) -> dict:
    return _fetch_release(None, token = token, timeout = timeout)


class GitHubRateLimited(RuntimeError):
    pass


def _is_rate_limited(exc: BaseException) -> bool:
    """Mirrors freshness_flow.rate_limit_wait, which this stdlib-only installer cannot import."""
    code = getattr(exc, "code", None)
    if code == 429:
        return True
    if code != 403:
        return False
    headers = getattr(exc, "headers", None) or {}
    if (
        str(headers.get("Retry-After") or "").strip()
        or str(headers.get("X-RateLimit-Remaining") or "").strip() == "0"
    ):
        return True
    try:
        body = exc.read(2048).decode("utf-8", errors = "replace").lower()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - an unreadable body names nothing
        return False
    return "rate limit" in body or "abuse detection" in body


def _api_unavailable(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    if isinstance(exc, urllib.error.HTTPError) or isinstance(code, int):
        return code in (403, 429) or (isinstance(code, int) and code >= 500)
    return isinstance(
        exc,
        (
            urllib.error.URLError,
            OSError,
            TimeoutError,
            ConnectionError,
            http.client.HTTPException,
            json.JSONDecodeError,
        ),
    )


def _rate_limit_message() -> str:
    hint = (
        ""
        if (os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN"))
        else "; set GH_TOKEN or GITHUB_TOKEN to lift the 60 requests/hour unauthenticated limit"
    )
    return f"GitHub API is rate limiting release lookups{hint}"


def _verify_sha256(path: Path, expected_digest: Optional[str]) -> None:
    """If the release publishes no digest, warn and proceed."""
    if not expected_digest:
        print(f"sd-cli: WARNING no digest for {path.name}; cannot verify integrity", flush = True)
        return
    algo, _, want = expected_digest.partition(":")
    if algo.lower() != "sha256" or not want:
        print(
            f"sd-cli: WARNING unrecognised digest {expected_digest!r}; skipping check", flush = True
        )
        return
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if got != want.lower():
        raise RuntimeError(f"sha256 mismatch for {path.name}: expected {want.lower()}, got {got}")


def default_install_dir() -> Path:
    home = (os.environ.get("UNSLOTH_STUDIO_HOME") or os.environ.get("STUDIO_HOME") or "").strip()
    legacy = Path.home() / ".unsloth" / "stable-diffusion.cpp"
    if not home:
        return legacy
    root = Path(home).expanduser()
    legacy_studio = Path.home() / ".unsloth" / "studio"
    try:
        root = root.resolve()
        is_legacy = root == legacy_studio.resolve()
    except (OSError, ValueError):
        root = root.absolute()
        is_legacy = root == legacy_studio
    return legacy if is_legacy else root / "stable-diffusion.cpp"


def _make_executable(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _locate_sd_cli(root: Path) -> Optional[Path]:
    name = "sd-cli.exe" if sys.platform == "win32" else "sd-cli"
    for p in root.rglob(name):
        if p.is_file():
            return p
    return None


class SupersededBinaryError(RuntimeError):
    """The tree is half-replaced, so ensure_* must not memo this as a failed upgrade, only retry."""


def _binary_names() -> tuple[str, ...]:
    suffix = ".exe" if sys.platform == "win32" else ""
    return (f"sd-cli{suffix}", f"sd-server{suffix}")


def _binary_key(path: Path) -> Path:
    """Resolve parents only: a symlinked leaf or directory must still match its archive member."""
    p = Path(os.path.abspath(path))
    return Path(os.path.realpath(p.parent)) / p.name


def _archive_binary_paths(zf: zipfile.ZipFile, target: Path) -> set[Path]:
    """Lexical paths from the member list; extraction can change what resolving them would mean."""
    names = _binary_names()
    out: set[Path] = set()
    for member in zf.namelist():
        if member.rsplit("/", 1)[-1] in names:
            out.add(Path(os.path.abspath(target / member)))
    return out


def _tree_has_binaries(root: Path) -> bool:
    """Call before extraction; afterwards this can't tell old binaries from new."""
    for name in _binary_names():
        for found in root.rglob(name):
            if found.is_file():
                return True
    return False


def _discard_superseded_binaries(root: Path, supplied: set[Path]) -> None:
    """Extraction merges trees, and a stale binary in build/bin would win the layout search."""
    names = _binary_names()
    # Resolved after extraction, which may have replaced a directory symlink.
    keys = {_binary_key(p) for p in supplied}
    for name in names:
        for found in sorted(root.rglob(name)):
            if not found.is_file() or _binary_key(found) in keys:
                continue
            try:
                found.unlink()
            except OSError as exc:
                raise SupersededBinaryError(
                    f"could not remove the superseded binary {found}: {exc}. It was not written by "
                    f"this bundle, and leaving it would keep serving the previous accelerator."
                ) from exc
            print(f"removed a superseded binary -> {found}", flush = True)


_LIBRARY_RE = re.compile(r"\.(?:dll|dylib|so(?:\.\d+)*)$", re.IGNORECASE)


def _library_stamps(root: Path) -> dict[Path, tuple[int, int, int]]:
    stamps = {}
    for path in root.rglob("*"):
        if not _LIBRARY_RE.search(path.name):
            continue
        try:
            info = path.lstat()
        except OSError:
            continue
        if not stat.S_ISDIR(info.st_mode):
            stamps[path] = (info.st_mtime_ns, info.st_size, info.st_ino)
    return stamps


def _discard_superseded_libraries(
    root: Path, before: dict[Path, tuple[int, int, int]], supplied: list[str]
) -> None:
    """Libraries only the previous bundle had. Best effort, nothing loads them."""
    now = _library_stamps(root)
    keys = {_binary_key(root / name) for name in supplied if _LIBRARY_RE.search(name)}
    freed = 0
    for path, stamp in before.items():
        if now.get(path) != stamp or _binary_key(path) in keys:
            continue
        try:
            path.unlink()
        except OSError:
            continue
        freed += stamp[1]
    if freed:
        print(f"removed the previous build's libraries ({freed >> 20} MiB)", flush = True)


def _locate_sd_server(root: Path) -> Optional[Path]:
    name = "sd-server.exe" if sys.platform == "win32" else "sd-server"
    for p in root.rglob(name):
        if p.is_file():
            return p
    return None


def _download(
    url: str,
    dest: Path,
    *,
    timeout: float = 300.0,
    check_cancelled: Optional[Callable[[], None]] = None,
) -> None:
    import shutil
    import time

    last: Optional[BaseException] = None
    start = time.monotonic()
    for attempt in range(_DOWNLOAD_ATTEMPTS):
        if attempt:
            if time.monotonic() - start >= timeout:
                break
            time.sleep(_DOWNLOAD_BACKOFF_S * (2 ** (attempt - 1)))
        if check_cancelled is not None:
            check_cancelled()
        req = urllib.request.Request(url, headers = {"User-Agent": "unsloth-sd-cpp-installer"})
        try:
            with urllib.request.urlopen(req, timeout = timeout) as resp, open(dest, "wb") as f:  # noqa: S310
                if check_cancelled is None:
                    shutil.copyfileobj(resp, f)
                else:
                    # read1 returns what has arrived, so a slow line does not delay the check.
                    while chunk := resp.read1(256 * 1024):
                        f.write(chunk)
                        check_cancelled()
            return
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                raise
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
        print(
            f"download of {url} failed ({last}); attempt {attempt + 1} of {_DOWNLOAD_ATTEMPTS}",
            flush = True,
        )
    assert last is not None
    raise last


_DOWNLOAD_ATTEMPTS = 4
_DOWNLOAD_BACKOFF_S = 2.0
_STALE_LEFTOVER_SECONDS = 24 * 60 * 60


# PATH_MAX: a larger link payload is a decompression bomb.
_MAX_LINK_TARGET_BYTES = 4096

# ELOOP limit: 40 on Linux, 32 on macOS.
_MAX_LINK_DEPTH = 32 if sys.platform == "darwin" else 40


# create_system values with Unix st_mode in external_attr (Info-ZIP, Apple ditto).
_UNIX_CREATORS = (3, 19)


def _is_symlink_member(member: zipfile.ZipInfo) -> bool:
    return member.create_system in _UNIX_CREATORS and stat.S_ISLNK(member.external_attr >> 16)


def _checked_link_target(
    zf: zipfile.ZipFile, member: zipfile.ZipInfo, dest: Path, base: Path
) -> str:
    if member.file_size > _MAX_LINK_TARGET_BYTES:
        raise RuntimeError(f"oversized symlink target in archive: {member.filename!r}")
    link_target = zf.read(member).decode("utf-8", "surrogateescape")
    unsafe = (
        # Shape first: resolve() raises ValueError on a NUL.
        not link_target
        or "\x00" in link_target
        or PurePosixPath(link_target).is_absolute()
        or bool(PureWindowsPath(link_target).drive)
    )
    if not unsafe:
        resolved = (dest.parent / link_target).resolve()
        # Lexical self-check: dest may already be a correct link to this target.
        unsafe = os.path.normpath(dest.parent / link_target) == os.path.normpath(dest) or (
            resolved != base and base not in resolved.parents
        )
    if unsafe:
        raise RuntimeError(f"unsafe symlink in archive: {member.filename!r} -> {link_target!r}")
    return link_target


def _plan_resolve(
    path: Path,
    base: Path,
    replaced: set[str],
    archive: dict,
    depth: int = 0,
) -> Path:
    """Resolves `path` as the tree will be after extraction, not as it is on disk now."""
    if path == base or base not in path.parents:
        return path
    if depth > _MAX_LINK_DEPTH:
        raise RuntimeError(f"symlink cycle in archive: {str(path.relative_to(base))!r}")
    cur = base
    for part in path.relative_to(base).parts:
        cur = cur / part
        target = archive.get(str(cur))
        if target is not None:
            cur = _plan_resolve(
                Path(os.path.normpath(cur.parent / target)), base, replaced, archive, depth + 1
            )
        elif str(cur) not in replaced and cur.is_symlink():
            cur = Path(os.path.realpath(cur))
    return cur


def _plan_key(dest: Path, base: Path, replaced: set[str], archive: dict) -> Path:
    """Resolve only the parents: the final component is the link about to be created."""
    if dest == base or base not in dest.parents:
        return dest
    return _plan_resolve(dest.parent, base, replaced, archive) / dest.name


def _safe_extractall(zf: zipfile.ZipFile, target: Path) -> None:
    """Zip-Slip guard; recreates symlinks, which zipfile would flatten into broken lib*.so files."""
    base = target.resolve()
    # A link at these would make _write_install_record overwrite its target.
    reserved = {base / INSTALL_RECORD, base / OWNERSHIP_MARKER}
    links: list[tuple[Path, str, zipfile.ZipInfo]] = []
    plain: list[zipfile.ZipInfo] = []
    written: list[tuple[Path, str]] = []
    for member in zf.infolist():
        # extractall drops '..' without cancelling the prior component, so do not normalise.
        if ".." in PurePosixPath(member.filename).parts:
            raise RuntimeError(f"unsafe path in archive: {member.filename!r}")
        dest = Path(os.path.normpath(base / member.filename))
        checked = dest.resolve()
        if (dest != base and base not in dest.parents) or (
            checked != base and base not in checked.parents
        ):
            raise RuntimeError(f"unsafe path in archive: {member.filename!r}")
        written.append((dest, member.filename))
        if _is_symlink_member(member):
            links.append((dest, _checked_link_target(zf, member, dest, base), member))
        else:
            plain.append(member)
    link_dests = {d for d, _, _ in links}
    for dest, filename in written:
        for parent in dest.parents:
            if parent == base:
                break
            if parent in link_dests:
                raise RuntimeError(
                    f"unsafe path in archive: {filename!r} is under a symlink member"
                )
    replaced = {str(d) for d, _ in written}
    archive = {str(d): t for d, t, _ in links}
    replaced |= {str(_plan_key(d, base, replaced, archive)) for d, _ in written}
    # Compare landing points, not member paths: an existing alias -> . aliases the record.
    keys = {str(d): _plan_key(d, base, replaced, archive) for d, _, _ in links}
    for dest, link_target, member in links:
        key = keys[str(dest)]
        if key in reserved:
            raise RuntimeError(f"symlink at a reserved installer path: {member.filename!r}")
        landing = _plan_resolve(
            Path(os.path.normpath(key.parent / link_target)), base, replaced, archive
        )
        if landing in reserved:
            raise RuntimeError(f"symlink onto a reserved installer path: {member.filename!r}")
        if key.is_dir() and not key.is_symlink():
            raise RuntimeError(f"symlink member collides with a directory: {member.filename!r}")
    by_dest = {str(keys[str(d)]): t for d, t, _ in links}
    for dest, _, member in links:
        seen, cur, hops = set(), str(keys[str(dest)]), 0
        while cur not in seen:
            seen.add(cur)
            if cur in by_dest:
                nxt = by_dest[cur]
            elif cur not in replaced and os.path.islink(cur):
                nxt = os.readlink(cur)
            else:
                break
            hops += 1
            if hops > _MAX_LINK_DEPTH:
                raise RuntimeError(f"symlink chain too deep in archive: {member.filename!r}")
            nxt = Path(os.path.normpath(os.path.join(os.path.dirname(cur), nxt)))
            # a -> a/x never repeats a node but still loops.
            if Path(cur) in nxt.parents:
                raise RuntimeError(f"symlink cycle in archive: {member.filename!r}")
            cur = str(_plan_key(nxt, base, replaced, archive))
        else:
            raise RuntimeError(f"symlink cycle in archive: {member.filename!r}")
    # Probe symlink support before any write (exFAT, SMB refuse links).
    if links:
        base.mkdir(parents = True, exist_ok = True)
        # Sweep stale probes and use a unique name: EEXIST would read as no symlink support.
        for stale in base.glob(".unsloth-symlink-probe-*"):
            try:
                stale.unlink()
            except OSError:
                pass
        probe = base / f".unsloth-symlink-probe-{os.getpid()}-{os.urandom(4).hex()}"
        try:
            probe.symlink_to(".")
        except OSError as exc:
            if sys.platform != "win32":
                raise RuntimeError(f"this filesystem cannot store symlinks: {exc}") from exc
        else:
            probe.unlink(missing_ok = True)
    for dest, _ in written:
        if dest.is_symlink():
            dest.unlink()
    _set_shared_files_aside(base, [dest for dest, _ in written])
    zf.extractall(target, members = plain)
    for dest, link_target, member in links:
        # Re-resolved here: an earlier member can turn this parent into a link outside base.
        parent = Path(os.path.realpath(dest.parent))
        resolved = (dest.parent / link_target).resolve()
        if (parent != base and base not in parent.parents) or (
            resolved != base and base not in resolved.parents
        ):
            raise RuntimeError(f"unsafe symlink in archive: {member.filename!r} -> {link_target!r}")
        if dest.is_dir() and not dest.is_symlink():
            raise RuntimeError(f"symlink member collides with a directory: {member.filename!r}")
        dest.parent.mkdir(parents = True, exist_ok = True)
        if dest.is_symlink() or dest.exists():
            dest.unlink()
        try:
            dest.symlink_to(link_target)
        except OSError as exc:
            # Windows assets ship plain files, so flattening is safe there.
            if sys.platform != "win32":
                raise RuntimeError(
                    f"could not restore the symlink {member.filename!r}: {exc}"
                ) from exc
            # Assumes no Windows asset ships a symlink member; revisit if that changes.
            zf.extract(member, target)


KEPT_ARCHIVES = "kept-archives"


def _unlink_if_possible(*paths: Path) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok = True)
        except OSError:
            pass


def _link_or_copy(source: Path, dest: Path) -> None:
    dest.unlink(missing_ok = True)
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)


def _take_kept_archive(kept: Optional[Path], dest: Path, digest: Optional[str]) -> bool:
    source = kept / dest.name if kept is not None and digest else None
    if source is None or not source.is_file():
        return False
    try:
        _link_or_copy(source, dest)
        _verify_sha256(dest, digest)
    except (OSError, RuntimeError) as exc:
        print(f"sd-cli: the kept {dest.name} cannot be used ({exc})", flush = True)
        _unlink_if_possible(source, dest)
        return False
    print(f"sd-cli: using the kept {dest.name}", flush = True)
    return True


def _keep_archive(kept: Optional[Path], archive: Path, digest: Optional[str]) -> None:
    if kept is None or not digest or (kept / archive.name).is_file():
        return
    part = kept / (archive.name + ".part")
    try:
        kept.mkdir(exist_ok = True)
        _link_or_copy(archive, part)
        os.replace(part, kept / archive.name)
    except OSError as exc:
        print(f"sd-cli: could not keep {archive.name} ({exc})", flush = True)
        _unlink_if_possible(part)


def _drop_kept_archives(kept: Path, release: Optional[dict]) -> None:
    names = {asset["name"] for asset in (release or {}).get("assets", [])}
    try:
        for path in kept.iterdir() if kept.is_dir() and not kept.is_symlink() else ():
            if path.name not in names:
                path.unlink(missing_ok = True)
        if not names and kept.is_dir():
            kept.rmdir()
    except OSError:
        pass


def _maybe_fetch_windows_cudart(
    release: dict,
    chosen: str,
    target: Path,
    kept: Optional[Path] = None,
) -> None:
    if platform.system().lower() != "windows" or "cuda" not in chosen.lower():
        return
    cudart = next(
        (
            a
            for a in release.get("assets", [])
            if a["name"].lower().startswith("cudart") and "win" in a["name"].lower()
        ),
        None,
    )
    if cudart is None:
        return
    dest = target / cudart["name"]
    print(f"downloading CUDA runtime {cudart['name']} ...", flush = True)
    try:
        if not _take_kept_archive(kept, dest, cudart.get("digest")):
            _download(cudart["browser_download_url"], dest)
        # Verify before extracting: these DLLs load into sd-cli.exe.
        _verify_sha256(dest, cudart.get("digest"))
        _keep_archive(kept, dest, cudart.get("digest"))
        with zipfile.ZipFile(dest) as zf:
            _safe_extractall(zf, target)
    finally:
        dest.unlink(missing_ok = True)


class UnrunnableBuildError(RuntimeError):
    def __init__(self, message: str, *, accelerator: str, asset: str, tag: Optional[str]) -> None:
        super().__init__(message)
        self.accelerator = accelerator
        self.asset = asset
        self.tag = tag


# Windows NTSTATUS exits of a process the loader killed before main(): it prints nothing.
_WINDOWS_LOADER_FAILURES = {
    0xC0000135: "a DLL it imports was not found",  # STATUS_DLL_NOT_FOUND
    0xC0000139: "a DLL it imports is the wrong build",  # STATUS_ENTRYPOINT_NOT_FOUND
    0xC0000142: "a DLL it imports failed to initialise",  # STATUS_DLL_INIT_FAILED
}
# glibc elf/dl-version.c exits before main without the shared-libraries error prefix.
_POSIX_LOADER_MARKERS = (
    "error while loading shared libraries",
    "Library not loaded",
    "' not found (required by ",
)


def verify_install_enabled() -> bool:
    raw = (os.environ.get("UNSLOTH_SD_CPP_VERIFY_INSTALL", "1") or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def loader_refusal(returncode: Optional[int], output: str = "") -> Optional[str]:
    """Any exit after reaching main counts as starting; sd-cli may exit 1 on --help."""
    if returncode is None:
        return None
    code = returncode + (1 << 32) if returncode < 0 else returncode
    if code in _WINDOWS_LOADER_FAILURES:
        return f"{_WINDOWS_LOADER_FAILURES[code]} (exit 0x{code:08X})"
    text = output or ""
    if any(marker in text for marker in _POSIX_LOADER_MARKERS):
        line = next(
            (ln.strip() for ln in text.splitlines() if any(m in ln for m in _POSIX_LOADER_MARKERS)),
            "",
        )
        return f"the dynamic loader refused it: {line}"[:400]
    return None


HIP_SDK_URL = "https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html"


def _rocm_version_key(name: str) -> tuple:
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in name.split("."))


def windows_hip_sdk_bin_dirs() -> list[str]:
    roots = [os.environ.get("HIP_PATH"), os.environ.get("ROCM_PATH")]
    base = Path(os.environ.get("ProgramFiles") or r"C:\Program Files") / "AMD" / "ROCm"
    try:
        roots.extend(
            str(p)
            for p in sorted(base.iterdir(), key = lambda p: _rocm_version_key(p.name), reverse = True)
        )
    except OSError:
        pass
    dirs: list[str] = []
    for root in roots:
        root = (root or "").strip().strip('"')
        if not root:
            continue
        bindir = os.path.join(root, "bin")
        # The 7 in amdhip64_7.dll is the HIP ABI, not the ROCm release: a 6.x hipblas.dll binds amdhip64_6.dll.
        if bindir not in dirs and all(
            os.path.isfile(os.path.join(bindir, dll)) for dll in ("hipblas.dll", "amdhip64_7.dll")
        ):
            dirs.append(bindir)
    return dirs


def hip_sdk_dirs_for_bundle(bindir: Path | str) -> list[str]:
    bindir = Path(bindir)
    if not (bindir / "amdhip64_7.dll").is_file() or (bindir / "hipblas.dll").is_file():
        return []
    return windows_hip_sdk_bin_dirs()


def _probe_env(binary: Path) -> dict:
    env = dict(os.environ)
    if sys.platform == "win32":
        var = "PATH"
    elif sys.platform == "darwin":
        var = "DYLD_LIBRARY_PATH"
    else:
        var = "LD_LIBRARY_PATH"
    existing = env.get(var, "")
    parts = [
        str(binary.parent),
        *([existing] if existing else []),
        *hip_sdk_dirs_for_bundle(binary.parent),
    ]
    env[var] = os.pathsep.join(parts)
    return env


def _windows_error_mode_suppressed():
    # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
    return windows_loader_error_boxes_suppressed(0x0001 | 0x0002 | 0x8000)


def _run_probe(
    binary: Path,
    arg: str,
    env: dict,
    timeout: float = 30.0,
) -> Any:
    import subprocess

    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with _windows_error_mode_suppressed():
        return subprocess.run(
            [str(binary), arg],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = timeout,
            env = env,
            stdin = subprocess.DEVNULL,
            **kwargs,
        )


def probe_binary_starts(binary: Path, *, timeout: float = 30.0) -> Optional[str]:
    try:
        proc = _run_probe(binary, "--help", _probe_env(binary), timeout)
    except Exception:  # noqa: BLE001 -- not exec-able / timeout: no verdict either way
        return None
    return loader_refusal(proc.returncode, (proc.stdout or "") + (proc.stderr or ""))


# GGML_BACKEND_DL: sd-cli silently uses CPU without its Vulkan module; probe it on Vulkan builds only.
_VULKAN_MODULES = ("libggml-vulkan.so", "ggml-vulkan.dll")


def _arm64_cli_loaded_vulkan(module: Path, timeout: float) -> bool:
    """An emulated x64 Python cannot load an ARM64 DLL. Ask the sibling native CLI."""
    import subprocess
    import sysconfig

    if (
        sys.platform != "win32"
        or platform.machine().lower() not in ("arm64", "aarch64")
        or sysconfig.get_platform() != "win-amd64"
        or module.name.lower() != "ggml-vulkan.dll"
    ):
        return False
    cli = module.with_name("sd-cli.exe")
    if not cli.is_file():
        return False
    try:
        with _windows_error_mode_suppressed():
            result = subprocess.run(
                [str(cli.absolute()), "--list-devices"],
                capture_output = True,
                encoding = "utf-8",
                errors = "replace",
                stdin = subprocess.DEVNULL,
                timeout = timeout,
                env = _probe_env(cli),
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        if result.returncode:
            return False
        # CPU-only discovery can also succeed. Require this exact plugin, never a PATH copy.
        prefix = "load_backend: loaded Vulkan backend from "
        for line in (result.stdout + "\n" + result.stderr).splitlines():
            if line.startswith(prefix):
                loaded = Path(line[len(prefix) :].strip())
                if loaded.is_absolute() and loaded.samefile(module):
                    return True
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False
    return False


def probe_module_loads(module: Path, *, timeout: float = 30.0) -> Optional[str]:
    import subprocess

    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    # Windows: winmode 8 searches PATH like ggml's LoadLibraryW; ctypes' default refuses working modules.
    code = (
        "import ctypes, sys\n"
        "try:\n"
        "    ctypes.CDLL(sys.argv[1], **({'winmode': 8} if sys.platform == 'win32' else {}))\n"
        "except OSError as e:\n"
        # 193: an ARM64 module under an x64 Python, which sd-cli itself can load, or a damaged file.
        "    if getattr(e, 'winerror', 0) == 193:\n"
        "        with open(sys.argv[1], 'rb') as f: head = f.read(4096)\n"
        "        pe = int.from_bytes(head[60:64], 'little')\n"
        "        if head[pe:pe + 6] == b'PE\\0\\0\\x64\\xaa': sys.exit(0)\n"
        "    print(e); sys.exit(3)\n"
    )
    try:
        with _windows_error_mode_suppressed():
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code, os.path.abspath(module)],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = timeout,
                env = _probe_env(module),
                stdin = subprocess.DEVNULL,
                **kwargs,
            )
    except Exception:  # noqa: BLE001
        return None
    if proc.returncode != 3:
        return None
    line = ((proc.stdout or "").strip().splitlines() or ["refused"])[-1]
    if "[WinError 193]" in line and _arm64_cli_loaded_vulkan(module, timeout):
        return None
    return f"the dynamic loader refused it: {line}"[:400]


def _should_verify(chosen: str) -> bool:
    """Skip CUDA: its runtime is added at spawn, so a bare probe would refuse a working build."""
    return verify_install_enabled() and "cuda" not in chosen.lower()


def _remove_stale_leftovers(target: Path) -> None:
    """Removes day-old leftovers; installs share no lock file, so age is the only guard."""
    cutoff = time.time() - _STALE_LEFTOVER_SECONDS
    found = list(target.parent.glob(".sd-cpp-verify-*"))
    old = re.compile(re.escape(f".{target.name}.old-") + r"\d+")
    found += [p for p in target.parent.glob(f".{target.name}.old-*") if old.fullmatch(p.name)]
    found += [p for pattern in ("*.zip", "*.tar.gz") for p in target.glob(pattern)]
    for path in found:
        try:
            if path.is_symlink() or path.stat().st_mtime > cutoff:
                continue
            if path.is_dir():
                shutil.rmtree(path, ignore_errors = True)
            else:
                path.unlink()
        except OSError:
            continue


def _verify_bundle_starts(
    archive: Path, target: Path, *, accelerator: str, chosen: str, tag: Optional[str]
) -> None:
    names = _binary_names()
    refusal: Optional[tuple[str, str]] = None
    scratch: Optional[Path] = None
    try:
        try:
            # Beside, never inside, the managed tree: the finders rglob it.
            scratch = Path(tempfile.mkdtemp(prefix = ".sd-cpp-verify-", dir = str(target.parent)))
            with zipfile.ZipFile(archive) as zf:
                _safe_extractall(zf, scratch)
        except Exception as exc:  # noqa: BLE001
            print(f"sd-cli: could not verify {chosen} before installing it ({exc})", flush = True)
            return
        for name in names:
            for found in sorted(scratch.rglob(name)):
                if not found.is_file():
                    continue
                if sys.platform != "win32":
                    try:
                        _make_executable(found)
                    except OSError:
                        continue
                why = probe_binary_starts(found)
                if why:
                    refusal = (name, why)
                    break
            if refusal:
                break
        if refusal is None and accelerator_class(accelerator) == "vulkan":
            for found in sorted(p for p in scratch.rglob("*") if p.name in _VULKAN_MODULES):
                why = probe_module_loads(found) if found.is_file() else None
                if why:
                    refusal = (found.name, why)
                    break
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors = True)
    if refusal:
        name, why = refusal
        hint = ""
        if sys.platform == "win32" and accelerator_class(accelerator) == "rocm":
            hint = (
                " The ROCm build needs the AMD HIP SDK 7.x or 10.x runtime (hipblas.dll, rocblas.dll), found on PATH or "
                f"under HIP_PATH; install it from {HIP_SDK_URL}."
            )
        elif _core.LIBGOMP_ABSENT in why:
            hint = f" {_core.LIBGOMP_INSTALL_HINT}"
        raise UnrunnableBuildError(
            f"{chosen}: {name} cannot start on this host: {why}. Kept the existing install.{hint}",
            accelerator = accelerator,
            asset = chosen,
            tag = tag,
        )
    print(f"verified {chosen} starts on this host", flush = True)


def _resolve_repo_asset(
    repo: str,
    tag: Optional[str],
    accelerator: str,
    token: Optional[str],
    *,
    allow_latest: bool = True,
    cuda_major: Optional[str] = None,
    use_shipped: bool = True,
) -> tuple[Optional[dict], Optional[str]]:
    """A quota refusal raises GitHubRateLimited rather than returning (None, None)."""
    try:
        release = _fetch_release(tag, repo = repo, token = token, allow_latest = allow_latest)
    except Exception as exc:  # noqa: BLE001 - network -> fall back
        limited = _is_rate_limited(exc)
        release = (
            _pinned_release_offline(repo, tag)
            if use_shipped and (limited or _api_unavailable(exc))
            else None
        )
        if release is not None:
            # stderr: --print-asset reserves stdout for the asset name.
            print(
                f"sd-cli: {repo} release lookup failed ({exc}); using the shipped asset list for "
                f"{tag} (direct download, sha256 to be verified against the shipped digest)",
                file = sys.stderr,
                flush = True,
            )
        elif limited:
            raise GitHubRateLimited(_rate_limit_message()) from exc
        else:
            print(f"sd-cli: {repo} release fetch failed ({exc})", flush = True)
            return None, None
    if release is None:
        return None, None
    names = [a["name"] for a in (release.get("assets") or [])]
    chosen = None
    # Only this resolution's family pick may record SMs.
    _SELECTED_CUDA_SMS.clear()
    if accelerator_class(accelerator) == "cuda":
        chosen = _resolve_cuda_bundle(
            release,
            names,
            system = platform.system(),
            machine = platform.machine(),
            cuda_major = cuda_major,
        )
    if chosen is None:
        chosen = resolve_release_asset(
            names,
            system = platform.system(),
            machine = platform.machine(),
            accelerator = accelerator,
            cuda_major = cuda_major,
        )
    lacking = arm64_cuda_shortfall(chosen, cuda_major)
    if lacking:
        print(f"sd-cli: skipping {chosen}: it needs {lacking}", file = sys.stderr, flush = True)
        chosen = None
    return release, chosen


def _resolve_with_fallback(
    accelerator: str,
    token: Optional[str],
    cuda_major: Optional[str] = None,
    *,
    use_shipped: bool = True,
) -> tuple[str, Optional[dict], Optional[str]]:
    tag = _pinned_tag()
    primary = _repo()
    # An explicit UNSLOTH_SD_CPP_REPO gets no upstream fallback.
    repo_pinned = bool((os.environ.get("UNSLOTH_SD_CPP_REPO") or "").strip())
    allow_upstream = (
        not repo_pinned and primary == DEFAULT_REPO and DEFAULT_REPO != UPSTREAM_FALLBACK_REPO
    )
    mirror_only = is_mirror_only_tag(tag)

    attempts: list[tuple[str, Optional[str], bool]] = []
    if tag:
        attempts.append((primary, tag, False))
        if allow_upstream:
            attempts.append((UPSTREAM_FALLBACK_REPO, upstream_tag_for(tag), False))
        attempts.append((primary, None, True))
        if allow_upstream:
            attempts.append((UPSTREAM_FALLBACK_REPO, None, True))
    else:
        attempts.append((primary, None, True))
        if allow_upstream:
            attempts.append((UPSTREAM_FALLBACK_REPO, None, True))

    for repo, want_tag, allow_latest in attempts:
        release, chosen = _resolve_repo_asset(
            repo,
            want_tag,
            accelerator,
            token,
            allow_latest = allow_latest,
            cuda_major = cuda_major,
            use_shipped = use_shipped,
        )
        if release is not None and chosen:
            if repo != primary:
                # stderr: --print-asset reserves stdout for the asset name.
                print(
                    f"falling back to {repo} for {platform.system()}/{platform.machine()}",
                    file = sys.stderr,
                    flush = True,
                )
                # Upstream fallback renders H3 wrongly without error, so warn loudly.
                if mirror_only:
                    print(
                        f"warning: {repo} has no {tag}; this build lacks the MiniMax-H3 fixes, "
                        "so H3 will abort on the default cfg-scale and on --vae-on-cpu, and a "
                        "blanket --type will quantize its 1-D norms into a broken render. Other "
                        "models are unaffected.",
                        file = sys.stderr,
                        flush = True,
                    )
            return repo, release, chosen
    return primary, None, None


class SlimRefused(RuntimeError):
    """The slim package does not run here."""


# llama.cpp's CPU ggml files stay out: the package's own are built for its text encoders.
_SHARED_GGML_RE = re.compile(r"(?:lib)?ggml(?:-base|-cuda)?\.|libomp", re.IGNORECASE)
_CPU_GGML_RE = re.compile(r"(?:lib)?ggml-cpu", re.IGNORECASE)
_SLIM_MANIFESTS: dict[str, Optional[dict]] = {}
_REFUSED_SLIM: dict[str, str] = {}


def _whisper() -> Any:
    if __package__:
        from . import install_whisper_prebuilt as whisper
    else:
        import install_whisper_prebuilt as whisper  # type: ignore[no-redef]
    return whisper


def _full_package_requested() -> bool:
    return (os.environ.get("UNSLOTH_SD_CPP_PACKAGE") or "").strip().lower() == "full"


def slim_fits(accelerator: str, repo: str) -> bool:
    user_picked = ("UNSLOTH_SD_CPP_REPO", "UNSLOTH_SD_CPP_TAG", _CUDA_SMS_ENV)
    return (
        accelerator_class(accelerator) == "cuda"
        and platform.system().lower() in _MANIFEST_OS
        and repo == DEFAULT_REPO
        and not any(name in os.environ for name in user_picked)
        and not _full_package_requested()
    )


def _slim_manifest(tag: str) -> Optional[dict]:
    if tag not in _SLIM_MANIFESTS:
        url = _core.release_asset_download_url(DEFAULT_REPO, tag, SD_MANIFEST_ASSET)
        try:
            _SLIM_MANIFESTS[tag] = _read_manifest(url, timeout = 10)
        except Exception:  # noqa: BLE001
            _SLIM_MANIFESTS[tag] = None
    return _SLIM_MANIFESTS[tag]


def _refused_slim(target: Path) -> Optional[str]:
    return _REFUSED_SLIM.get(str(target)) or read_install_record(target).get("slim_refused")


def _remember_refused_slim(target: Path, tag: str) -> None:
    _REFUSED_SLIM[str(target)] = tag
    record = read_install_record(target)
    if not record or str(target) in _INSTALLED_ACCELERATOR_MEMO:
        return
    try:
        (target / INSTALL_RECORD).write_text(
            json.dumps({**record, "slim_refused": tag}), encoding = "utf-8"
        )
    except OSError:
        pass


def _try_slim(
    target: Path,
    full_tag: str,
    cuda_major: Optional[str],
    check_cancelled: Optional[Callable[[], None]],
) -> Optional[Path]:
    tag = ""
    try:
        llama = _llama_installer()
        runtime = llama.load_prebuilt_metadata(llama.default_managed_llama_dir()) or {}
        tree, line = runtime.get("ggml_tree"), runtime.get("runtime_line")
        if not tree or not line:
            raise RuntimeError("no CUDA package of llama.cpp is installed")
        if cuda_major and line != f"cuda{cuda_major}":
            raise RuntimeError(f"llama.cpp uses {line}, not CUDA {cuda_major}")
        tag = f"{full_tag}-slim-{tree[:12]}"
        if _refused_slim(target) == tag:
            raise RuntimeError("the small one did not run here before")
        manifest = _slim_manifest(tag)
        if manifest is None:
            raise RuntimeError("there is no small one for the installed llama.cpp")
        artifact, sms = _slim_artifact(manifest, tree, line, runtime.get("supported_sms"))
        notes: list[str] = []
        whisper = _whisper()
        paired = whisper.slim_pairing_for_artifact(
            {**artifact, "asset": artifact["name"]},
            whisper.host_from_llama(_detected_host()),
            "cuda",
            note = notes.append,
        )
        if paired is None:
            raise RuntimeError(notes[-1].partition("skipped: ")[2])
        return _install_slim(target, full_tag, tag, artifact, paired, sms, check_cancelled)
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, SlimRefused):
            _remember_refused_slim(target, tag)
        if check_cancelled is not None:
            check_cancelled()
        print(f"sd-cli: using the full package: {exc}", flush = True)
        return None


def _slim_artifact(
    manifest: dict, tree: str, line: str, llama_sms: Optional[list]
) -> tuple[dict, list[str]]:
    system = _MANIFEST_OS.get(platform.system().lower())
    arch = _MANIFEST_ARCH.get(platform.machine().lower())
    _physical, visible = host_cuda_sms()
    if not visible:
        raise RuntimeError("the graphics card could not be read")
    why = f"the small one is not made for this PC and {line}"
    for row in manifest.get("assets") or []:
        if not (
            row.get("install_kind") == "slim"
            and row.get("requires_ggml_tree") == tree
            and row.get("runtime_line") == line
            and (row.get("os"), row.get("arch")) == (system, arch)
        ):
            continue
        sms = _core.normalize_compute_caps(row.get("fast_sms") or [])
        if llama_sms:
            sms = [sm for sm in sms if sm in _core.normalize_compute_caps(llama_sms)]
        if not set(visible) <= set(sms):
            why = "the small one is not known to be as fast on this graphics card"
        elif _core.glibc_below(row.get("min_os")):
            why = f"the small one needs {row['min_os']}"
        elif not _core.valid_sha256(row.get("sha256")):
            why = "the small one has no checksum"
        else:
            return row, sms
    raise RuntimeError(why)


def _install_slim(
    target: Path,
    full_tag: str,
    tag: str,
    artifact: dict,
    paired: tuple[Path, str],
    sms: list[str],
    check_cancelled: Optional[Callable[[], None]],
) -> Path:
    name = artifact["name"]
    real = Path(os.path.realpath(target))
    real.parent.mkdir(parents = True, exist_ok = True)
    _remove_stale_leftovers(real)
    staging = Path(tempfile.mkdtemp(prefix = ".sd-cpp-verify-", dir = real.parent))
    try:
        archive = staging / ("slim.tar.gz" if name.endswith(".tar.gz") else "slim.zip")
        print(f"downloading {name} -> {archive}", flush = True)
        url = _core.release_asset_download_url(DEFAULT_REPO, tag, name)
        _download(url, archive, check_cancelled = check_cancelled)
        _verify_sha256(archive, f"sha256:{artifact['sha256']}")
        if archive.name.endswith(".tar.gz"):
            _tar_gz_to_zip(archive, staging / "slim.zip")
            archive = staging / "slim.zip"
        tree = staging / "tree"
        tree.mkdir()
        with zipfile.ZipFile(archive) as zf:
            _safe_extractall(zf, tree)
        cli, server = _locate_sd_cli(tree), _locate_sd_server(tree)
        if cli is None or server is None:
            raise RuntimeError(f"{name} lacks sd-cli or sd-server")
        linked = _link_llama_ggml(paired[0], cli.parent, artifact["requires_ggml_sonames"])
        if sys.platform != "win32":
            _make_executable(cli)
            _make_executable(server)
        _check_slim_runs(cli, server)
        (tree / OWNERSHIP_MARKER).touch()
        if real.is_dir():
            _keep_other_files(real, tree)
        if check_cancelled is not None:
            check_cancelled()
        _core.swap_into_place(tree, real)
    finally:
        shutil.rmtree(staging, ignore_errors = True)
    _write_install_record(
        target,
        accelerator = "cuda",
        repo = DEFAULT_REPO,
        tag = full_tag,
        ships_server = True,
        asset = name,
        cuda_sms = sms,
        slim = {
            "install_kind": "slim",
            "slim_release_tag": tag,
            "requires_ggml_tree": artifact["requires_ggml_tree"],
            "llama_release_tag": paired[1],
            "linked_libraries": linked,
        },
    )
    installed = target / cli.relative_to(tree)
    print(f"installed sd-cli -> {installed} on the ggml of llama.cpp {paired[1]}", flush = True)
    return installed


def _link_llama_ggml(llama_bin: Path, dest: Path, required: Sequence[str]) -> list[str]:
    whisper = _whisper()
    linked = []
    for source in sorted(p for p in llama_bin.iterdir() if p.is_file()):
        name = source.name
        if _CPU_GGML_RE.match(name) or os.path.lexists(dest / name):
            continue
        if name in required or (_SHARED_GGML_RE.match(name) and _LIBRARY_RE.search(name)):
            whisper._link_or_copy(source, dest / name)
            linked.append(name)
    return linked


def _studio_env(binary: Path) -> dict:
    """What Studio starts the program with, so the install check finds the same CUDA runtime."""
    backend = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend")
    if backend not in sys.path:
        sys.path.append(backend)
    from core.inference.sd_cpp_engine import runtime_env

    return runtime_env(str(binary))


def _check_slim_runs(cli: Path, server: Path) -> None:
    env = _studio_env(cli)
    try:
        started = _run_probe(server, "--help", env)
        listed = _run_probe(cli, "--list-devices", env)
    except Exception as exc:  # noqa: BLE001
        raise SlimRefused(f"the small one does not start ({exc})") from exc
    for proc in (started, listed):
        why = loader_refusal(proc.returncode, (proc.stdout or "") + (proc.stderr or ""))
        code = proc.returncode
        # As Studio's own check, else each start would install it again.
        if not why and (code < 0 or code in (126, 127) or code >= 0xC0000000):
            why = f"exit code {code}"
        if why:
            raise SlimRefused(f"the small one does not start ({why})")
    devices = {line.split("\t")[0].rstrip("0123456789") for line in listed.stdout.splitlines()}
    if listed.returncode or not {"CUDA", "CPU"} <= devices:
        raise SlimRefused("the small one does not find the graphics card and the processor")


def _keep_other_files(old: Path, tree: Path) -> None:
    replaced = {*_binary_names(), INSTALL_RECORD}

    def skip(folder: str, names: list[str]) -> list[str]:
        here = tree / os.path.relpath(folder, old)
        out = []
        for name in names:
            path = os.path.join(folder, name)
            if os.path.isdir(path) and not os.path.islink(path):
                gone = os.path.lexists(here / name) and not (here / name).is_dir()
            else:
                gone = (
                    name in replaced
                    or bool(_LIBRARY_RE.search(name))
                    or os.path.lexists(here / name)
                )
            if gone:
                out.append(name)
        return out

    def link(source: str, dest: str) -> None:
        _whisper()._link_or_copy(Path(source), Path(dest))

    shutil.copytree(old, tree, symlinks = True, ignore = skip, copy_function = link, dirs_exist_ok = True)


def _set_shared_files_aside(base: Path, paths: Sequence[Path]) -> None:
    """Hard links to llama.cpp's files: move them aside rather than write in place."""
    shared = [p for p in dict.fromkeys(paths) if p.is_file() and p.stat().st_nlink > 1]
    if not shared:
        return
    # Windows refuses to delete a DLL that a running llama.cpp has loaded, but not to move it.
    aside = Path(tempfile.mkdtemp(prefix = ".sd-cpp-verify-", dir = base.parent))
    for i, path in enumerate(shared):
        os.replace(path, aside / f"{i}-{path.name}")
    shutil.rmtree(aside, ignore_errors = True)


def install(
    *,
    install_dir: Optional[Path] = None,
    accelerator: str = "auto",
    token: Optional[str] = None,
    cuda_major: Optional[str] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    keep_archives: bool = False,
) -> Path:
    target = install_dir or default_install_dir()
    # Own target only if created, empty or marked, else uninstall could wipe user files.
    marker = target / OWNERSHIP_MARKER
    _may_own = True
    if target.exists():
        if not target.is_dir():
            raise RuntimeError(f"sd.cpp install target is not a directory: {target}")
        try:
            _pre_existing_entries = any(target.iterdir())
        except OSError:
            _pre_existing_entries = True
        _may_own = (not _pre_existing_entries) or marker.is_file()
    if not _may_own:
        raise RuntimeError(
            f"sd.cpp install target already exists and is not an Unsloth-managed directory: {target}. "
            f"Refusing to extract prebuilt binaries into it to avoid overwriting or mixing them "
            f"into your files. Remove or move that directory, or install into a different, empty "
            f"location (pass a different --install-dir / set the Unsloth sd.cpp install dir)."
        )
    used_repo, release, chosen = _resolve_with_fallback(accelerator, token, cuda_major)
    if release is not None and chosen and slim_fits(accelerator, used_repo):
        slim = _try_slim(target, release.get("tag_name"), cuda_major, check_cancelled)
        if slim is not None:
            return slim

    if release is None or not chosen:
        raise RuntimeError(
            f"No prebuilt sd-cli for {platform.system()}/{platform.machine()} "
            f"(accelerator={accelerator}) from {used_repo}. Build from source: "
            f"https://github.com/{used_repo}"
        )
    print(f"sd-cli: source {used_repo} release {release.get('tag_name', '?')}", flush = True)
    asset = next(a for a in release["assets"] if a["name"] == chosen)
    url = asset["browser_download_url"]
    target.mkdir(parents = True, exist_ok = True)
    if _may_own:
        try:
            marker.touch()
        except OSError:
            pass
    if _may_own:
        _remove_stale_leftovers(target)
    kept = target / KEPT_ARCHIVES if keep_archives and _may_own else None
    if _may_own:
        _drop_kept_archives(target / KEPT_ARCHIVES, release if keep_archives else None)
    archive = target / chosen
    repacked = target / (chosen + ".zip") if chosen.endswith(".tar.gz") else None
    replacing = False
    print(f"downloading {chosen} -> {archive}", flush = True)
    try:
        try:
            if not _take_kept_archive(kept, archive, asset.get("digest")):
                _download(url, archive, check_cancelled = check_cancelled)
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            if check_cancelled is not None:
                check_cancelled()
            if not release.get(_SHIPPED_KEY):
                raise
            print(
                f"sd-cli: direct download of {chosen} failed ({exc}); trying the other release sources",
                file = sys.stderr,
                flush = True,
            )
            archive.unlink(missing_ok = True)
            used_repo, release, chosen = _resolve_with_fallback(
                accelerator, token, cuda_major, use_shipped = False
            )
            if release is None or not chosen:
                raise RuntimeError(
                    f"No prebuilt sd-cli for {platform.system()}/{platform.machine()} "
                    f"(accelerator={accelerator}) from {used_repo}: the API lookup failed and the "
                    f"direct download failed ({exc}). Build from source: https://github.com/{used_repo}"
                ) from exc
            print(f"sd-cli: source {used_repo} release {release.get('tag_name', '?')}", flush = True)
            asset = next(a for a in release["assets"] if a["name"] == chosen)
            url = asset["browser_download_url"]
            archive = target / chosen
            repacked = target / (chosen + ".zip") if chosen.endswith(".tar.gz") else None
            print(f"downloading {chosen} -> {archive}", flush = True)
            _download(url, archive, check_cancelled = check_cancelled)
        _verify_sha256(archive, asset.get("digest"))
        _keep_archive(kept, archive, asset.get("digest"))
        if repacked is not None:
            _tar_gz_to_zip(archive, repacked)
            archive = repacked
            (target / chosen).unlink(missing_ok = True)
        # Probe first so a refused bundle never sweeps a working one.
        if _should_verify(chosen):
            _verify_bundle_starts(
                archive,
                target,
                accelerator = accelerator,
                chosen = chosen,
                tag = release.get("tag_name"),
            )
        # The last point: a tree replacement that has begun is finished.
        if check_cancelled is not None:
            check_cancelled()
        print("extracting ...", flush = True)
        with zipfile.ZipFile(archive) as zf:
            supplied = _archive_binary_paths(zf, target)
            old_libraries = _library_stamps(target) if _may_own else {}
            # zipfile rewrites in place, so overwriting already counts as replacing.
            replacing = bool(supplied) and _tree_has_binaries(target)
            _safe_extractall(zf, target)
        # Without a new sd-cli, sweeping would lose the working copy.
        cli_name = _binary_names()[0]
        if not any(p.name == cli_name for p in supplied):
            raise RuntimeError(f"archive {chosen} contained no sd-cli binary")
        _maybe_fetch_windows_cudart(release, chosen, target, kept)
        if _may_own:
            replacing = True
            _discard_superseded_binaries(target, supplied)
            _discard_superseded_libraries(target, old_libraries, zf.namelist())
    except SupersededBinaryError:
        raise
    except Exception as exc:  # noqa: BLE001 -- past the boundary, every failure is a mixed tree
        if not replacing:
            raise
        raise SupersededBinaryError(
            f"the managed tree was left part way through a replacement: {exc}"
        ) from exc
    finally:
        try:
            archive.unlink(missing_ok = True)
            if repacked is not None:
                (target / chosen).unlink(missing_ok = True)
                repacked.unlink(missing_ok = True)
        except OSError as exc:
            if replacing:
                raise SupersededBinaryError(
                    f"the managed tree was left part way through a replacement: {exc}"
                ) from exc
            raise
    try:
        sd_cli = _locate_sd_cli(target)
        if not sd_cli:
            raise RuntimeError(f"archive {chosen} contained no sd-cli binary")
        if sys.platform != "win32":
            _make_executable(sd_cli)
        print(f"installed sd-cli -> {sd_cli}", flush = True)
        sd_server = _locate_sd_server(target)
        if sd_server is not None and sys.platform != "win32":
            _make_executable(sd_server)
        if sd_server is not None:
            print(f"installed sd-server -> {sd_server}", flush = True)
    except SupersededBinaryError:
        raise
    except Exception as exc:  # noqa: BLE001 -- past the sweep, every failure is a mixed tree
        if not replacing:
            raise
        raise SupersededBinaryError(
            f"the managed tree was left part way through a replacement: {exc}"
        ) from exc
    if _may_own:
        _write_install_record(
            target,
            accelerator = accelerator,
            repo = used_repo,
            tag = release.get("tag_name"),
            ships_server = any(p.name == _binary_names()[1] for p in supplied),
            asset = chosen,
            cuda_sms = _SELECTED_CUDA_SMS.get(chosen),
        )
    return sd_cli


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description = "Install a prebuilt sd-cli (stable-diffusion.cpp).")
    p.add_argument(
        "--accelerator", default = "auto", choices = ["auto", "cpu", "vulkan", "rocm", "cuda"]
    )
    p.add_argument("--install-dir", default = None)
    p.add_argument(
        "--cuda-major", default = None, help = "CUDA line the host runtime provides (12 / 13)"
    )
    p.add_argument(
        "--print-asset", action = "store_true", help = "resolve + print the asset, don't download"
    )
    args = p.parse_args(argv)

    if args.print_asset:
        try:
            _used, _release, chosen = _resolve_with_fallback(
                args.accelerator, None, args.cuda_major
            )
        except GitHubRateLimited as exc:
            print(f"error: {exc}", file = sys.stderr)
            return 2
        print(chosen or "(no matching prebuilt; build from source)")
        return 0 if chosen else 2

    try:
        install(
            install_dir = Path(args.install_dir).expanduser() if args.install_dir else None,
            accelerator = args.accelerator,
            cuda_major = args.cuda_major,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file = sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
