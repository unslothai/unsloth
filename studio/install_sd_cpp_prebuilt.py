# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Installs prebuilt sd-cli (stable-diffusion.cpp) into ~/.unsloth/stable-diffusion.cpp, the
analogue of the chat backend's llama-server; resolve_release_asset is pure, so host matching is
tested offline. CUDA, ROCm and XPU hosts stay on diffusers."""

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
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, NamedTuple, Optional, Sequence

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

# GPU hosts run diffusers, so only CPU/Apple assets are needed.
DEFAULT_REPO = "unslothai/stable-diffusion.cpp"
UPSTREAM_FALLBACK_REPO = "leejet/stable-diffusion.cpp"
# Pinned for reproducibility; UNSLOTH_SD_CPP_TAG overrides (empty tracks latest) and a missing tag falls back to latest. The -u<id> suffix is the mirror's patch set: an unpatched build aborts on the default --cfg-scale and on --vae-on-cpu, and quantizes MiniMax-H3's 1-D norms into an output uncorrelated with its own bf16 reference (leejet/stable-diffusion.cpp#1861, #1862, #1863).
# The base must carry every family's sd_cpp_arch_marker / sd_cpp_edit_marker: hosts the mirror does
# not build (ROCm) install it from upstream. -ub6ed0ee is -u6bc0f39 (#103 implicit GEMM Metal CONV_2D, #90, #102,
# #104, #105, #106 Vulkan offload buffers in pageable RAM) plus #91, #92, #100, #101 and #96, which splits each CUDA
# line into per-GPU-family older / newer bundles beside the portable one. -ud331c66, an earlier pin on this base,
# ignores the MOSS-Image moss_uncond_skip* sample args; master-968 predates MOSS-Image (master-975, split-QKV GGUF loading in the same
# release); master-951 before it predated FLUX.3 Image Klein (master-968), and master-813 Qwen-Image-2.1 (master-883)
# and its reference-alpha fix (master-896). CUDA bundles carry no CUDA runtime.
DEFAULT_TAG = "master-982-0518b34-ub8ee94c"

# Pins each DEFAULT_TAG asset on DEFAULT_REPO with its sha256, so installs survive when the releases
# API refuses anonymous lookups (60/h per IP) or is unreachable; fixed URLs are still verified
# against these digests; refresh with DEFAULT_TAG (test_sd_cpp_install_ratelimit checks it).
PINNED_RELEASE_ASSETS: dict[str, dict[str, str]] = {
    DEFAULT_TAG: {
        "sd-master-982-0518b34-ub8ee94c-bin-Darwin-macOS-arm64.zip": "51457b0aa68cd8f0ce93aa89f18718c0b14420447d525af85698885dca040032",
        "sd-master-982-0518b34-ub8ee94c-bin-Darwin-macOS-x86_64.zip": "8296eeb2fb3157efeb81216297816436dbd44dd00693b7cbce37e647c43134cd",
        "sd-master-982-0518b34-ub8ee94c-bin-Linux-Ubuntu-22.04-x86_64-cuda12.zip": "1149c4c3a8c7078938f132dd1e003e09469e26ed0fc13712807942796e82f0bc",
        "sd-master-982-0518b34-ub8ee94c-bin-Linux-Ubuntu-22.04-x86_64-cuda13.zip": "7c6ecf6a3d22ef75bf7a6b3f162471c7ee275bca8c986fb79e21e0efe6f1726f",
        "sd-master-982-0518b34-ub8ee94c-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip": "c283a31b53cbdba7197cd1b15bad6a54363ed1fad591f35a9012d872c1ebf8f0",
        "sd-master-982-0518b34-ub8ee94c-bin-Linux-Ubuntu-22.04-x86_64.zip": "018187a189a8105ad390b8b20cda9d958a359d4c7786474008c94c5f366dbc48",
        "sd-master-982-0518b34-ub8ee94c-bin-Linux-Ubuntu-24.04-aarch64.zip": "a9c30d39d7ebd3719911814a8238b9a84b1a8c8d5a27402a61b992a76d5a0e75",
        "sd-master-982-0518b34-ub8ee94c-bin-win-cpu-arm64.zip": "832cfb92db0af52a4249f0ccb264165c3fce1e0af1eeb39a520b6e3289c63f07",
        "sd-master-982-0518b34-ub8ee94c-bin-win-cpu-x64.zip": "1536cb89b89dde80802ec4c486ee7b6cd3bf66c8a9eb0e26b927a9369da19c78",
        "sd-master-982-0518b34-ub8ee94c-bin-win-cuda12-x64.zip": "a830369edd124d95dfa92555e534495d96f4c57bcca4fac87a232dba29bfc9f3",
        "sd-master-982-0518b34-ub8ee94c-bin-win-cuda13-x64.zip": "b864280338d67d6ad310a499cdf40a9b5929f554fa2336add324656b2381e291",
        "sd-master-982-0518b34-ub8ee94c-bin-win-vulkan-arm64.zip": "4b11f0d820c57dd73ecdeb349e233dab27c073129bae3a379220fd68d90631ad",
        "sd-master-982-0518b34-ub8ee94c-bin-win-vulkan-x64.zip": "9759ab999d517f8ba1d6abc6c21f0d31f0a5b4e2b6b2bcfca960342b670ca258",
        "sd-master-982-0518b34-ub8ee94c-linux-x64-cuda12-newer.tar.gz": "ffcbc57d685e289e3cccbb3026a588c65dea1806089a990acfab36bd8e6a6a49",
        "sd-master-982-0518b34-ub8ee94c-linux-x64-cuda12-older.tar.gz": "bace5f96de7f996cfd5d924f1b3bf9d9836b7f2b11db3db88d8fe8b0f4e1286a",
        "sd-master-982-0518b34-ub8ee94c-linux-x64-cuda13-newer.tar.gz": "e3cfee0a24934c7adb40a098c693d8c6c753e6830e69f1884f632e4bc246c7e9",
        "sd-master-982-0518b34-ub8ee94c-linux-x64-cuda13-older.tar.gz": "30e9a3d4a070c081481eb97c0cf83eec8a8f33d1d9f9ee5c0878d4833fa1866c",
        "sd-master-982-0518b34-ub8ee94c-windows-x64-cuda12-newer.zip": "53339120da02d920dc17beb3e1e8cf30cac9f129c5eb15ffde4a092124726869",
        "sd-master-982-0518b34-ub8ee94c-windows-x64-cuda12-older.zip": "18941202a9b630bac8de7fcf05c8344a44fb5170e5fea149b4f7a55f66db252f",
        "sd-master-982-0518b34-ub8ee94c-windows-x64-cuda13-newer.zip": "c12bde809bd22b28b081a43bf360cd48e7ae975fbf4e13429f3147d0f98fe623",
        "sd-master-982-0518b34-ub8ee94c-windows-x64-cuda13-older.zip": "1a0629bafbfa904f21e77dc8154deafac2c3737d9e89194e6a0d441289c020e8",
        "sd-prebuilt-manifest.json": "87a0c3ad2a98e55e8564f1685fdc0429b8dfa6e38bcafd357b0cc9f5477543df",
        "sd-prebuilt-sha256.json": "67faf2fea7f492511682e04931f6d8a6bc6a615449651e9b05a505acc58336a1",
    },
}

REPO = DEFAULT_REPO

_MIRROR_ONLY_TAG_RE = re.compile(r"^master-\d+-[0-9a-f]+-u[0-9a-f]+$")

INSTALL_RECORD = ".unsloth-sd-cpp-install.json"

OWNERSHIP_MARKER = ".unsloth-studio-owned"


def accelerator_class(accelerator: Optional[str]) -> str:
    """The accelerator an install actually serves. ``auto`` resolves to the plain build, so it and ``cpu`` are the same install and must not look like an upgrade to one another."""
    accel = (accelerator or "auto").strip().lower()
    return "cpu" if accel in ("auto", "cpu", "") else accel


def read_install_record(root: Path) -> dict:
    """The install record in ``root``, or ``{}`` when there is none (an install predating the record, or a directory that is not ours). Never raises."""
    try:
        with open(root / INSTALL_RECORD, "r", encoding = "utf-8") as f:
            rec = json.load(f)
        return rec if isinstance(rec, dict) else {}
    except (OSError, ValueError):
        return {}


def installed_accelerator(root: Path) -> Optional[str]:
    """The accelerator class the install in ``root`` was built for, or None when unrecorded. The memo wins over the file, but only while the file is exactly the one it could not replace: it exists for a record that stayed readable and stale (still naming the PREVIOUS accelerator) after a successful install, where trusting the file re-downloads the bundle on every selection. Once anything else rewrites that file the content no longer matches the snapshot and the file is the newer answer again. Only a SUCCESSFUL read that disagrees retires the memo, since a record we cannot read right now is not a newer answer (on Windows another writer holding that file open reads as a failure) and dropping the memo on it would hand the next selection the stale accelerator, a multi-GB reinstall on every load."""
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


# Set only when the on-disk record could not be written, else every engine pick re-downloads.
_INSTALLED_ACCELERATOR_MEMO: dict[str, tuple[str, Optional[str]]] = {}


def _raw_install_record(root: Path) -> Optional[str]:
    """The record file's bytes as text, or None when it cannot be read. Never raises. None is "cannot tell", NOT empty content: an absent file, a directory in its place and a transient permission/sharing failure all land here, and none of them proves the record was rewritten, so callers must not treat it as a value that differs from a snapshot."""
    try:
        with open(root / INSTALL_RECORD, "r", encoding = "utf-8") as f:
            return f.read()
    except Exception:  # noqa: BLE001 -- absent / unreadable / a directory: all "cannot tell"
        return None


# Memoised together with the accelerator or not at all, or a serverless install looks server-capable.
_INSTALLED_SHIPS_SERVER_MEMO: dict[str, bool] = {}
_INSTALLED_PIN_MEMO: dict[str, tuple[Optional[str], Optional[str]]] = {}
_INSTALLED_CUDA_SMS_MEMO: dict[str, tuple[Optional[list], Optional[str]]] = {}


def installed_ships_server(root: Path) -> Optional[bool]:
    """Whether the bundle installed in ``root`` carried an sd-server, or None when unrecorded. None is the honest answer for every install that predates this field, and callers must treat it as "unknown" rather than "serverless": a missing sd-server is otherwise indistinguishable from one a bundle never shipped, and suppressing the reinstall on a guess would strand a tree whose server was deleted on the one-shot CLI forever. The memo WINS over the file, as ``installed_accelerator``'s does, since it is only set by an install that completed in this process and the case it exists for is a record that could not be written."""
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
) -> None:
    """Record what this install is, so a later ensure_* can tell a CPU bundle from a GPU one. The write itself stays best-effort (a metadata failure must not throw away binaries that extracted correctly) but the answer is memoised either way, so this process never re-installs what it just installed."""
    klass = accelerator_class(accelerator)
    # The pin this install was for; a fallback tag never equals it.
    rec: dict = {"accelerator": klass, "repo": repo, "tag": tag, "requested_tag": _pinned_tag()}
    # Only a per-GPU-family pick records its asset and SMs (a GPU it does not serve makes the install
    # stale); a pre-split install writes the same record as before.
    if cuda_sms:
        rec["asset"] = asset
        rec["cuda_sms"] = list(cuda_sms)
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
    """The release tag to install: env override, else the pinned default; '' = latest."""
    val = os.environ.get("UNSLOTH_SD_CPP_TAG", DEFAULT_TAG).strip()
    return val or None


def install_is_stale(root: Path) -> bool:
    """True for another pin, or a per-GPU CUDA bundle that no usable GPU matches; unknown is not stale."""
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
        print(
            f"sd-cli: installed {rec.get('asset') or 'CUDA bundle'} has no kernels for sm_{',sm_'.join(missing)}; "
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
    """True for a ``<upstream tag>-u<id>`` tag, which only the Unsloth mirror can serve: the mirror publishes such a tag when it builds the upstream tree plus the patch set in its ``patches/`` directory, so by construction upstream has no release under that name."""
    return bool(tag) and bool(_MIRROR_ONLY_TAG_RE.match(tag))


_MIRROR_TAG_SUFFIX = re.compile(r"-u[0-9a-f]{7,}$")


def upstream_tag_for(tag: Optional[str]) -> Optional[str]:
    """The upstream release ``tag`` was built from: the same tag with the mirror's fork suffix dropped, or ``tag`` unchanged when it carries none. Without this, pinning a fork-only tag silently costs every host the mirror does not build (Linux Vulkan/ROCm, Windows GPU) its pinned install, since the exact string 404s upstream and the fallback settles for upstream *latest*."""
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
# Tokens that mark an accelerator-specific build; "auto"/"cpu" want none of them.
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
    """The mirror's CUDA bundles load the host's cudart, so the major must match; others stay as fallback for older self-contained releases."""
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
    """Pick the best release asset for a host, or None if none matches. ``system`` / ``machine`` are ``platform.system()`` / ``platform.machine()`` values; ``accelerator`` is ``auto`` (CPU/Metal default), ``vulkan``, ``rocm``, or ``cuda``; ``cuda_major`` ("12" / "13") prefers that CUDA line. Pure: the caller passes the release's asset name list."""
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
    """Whether ``tag``'s upstream base predates ``marker``; unknown markers or tags answer False."""
    first = UPSTREAM_MARKER_FIRST_BUILD.get(marker or "")
    if first is None:
        return False
    match = _UPSTREAM_BUILD_RE.match(upstream_tag_for(tag or DEFAULT_TAG) or "")
    return bool(match) and int(match.group(1)) < first


def pinned_release_ships(*, system: str, machine: str, accelerator: str) -> Optional[bool]:
    """Whether the pinned release ships this host's bundle (offline); None (unknown) if repo or tag is overridden."""
    tag = _pinned_tag()
    if _repo() != DEFAULT_REPO or not tag or tag not in PINNED_RELEASE_ASSETS:
        return None
    names = list(PINNED_RELEASE_ASSETS[tag])
    chosen = resolve_release_asset(names, system = system, machine = machine, accelerator = accelerator)
    return chosen is not None


# ── Per-GPU-family CUDA bundles ──
# A release built since the split ships, per CUDA line, an "older" and a "newer" bundle beside the
# "portable" one that keeps the pre-split name, and sd-prebuilt-manifest.json records which SMs each
# covers: unslothai/llama.cpp's scheme, and its selector's ordering (linux_cuda_choice_from_release in
# install_llama_prebuilt.py). A release without that manifest data (every one before the split) keeps
# the name-based pick in resolve_release_asset, which only ever sees the portable bundle.
SD_MANIFEST_ASSET = "sd-prebuilt-manifest.json"
# Overrides the detected compute capabilities ("75" / "7.5,8.9"), e.g. to see what a card would get.
_CUDA_SMS_ENV = "UNSLOTH_SD_CPP_CUDA_SMS"
_MANIFEST_MAX_BYTES = 4 * 1024 * 1024
_MANIFEST_OS = {"linux": "linux", "windows": "windows"}
_MANIFEST_ARCH = {"x86_64": "x64", "amd64": "x64", "arm64": "arm64", "aarch64": "arm64"}


class CudaBundle(NamedTuple):
    """One CUDA bundle from the release manifest. Field names match llama.cpp's
    PublishedLlamaArtifact so prebuilt_core's SM helpers apply to both. A NamedTuple, not a
    dataclass: this module is also loaded from a spec without a sys.modules entry, which a
    dataclass with postponed annotations cannot resolve."""

    asset_name: str
    runtime_line: str
    coverage_class: str
    rank: int
    supported_sms: list[str]
    min_sm: Optional[int]
    max_sm: Optional[int]
    ptx_sms: list[str]


def cuda_bundles_from_manifest(manifest: Any, *, system: str, machine: str) -> list[CudaBundle]:
    """Entries without SM coverage (pre-split, malformed) are skipped, never guessed at."""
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
    """Ordered CUDA bundles: tightest covering family ((max_sm - min_sm), rank, max_sm), then
    portable; unknown compute capability gets portable only; newer uncovered cards take PTX-JIT
    bundles, family first; empty keeps the name pick."""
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
        # A family whose PTX is older than portable's (a Turing + newer-than-every-bundle mix) is skipped.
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


_HOST_SMS_CACHE: list[tuple[list[str], list[str]]] = []


def host_cuda_sms() -> tuple[list[str], list[str]]:
    """(every physical GPU's SMs, the visible GPUs' SMs), from the llama.cpp installer's
    detect_host (nvidia-smi, with its CUDA_VISIBLE_DEVICES handling), cached per process; a GPU
    swap needs a restart anyway. ([], []) when it cannot tell."""
    override = _sms_from_env()
    if override is not None:
        return override
    if not _HOST_SMS_CACHE:
        try:
            if __package__:
                from . import install_llama_prebuilt as _llama
            else:
                import install_llama_prebuilt as _llama  # type: ignore[no-redef]
            host = _llama.detect_host()
            visible = _core.normalize_compute_caps(host.compute_caps)
            physical = _core.normalize_compute_caps(list(host.physical_compute_caps) + visible)
            _HOST_SMS_CACHE.append((physical, visible))
        except Exception as exc:  # noqa: BLE001 -- unknown capability -> the portable bundle
            print(f"sd-cli: compute capability detection failed ({exc})", flush = True)
            _HOST_SMS_CACHE.append(([], []))
    return _HOST_SMS_CACHE[0]


def _fetch_manifest(release: dict, *, timeout: float = 30.0) -> Optional[dict]:
    """The release's sd-prebuilt-manifest.json, checked against its GitHub digest, or None when
    the release has none or it cannot be read (the caller then keeps the name-based pick)."""
    asset = next(
        (a for a in (release.get("assets") or []) if a.get("name") == SD_MANIFEST_ASSET), None
    )
    if asset is None or not asset.get("browser_download_url"):
        return None
    req = urllib.request.Request(
        asset["browser_download_url"], headers = {"User-Agent": "unsloth-sd-cpp-installer"}
    )
    try:
        with urllib.request.urlopen(req, timeout = timeout) as resp:  # noqa: S310
            data = resp.read(_MANIFEST_MAX_BYTES + 1)
        if len(data) > _MANIFEST_MAX_BYTES:
            raise ValueError("manifest too large")
        algo, _, want = (asset.get("digest") or "").partition(":")
        if algo.lower() == "sha256" and want and hashlib.sha256(data).hexdigest() != want.lower():
            raise ValueError("sha256 mismatch")
        payload = json.loads(data.decode("utf-8"))
        return payload if isinstance(payload, dict) else None
    except Exception as exc:  # noqa: BLE001 -- any manifest failure -> the pre-split pick
        print(f"sd-cli: {SD_MANIFEST_ASSET} unusable ({exc}); picking by asset name", flush = True)
        return None


# Asset name -> the SMs the installed bundle serves, for the install record (GPU-swap staleness).
_SELECTED_CUDA_SMS: dict[str, list[str]] = {}


def _resolve_cuda_bundle(
    release: dict, names: Sequence[str], *, system: str, machine: str, cuda_major: Optional[str]
) -> Optional[str]:
    """Per-GPU-family bundle, or None (keep the name pick) if no split, covering bundle or manifest."""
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
        # Cover every card the mask hides first, as llama.cpp does; the visible-only pick follows.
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
    """Stored zip repack for shared extract path; links, devices and escaping paths refused."""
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
# Marks a release built from PINNED_RELEASE_ASSETS, whose direct URLs were never confirmed by the API.
_SHIPPED_KEY = "_unsloth_shipped_asset_list"


def _pinned_release_offline(repo: str, tag: Optional[str]) -> Optional[dict]:
    """A release dict for ``tag`` built from PINNED_RELEASE_ASSETS (direct download URLs, shipped sha256
    digests), or None when ``repo``/``tag`` is not the shipped pin. Lets the pin install without the API."""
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
    """GET a release JSON from GitHub: with ``tag`` set fetch that exact release, otherwise latest. ``token`` is optional and lifts the API rate limit. When the pinned ``tag`` is missing (404), fall back to that repo's latest if ``allow_latest``, else return ``None`` so the caller can try the SAME pin on another repo before settling for any repo's unpinned latest."""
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
    """Same rule as freshness_flow.rate_limit_wait, which this stdlib-only installer cannot import."""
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
    """Unavailable on 403, 429, 5xx or no answer at all; other HTTP codes are real answers."""
    code = getattr(exc, "code", None)
    if isinstance(exc, urllib.error.HTTPError) or isinstance(code, int):
        return code in (403, 429) or (isinstance(code, int) and code >= 500)
    # http.client.HTTPException covers IncompleteRead (body cut short) and RemoteDisconnected; a truncated
    # body that still decodes to broken JSON fails as JSONDecodeError.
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
    """Verify ``path`` against a GitHub asset ``digest`` ('sha256:<hex>'), an integrity check against a corrupted or tampered download before we extract and execute the binary. When the release publishes no digest (older releases), warn and proceed rather than hard-fail."""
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
    """``<UNSLOTH_STUDIO_HOME>/stable-diffusion.cpp``, else the legacy ``~/.unsloth/stable-diffusion.cpp``. The same placement ``install_llama_prebuilt.default_managed_llama_dir`` uses for llama.cpp and the whisper.cpp / node installs use for theirs: the tree goes *under* the Unsloth home, so side-by-side instances stay isolated and nothing outside the home is ever claimed. The legacy default home ``~/.unsloth/studio`` still maps to ``~/.unsloth/stable-diffusion.cpp`` so an existing install is reused. Kept byte-identical in meaning to ``sd_cpp_engine.managed_install_root``; separate because this script must run standalone, before the backend package is importable. Derived from an absolute home, so a relative ``UNSLOTH_STUDIO_HOME`` cannot leave the install dir relative to the working directory."""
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
    """An install failed PART WAY through replacing the managed tree, so the tree is now a mixture of two bundles. ``ensure_*`` must not record it as a failed accelerator upgrade: that memo suppresses the mismatch for the whole process, so the mixed tree would be accepted forever instead of being retried."""


def _binary_names() -> tuple[str, ...]:
    """The executables the managed tree may hold, in both platform spellings."""
    suffix = ".exe" if sys.platform == "win32" else ""
    return (f"sd-cli{suffix}", f"sd-server{suffix}")


def _binary_key(path: Path) -> Path:
    """How a binary is compared: parents resolved, final component left alone. Resolving the leaf would turn a bundle shipping ``sd-cli -> sd-cli-1.2`` into a name no member has; leaving the parents lexical would spell a member under a symlinked directory differently from ``rglob``, and the sweep would delete the binary this bundle just supplied."""
    p = Path(os.path.abspath(path))
    return Path(os.path.realpath(p.parent)) / p.name


def _archive_binary_paths(zf: zipfile.ZipFile, target: Path) -> set[Path]:
    """Where this archive puts its executables, as absolute LEXICAL paths under ``target``. Read from the MEMBER LIST, never from the extracted tree: a leftover binary from an earlier install looks identical on disk once extraction has run. Unresolved on purpose, since extraction can change what the parents mean and resolving here would key the binary off a layout that no longer exists by the time the sweep runs."""
    names = _binary_names()
    out: set[Path] = set()
    for member in zf.namelist():
        if member.rsplit("/", 1)[-1] in names:
            out.add(Path(os.path.abspath(target / member)))
    return out


def _tree_has_binaries(root: Path) -> bool:
    """True when ``root`` already holds an sd-cli / sd-server from an earlier bundle. Asked BEFORE extraction, the only moment the answer is about the previous bundle alone."""
    for name in _binary_names():
        for found in root.rglob(name):
            if found.is_file():
                return True
    return False


def _discard_superseded_binaries(root: Path, supplied: set[Path]) -> None:
    """Remove managed sd-cli / sd-server copies this bundle did NOT write. Extraction MERGES into the tree, so a bundle whose layout differs from the previous one (or that ships no server at all) leaves the old accelerator's executables behind, and ``_layout_candidates`` prefers ``build/bin`` over the prebuilt's versioned subdirectory so the stale one keeps winning. Nothing downstream repairs that: a leftover binary is still RUNNABLE so ``_usable_or_discard_managed`` keeps it, and once the record names the new accelerator ``_accelerator_changed`` trusts the tree and serves the old build forever. Raises when a copy cannot go, which withholds the record and makes the next load retry."""
    names = _binary_names()
    # Resolved here: extraction may have replaced a directory symlink a member path went through.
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


def _locate_sd_server(root: Path) -> Optional[Path]:
    """The persistent ``sd-server`` binary in the extracted tree, if the archive ships one (modern stable-diffusion.cpp releases do). Best-effort: the native backend falls back to one-shot ``sd-cli`` when it is absent."""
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
) -> None:
    """Stream ``url`` to ``dest`` with an explicit timeout: ``urlretrieve`` takes no timeout and can hang forever on a stalled socket. A User-Agent is set because the GitHub asset CDN can reject header-less requests; the API fetch carries any token.

    A transient failure (HTTP 5xx / 429, a reset or timed-out socket) is retried with backoff before it is raised: one
    gateway 504 from the asset CDN otherwise fails the GPU bundle and the caller steps down the accelerator ladder, so
    a CUDA host ends up rendering on the CPU build. A 4xx other than 429 is permanent and raised at once. Once the
    attempts so far have used ``timeout`` in all (a stalled route), the failure is raised without another attempt, so a
    dead route fails in about the time it did before the retries."""
    import shutil
    import time

    last: Optional[BaseException] = None
    start = time.monotonic()
    for attempt in range(_DOWNLOAD_ATTEMPTS):
        if attempt:
            if time.monotonic() - start >= timeout:
                break
            time.sleep(_DOWNLOAD_BACKOFF_S * (2 ** (attempt - 1)))
        req = urllib.request.Request(url, headers = {"User-Agent": "unsloth-sd-cpp-installer"})
        try:
            with urllib.request.urlopen(req, timeout = timeout) as resp, open(dest, "wb") as f:  # noqa: S310
                shutil.copyfileobj(resp, f)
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


# Transient download failures (5xx / 429 / socket) retried this many times in all, backoff 2, 4, 8 s.
_DOWNLOAD_ATTEMPTS = 4
_DOWNLOAD_BACKOFF_S = 2.0


# PATH_MAX: a larger link payload is a decompression bomb.
_MAX_LINK_TARGET_BYTES = 4096

# ELOOP: 40 links on Linux, 32 on macOS (MAXSYMLINKS); deeper chains install but cannot open.
_MAX_LINK_DEPTH = 32 if sys.platform == "darwin" else 40


# Creators whose external_attr high bits are a Unix st_mode (Info-ZIP, Apple ditto); FAT/NTFS are not.
_UNIX_CREATORS = (3, 19)


def _is_symlink_member(member: zipfile.ZipInfo) -> bool:
    """``external_attr``'s high bits are a Unix mode only when a Unix host wrote the entry."""
    return member.create_system in _UNIX_CREATORS and stat.S_ISLNK(member.external_attr >> 16)


def _checked_link_target(
    zf: zipfile.ZipFile, member: zipfile.ZipInfo, dest: Path, base: Path
) -> str:
    """A symlink member's payload, refused unless it is relative and stays inside ``base``. Rejects absolute (including Windows drive-relative, which Win32 resolves against that drive's cwd), empty, NUL-bearing, self-referential and escaping targets."""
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
        # Self-check is lexical: dest may already be a correct link to this target.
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
    """``path`` with every component resolved as the tree WILL have it after extraction. Links this archive ships are followed from the archive (not on disk yet); links it replaces are not followed (gone before the first write); anything else is a previous bundle's. Two members can point through each other's directories, so a runaway recursion is that cycle."""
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
    """Where ``dest`` will really land. Only the parents are resolved: the final component is the link about to be created, and following it would compare the wrong thing."""
    if dest == base or base not in dest.parents:
        return dest
    return _plan_resolve(dest.parent, base, replaced, archive) / dest.name


def _safe_extractall(zf: zipfile.ZipFile, target: Path) -> None:
    """``extractall`` with a per-member containment check, so an archive carrying an absolute path or a ``..`` entry can't write outside ``target`` (Zip-Slip). Symlink members are RECREATED rather than extracted: CPython's ``zipfile`` writes a symlink's payload as a regular file, which flattens the ``lib*.so`` links upstream sd.cpp releases ship and leaves ``sd-cli`` with ``file too short`` libraries (#9268). Everything is decided BEFORE the first write, so a refused archive leaves the install exactly as it was."""
    base = target.resolve()
    # A link at these would make _write_install_record overwrite its target.
    reserved = {base / INSTALL_RECORD, base / OWNERSHIP_MARKER}
    links: list[tuple[Path, str, zipfile.ZipInfo]] = []
    plain: list[zipfile.ZipInfo] = []
    written: list[tuple[Path, str]] = []
    for member in zf.infolist():
        # extractall drops '..' rather than cancelling the prior component, so do not normalise.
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
    # No member may sit under a directory this archive turns into a link.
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
    # Link chains must terminate; walk the final graph keyed by landing point to catch cycles.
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


def _maybe_fetch_windows_cudart(release: dict, chosen: str, target: Path) -> None:
    """On Windows + a CUDA build, also fetch the separate CUDA-runtime DLL archive. Upstream ships the runtime as ``cudart-sd-...-win-cu12-...zip`` (which ``resolve_release_asset`` filters out); without those DLLs ``sd-cli.exe`` cannot start on a machine that does not already have the CUDA runtime installed."""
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
        _download(cudart["browser_download_url"], dest)
        # Verify before extracting: these DLLs load into sd-cli.exe.
        _verify_sha256(dest, cudart.get("digest"))
        with zipfile.ZipFile(dest) as zf:
            _safe_extractall(zf, target)
    finally:
        dest.unlink(missing_ok = True)


class UnrunnableBuildError(RuntimeError):
    """The OS loader refused the new bundle in a scratch dir; raised before the managed tree is touched."""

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
    """``UNSLOTH_SD_CPP_VERIFY_INSTALL=0`` skips probing the new bundle before install."""
    raw = (os.environ.get("UNSLOTH_SD_CPP_VERIFY_INSTALL", "1") or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def loader_refusal(returncode: Optional[int], output: str = "") -> Optional[str]:
    """Loader refusal reason, else None. Any exit after reaching ``main`` (sd-cli may exit 1 on ``--help``) counts as starting."""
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
    """HIP SDK bin dirs with hipblas.dll and amdhip64_7.dll: HIP_PATH / ROCM_PATH, then Program Files newest first (installer never adds bin to PATH)."""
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
        # amdhip64_7.dll is the HIP ABI, not the ROCm release: a 6.x hipblas.dll binds amdhip64_6.dll.
        if bindir not in dirs and all(
            os.path.isfile(os.path.join(bindir, dll)) for dll in ("hipblas.dll", "amdhip64_7.dll")
        ):
            dirs.append(bindir)
    return dirs


def hip_sdk_dirs_for_bundle(bindir: Path | str) -> list[str]:
    """SDK dirs for a ROCm bundle shipping amdhip64_7.dll but importing the SDK's hipblas.dll; else []."""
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
    """On Windows, suppress the missing-DLL dialog so a refusal returns an exit status. Shares the
    backend's process-wide record, since the backend's own probes can run during an install."""
    # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
    return windows_loader_error_boxes_suppressed(0x0001 | 0x0002 | 0x8000)


def probe_binary_starts(binary: Path, *, timeout: float = 30.0) -> Optional[str]:
    """Run ``binary --help``; return the loader's refusal, or None (started, or no verdict)."""
    import subprocess

    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        with _windows_error_mode_suppressed():
            proc = subprocess.run(
                [str(binary), "--help"],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = timeout,
                env = _probe_env(binary),
                stdin = subprocess.DEVNULL,
                **kwargs,
            )
    except Exception:  # noqa: BLE001 -- not exec-able / timeout: no verdict either way
        return None
    return loader_refusal(proc.returncode, (proc.stdout or "") + (proc.stderr or ""))


# GGML_BACKEND_DL: sd-cli starts without its Vulkan module and silently runs on CPU, so probe the module itself.
# Vulkan build only: a CPU / ROCm bundle shipping the module must not be refused.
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
    # Windows: winmode 8 searches PATH like ggml's LoadLibraryW; ctypes' default does not and refuses working modules.
    code = (
        "import ctypes, sys\n"
        "try:\n"
        "    ctypes.CDLL(sys.argv[1], **({'winmode': 8} if sys.platform == 'win32' else {}))\n"
        "except OSError as e:\n"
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


def _verify_bundle_starts(
    archive: Path, target: Path, *, accelerator: str, chosen: str, tag: Optional[str]
) -> None:
    """Start the archive's executables in a scratch dir; raise ``UnrunnableBuildError`` on a loader refusal."""
    import tempfile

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
    """Fetch ``repo``'s release and pick the asset for this host. Returns ``(release, asset_name)`` or ``(None, None)`` when the repo has no usable release (fetch failed, or the pinned tag is missing and ``allow_latest`` is False) or no asset for this host, so the caller can fall back. A quota refusal raises ``GitHubRateLimited`` instead: every rung shares that quota."""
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
    # Only this resolution's family pick may record SMs; a name-based pick of the same asset records none.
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
    return release, chosen


def _resolve_with_fallback(
    accelerator: str,
    token: Optional[str],
    cuda_major: Optional[str] = None,
    *,
    use_shipped: bool = True,
) -> tuple[str, Optional[dict], Optional[str]]:
    """Resolve ``(used_repo, release, asset_name)`` for this host across the primary repo and, only when the built-in default is in use and the user did not pin a repo, the upstream fallback. Ordering guarantees reproducibility: a pinned tag is tried EXACTLY on every candidate repo before any repo's unpinned latest, so a mirror missing the pinned release prefers the pinned upstream build over an unpinned mirror-latest. Returns ``(primary, None, None)`` when nothing serves this host. Shared by ``install`` and ``--print-asset`` so both honour the same fallback."""
    tag = _pinned_tag()
    primary = _repo()
    # An explicit UNSLOTH_SD_CPP_REPO gets exactly that repo, no upstream fallback.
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


def install(
    *,
    install_dir: Optional[Path] = None,
    accelerator: str = "auto",
    token: Optional[str] = None,
    cuda_major: Optional[str] = None,
) -> Path:
    """Download and extract the prebuilt for this host, returning the sd-cli path. Resolves against the Unsloth mirror (``DEFAULT_REPO``) first; if the mirror cannot serve this host AND the default repo is in use, falls back to leejet upstream so native install still works. Raises ``RuntimeError`` only when neither source has an asset for the host, or the archive has no ``sd-cli``."""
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
    # Claim ownership before any partial write.
    if _may_own:
        try:
            marker.touch()
        except OSError:
            pass
    archive = target / chosen
    # A .tar.gz bundle is repacked to this zip, then installed exactly as a .zip is.
    repacked = target / (chosen + ".zip") if chosen.endswith(".tar.gz") else None
    # Once set, later failures are reported as an incomplete replacement.
    replacing = False
    print(f"downloading {chosen} -> {archive}", flush = True)
    try:
        try:
            _download(url, archive)
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            if not release.get(_SHIPPED_KEY):
                raise
            # Unconfirmed shipped URL: try other repos; _verify_sha256 keeps mismatches fatal.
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
            _download(url, archive)
        _verify_sha256(archive, asset.get("digest"))
        if repacked is not None:
            _tar_gz_to_zip(archive, repacked)
            archive = repacked
            (target / chosen).unlink(missing_ok = True)
        # Probe before touching the tree so a refused bundle never sweeps a working one.
        if _should_verify(chosen):
            _verify_bundle_starts(
                archive,
                target,
                accelerator = accelerator,
                chosen = chosen,
                tag = release.get("tag_name"),
            )
        print("extracting ...", flush = True)
        with zipfile.ZipFile(archive) as zf:
            supplied = _archive_binary_paths(zf, target)
            # zipfile rewrites in place, so a second copy over an existing bundle opens the replacement boundary.
            replacing = bool(supplied) and _tree_has_binaries(target)
            _safe_extractall(zf, target)
        # Do not sweep until the bundle supplied sd-cli, or the working copy is lost.
        cli_name = _binary_names()[0]
        if not any(p.name == cli_name for p in supplied):
            raise RuntimeError(f"archive {chosen} contained no sd-cli binary")
        # Before the sweep, so a cudart failure leaves the old copies standing.
        _maybe_fetch_windows_cudart(release, chosen, target)
        if _may_own:
            # Set before the sweep: it removes copies one by one, so a failure leaves a mixed tree.
            replacing = True
            _discard_superseded_binaries(target, supplied)
    except SupersededBinaryError:
        raise
    except Exception as exc:  # noqa: BLE001 -- past the boundary, every failure is a mixed tree
        if not replacing:
            raise
        raise SupersededBinaryError(
            f"the managed tree was left part way through a replacement: {exc}"
        ) from exc
    finally:
        # Always drop the archive so a corrupt one cannot defeat a retry.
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
    # Write the record only on a complete install in a directory we own.
    if _may_own:
        _write_install_record(
            target,
            accelerator = accelerator,
            repo = used_repo,
            tag = release.get("tag_name"),
            # From the member list: a leftover server on disk is indistinguishable.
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
