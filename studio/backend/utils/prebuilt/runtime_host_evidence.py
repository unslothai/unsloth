# SPDX-License-Identifier: AGPL-3.0-only
"""Exact release-specific host evidence matching. No probes or execution here.

Observations are created only by trusted platform adapters; a catalog row or
an executable's display name is not evidence of a hardware device identity.
"""

from __future__ import annotations
from dataclasses import dataclass
import re
from utils.prebuilt.runtime_catalog import NativeDependency, Release


@dataclass(frozen = True)
class DeviceObservation:
    accelerator: str
    vendor_id: str
    device_id: str
    driver: str
    backend_driver: str
    ordinal: int
    description: str
    dependencies: tuple[NativeDependency, ...]


@dataclass(frozen = True)
class HostObservation:
    platform: str
    architecture: str
    # None is unavailable/incomplete evidence, not a successful empty probe.
    devices: tuple[DeviceObservation, ...] | None


def _dependency_set(values):
    if not isinstance(values, tuple) or any(not isinstance(x, NativeDependency) for x in values):
        return None
    result = {(x.filename.casefold(), x.version, x.sha256, x.signer) for x in values}
    if len({x[0] for x in result}) != len(values):
        return None
    return result


def _device_match(claim, observed, driver):
    expected = _dependency_set(claim.dependencies)
    actual = _dependency_set(observed.dependencies)
    return (
        expected is not None
        and actual is not None
        and expected == actual
        and (
            claim.vendor_id,
            claim.device_id,
            driver,
            claim.backend_driver,
            claim.ordinal,
            claim.description,
        )
        == (
            observed.vendor_id,
            observed.device_id,
            observed.driver,
            observed.backend_driver,
            observed.ordinal,
            observed.description,
        )
    )


def matching_device(release: Release, host: HostObservation):
    """Require one observed device for this accelerator; no ambiguous ordinal reuse."""
    native = release.qualification.native
    if (
        native is None
        or not isinstance(host, HostObservation)
        or (host.platform, host.architecture) != (release.platform, release.architecture)
    ):
        return None
    if not isinstance(host.devices, tuple) or any(
        not isinstance(x, DeviceObservation) for x in host.devices
    ):
        return None
    observed = [x for x in host.devices if x.accelerator == release.accelerator]
    if len(observed) != 1:
        return None
    claims = [
        x for x in native.devices if _device_match(x, observed[0], release.qualification.driver)
    ]
    return claims[0] if len(claims) == 1 else None


def match_host(release: Release, host: HostObservation) -> str:
    if not isinstance(host, HostObservation) or (host.platform, host.architecture) != (
        release.platform,
        release.architecture,
    ):
        return "unavailable"
    if release.qualification.native is None or host.devices is None:
        return "awaiting_device_validation"
    return "eligible" if matching_device(release, host) is not None else "unavailable"


def require_version(release: Release, version: str, build: int | None):
    native = release.qualification.native
    if (
        native is None
        or type(build) is not int
        or build != native.build
        or not isinstance(version, str)
    ):
        raise RuntimeError("Runtime version is not qualified")
    rows = re.findall(
        r"(?m)^version:[^\r\n]*\bbuild\s+(\d+),\s*commit\s+([0-9a-f]{9,40})\)", version
    )
    if (
        len(rows) != 1
        or int(rows[0][0]) != build
        or not release.source_revision.startswith(rows[0][1])
    ):
        raise RuntimeError("Runtime version is not qualified")


_RUNTIME_NAMES = {"vulkan": "Vulkan", "hip": "ROCm"}


def require_device(release: Release, host: HostObservation, evidence):
    native = release.qualification.native
    claim = matching_device(release, host)
    prefix = _RUNTIME_NAMES.get(release.accelerator)
    rows = getattr(evidence, "device_rows", None)
    if (
        native is None
        or claim is None
        or not prefix
        or getattr(evidence, "state", None) != "ready"
        or getattr(evidence, "build", None) != native.build
        or getattr(evidence, "device_count", None) != 1
        or not isinstance(rows, tuple)
        or len(rows) != 1
        or not isinstance(rows[0], tuple)
        or len(rows[0]) != 2
        or not all(isinstance(x, str) for x in rows[0])
        or rows[0][0] != f"{prefix}{claim.ordinal}"
    ):
        raise RuntimeError("Runtime device is not qualified")
    # Display name is only corroboration after an exact independent PCI/driver
    # observation. Variable free memory is not an identity or fit guarantee.
    pattern = re.escape(claim.description) + r"(?: \(\d+ MiB, \d+ MiB free\))?"
    if not re.fullmatch(pattern, rows[0][1]):
        raise RuntimeError("Runtime device is not qualified")
    return claim


@dataclass(frozen = True)
class HostContext:
    """Release-keyed UI/command eligibility snapshot, not launch authority."""

    platform: str
    architecture: str
    statuses: tuple[tuple[str, str], ...]


def platform_tuple():
    import platform
    import sys

    system = (
        "windows"
        if sys.platform == "win32"
        else "darwin"
        if sys.platform == "darwin"
        else "linux"
        if sys.platform.startswith("linux")
        else "unknown"
    )
    arch = {
        "amd64": "x64",
        "x86_64": "x64",
        "aarch64": "arm64",
        "arm64": "arm64",
        "i386": "x86",
        "i686": "x86",
    }.get(platform.machine().lower(), "unknown")
    return system, arch


import threading
import time

_status_cache = {}
_status_lock = threading.Lock()
_STATUS_TTL = 30.0


def catalog_context(manifest, *, fresh = False):
    """GET uses only a short-lived cached observation; owner mutation re-probes.

    The cache is for informational status, never activation or model execution.
    Each entry is tied to the complete reviewed release/catalog fingerprint.
    """
    from utils.prebuilt.runtime_catalog import release_fingerprint

    system, arch = platform_tuple()
    statuses = []
    for distribution in manifest.distributions:
        for release in distribution.releases:
            if (release.platform, release.architecture) != (
                system,
                arch,
            ) or release.qualification.native is None:
                statuses.append((release.key, "unavailable"))
                continue
            digest = release_fingerprint(release, manifest.version)
            if fresh:
                from utils.prebuilt.runtime_windows_host import observe_release
                try:
                    status = match_host(release, observe_release(release))
                except (OSError, ValueError, RuntimeError):
                    status = "awaiting_device_validation"
                with _status_lock:
                    now = time.monotonic()
                    for key in tuple(_status_cache):
                        if now - _status_cache[key][0] > _STATUS_TTL:
                            del _status_cache[key]
                    if len(_status_cache) >= 128:
                        _status_cache.clear()
                    _status_cache[digest] = (now, status)
            else:
                with _status_lock:
                    cached = _status_cache.get(digest)
                status = (
                    cached[1]
                    if cached and time.monotonic() - cached[0] <= _STATUS_TTL
                    else "awaiting_device_validation"
                )
            statuses.append((release.key, status))
    return HostContext(system, arch, tuple(statuses))
