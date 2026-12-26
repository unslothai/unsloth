# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Checked-in NVFP4 accuracy-gate verdicts; torch-free because the smoke probe reads this module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

GATE_RECORD_VERSION = 1

GATE_RECORD_PATH = Path(__file__).with_name("nvfp4_gate_record.json")

# Recorded for reference; no loader decision reads it.
REFINED_FIELD = "refined"

RECORD_KEY_FIELDS = ("family", "base_repo", "policy_id", "policy_version", "checkpoint_sha256")
RECORD_FIELDS = RECORD_KEY_FIELDS + (
    "repo_id",
    "filename",
    REFINED_FIELD,
    "all_pass",
    "num_pairs",
    "num_passed",
    "aggregates",
    "gates",
    "resolutions",
    "seeds",
    "cuda_graphs",
    "backend",
    "gpu",
    "versions",
    "gate_script_sha256",
    "run_date",
)

_CACHE: dict[tuple, tuple] = {}

FLASHINFER_DIST = "flashinfer-python"
_WARNED: set = set()


def _canonical(value: Any) -> str:
    try:
        from .diffusion_families import canonical_base
        return canonical_base(str(value or "").strip()).strip().lower()
    except Exception:  # noqa: BLE001 -- an unimportable registry just means "no canonicalisation"
        return str(value or "").strip().lower()


def load_gate_records(path: Any = None) -> tuple:
    """Never raises: an unreadable file is no evidence."""
    target = Path(path) if path is not None else GATE_RECORD_PATH
    try:
        stat = target.stat()
        key = (str(target), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return ()
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    try:
        parsed = json.loads(target.read_text(encoding = "utf-8"))
        records = parsed.get("records") if isinstance(parsed, dict) else None
        entries = tuple(record for record in (records or []) if isinstance(record, dict))
    except Exception:  # noqa: BLE001 -- see the docstring: no evidence, not an error
        entries = ()
    _CACHE[key] = entries
    return entries


def nvfp4_gate_records(
    family: Any,
    base_repo: Any,
    policy_id: Optional[str] = None,
    *,
    path: Any = None,
) -> tuple:
    fam = str(family or "").strip().lower()
    base = _canonical(base_repo)
    if not fam or not base:
        return ()
    wanted = str(policy_id).strip() if policy_id is not None else None
    matched = []
    for record in load_gate_records(path):
        if str(record.get("family", "")).strip().lower() != fam:
            continue
        if _canonical(record.get("base_repo")) != base:
            continue
        if wanted is not None and str(record.get("policy_id", "")).strip() != wanted:
            continue
        matched.append(dict(record))
    return tuple(matched)


def nvfp4_gate_record(
    family: Any,
    base_repo: Any,
    policy_id: Optional[str] = None,
    *,
    path: Any = None,
) -> Optional[dict]:
    matched = nvfp4_gate_records(family, base_repo, policy_id, path = path)
    return matched[0] if matched else None


def _passing_records(
    family: Any,
    base_repo: Any,
    *,
    path: Any = None,
) -> tuple:
    """A failure must not mask a later pass."""
    try:
        from .diffusion_nvfp4_policy import resolve_policy
        policy = resolve_policy(family, base_repo)
    except Exception:  # noqa: BLE001 -- an unresolvable policy is "not gated", never a load error
        return ()
    if policy is None:
        return ()
    passing = []
    for record in nvfp4_gate_records(family, base_repo, policy.policy_id, path = path):
        if record.get("all_pass") is not True:
            continue
        try:
            recorded = (str(record.get("policy_id", "")).strip(), int(record.get("policy_version")))
        except (TypeError, ValueError):
            continue
        if recorded == (str(policy.policy_id), int(policy.version)):
            passing.append(record)
    return tuple(passing)


def _passing_record(
    family: Any,
    base_repo: Any,
    *,
    path: Any = None,
) -> Optional[dict]:
    passing = _passing_records(family, base_repo, path = path)
    return passing[0] if passing else None


def nvfp4_gate_passed(
    family: Any,
    base_repo: Any,
    *,
    path: Any = None,
) -> bool:
    return _passing_record(family, base_repo, path = path) is not None


def nvfp4_gate_backends(
    family: Any,
    base_repo: Any,
    *,
    path: Any = None,
) -> tuple:
    backends: list[str] = []
    for record in _passing_records(family, base_repo, path = path):
        backend = str(record.get("backend") or "").strip().lower()
        if backend and backend not in backends:
            backends.append(backend)
    return tuple(backends)


def nvfp4_gate_backend(
    family: Any,
    base_repo: Any,
    *,
    path: Any = None,
) -> Optional[str]:
    backends = nvfp4_gate_backends(family, base_repo, path = path)
    return backends[0] if backends else None


def installed_flashinfer_version() -> Optional[str]:
    """A source or vendored copy has no dist metadata."""
    try:
        from importlib.metadata import version
        found = str(version(FLASHINFER_DIST)).strip()
        if found:
            return found
    except Exception:  # noqa: BLE001 -- missing or broken metadata reads as "unknown", never a load error
        pass
    try:
        import sys
        found = str(getattr(sys.modules.get("flashinfer"), "__version__", "") or "").strip()
        return found or None
    except Exception:  # noqa: BLE001
        return None


def record_flashinfer_versions(record: Any) -> tuple:
    """The measured version plus any later shown bit-identical on the gated checkpoints' layers."""
    versions = record.get("versions") if isinstance(record, dict) else None
    if not isinstance(versions, dict):
        return ()
    covered: list[str] = []
    measured = versions.get("flashinfer")
    if measured:
        covered.append(str(measured).strip())
    for extra in versions.get("flashinfer_bit_identical") or ():
        if extra and str(extra).strip() not in covered:
            covered.append(str(extra).strip())
    return tuple(covered)


def nvfp4_gate_flashinfer_mismatch(
    family: Any,
    base_repo: Any,
    *,
    installed: Any = None,
    path: Any = None,
    backend_active: bool = False,
) -> Optional[str]:
    """With backend_active, an unreadable version is NOT covered (fail closed)."""
    current = installed_flashinfer_version() if installed is None else str(installed).strip()
    if not current and not backend_active:
        return None
    covered: list[str] = []
    for record in _passing_records(family, base_repo, path = path):
        if str(record.get("backend") or "").strip().lower() != "flashinfer":
            continue
        versions = record_flashinfer_versions(record)
        if not versions:
            # A record that names no version predates the field.
            return None
        if current and current in versions:
            return None
        covered.extend(v for v in versions if v not in covered)
    if not covered:
        return None
    if not current:
        return (
            f"flashinfer's version could not be read, but the NVFP4 accuracy gate for {base_repo} was measured on "
            f"flashinfer {', '.join(covered)}; its kernels were not checked on this install"
        )
    return (
        f"flashinfer {current} is installed, but the NVFP4 accuracy gate for {base_repo} was measured on "
        f"flashinfer {', '.join(covered)}; its kernels were not checked on this version"
    )


def warn_flashinfer_mismatch_once(
    family: Any,
    base_repo: Any,
    logger: Any = None,
    *,
    backend_active: bool = False,
) -> Optional[str]:
    message = nvfp4_gate_flashinfer_mismatch(family, base_repo, backend_active = backend_active)
    if message is None:
        return None
    key = (str(family or "").lower(), _canonical(base_repo), installed_flashinfer_version())
    if key not in _WARNED:
        _WARNED.add(key)
        if logger is None:
            import logging
            logger = logging.getLogger(__name__)
        logger.warning(f"nvfp4.gate: {message}")
    return message
