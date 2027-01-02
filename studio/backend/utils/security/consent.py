# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
from dataclasses import dataclass, field
from typing import Optional

from loggers import get_logger

from utils.account_context import is_owner_context
from utils.security.file_security import (
    CRITICAL_FINDINGS,
    MANAGED_REFUSED,
    NOT_ON_SOURCE,
    UNSCANNABLE,
)
from utils.security.remote_code_scan import (
    CRITICAL,
    HIGH,
    MEDIUM,
    RemoteCodeUnscannable,
    ScanResult,
    config_declares_auto_map,
    dynamic_module_copies,
    hub_config_path,
    remote_code_config_paths,
    versioned_config_paths,
    remote_code_fingerprint,
    repo_remote_code_files,
    scan_remote_code_files,
)

logger = get_logger(__name__)

MANAGED_REMOTE_CODE_OVERRIDE = "UNSLOTH_STUDIO_ALLOW_MANAGED_REMOTE_CODE"
MANAGED_REMOTE_CODE_REFUSAL = (
    "Remote code is off for managed accounts; the installation owner can enable it with "
    f"{MANAGED_REMOTE_CODE_OVERRIDE}=1"
)


def managed_remote_code_refused() -> bool:
    """Remote code runs unconfined, so managed accounts need the owner's whole-install opt-in."""
    if is_owner_context():
        return False
    return os.environ.get(MANAGED_REMOTE_CODE_OVERRIDE, "").lower() not in ("1", "true", "yes")


@dataclass
class RemoteCodeDecision:
    model_name: str
    has_remote_code: bool
    blocked: bool
    fingerprint: Optional[str]
    max_severity: Optional[str]
    findings_summary: str
    reason: str
    findings: list = field(default_factory = list)
    approvable: bool = True  # False for a hard block (user cannot override)
    block_cause: Optional[str] = None
    code_sources: list = field(default_factory = list)
    scanned: bool = True  # False when the owner turned the check off
    # For science_packages; never sent to the frontend.
    code_files: list = field(default_factory = list, repr = False)

    def blocked_message(self, subject: str = "Model") -> str:
        if self.max_severity:
            return (
                f"{subject} '{self.model_name}' ships custom code flagged as "
                f"{self.max_severity} by the security scan. Review and approve it to proceed."
            )
        return self.findings_summary or self.reason

    def response_payload(self) -> dict:
        return {
            "block_cause": self.block_cause,
            "error_kind": (
                "remote_code_consent_required" if self.approvable else "remote_code_blocked"
            ),
            "model_name": self.model_name,
            "has_remote_code": self.has_remote_code,
            "approvable": self.approvable,
            "fingerprint": self.fingerprint,
            "max_severity": self.max_severity,
            "findings": self.findings,
            "findings_summary": self.findings_summary,
            "reason": self.reason,
            "scanned": self.scanned,
        }


def _config_has_auto_map(
    model_name: str,
    hf_token: Optional[str] = None,
    *,
    load_subdirs = (),
) -> Optional[bool]:
    """Only a direct .gguf file is skipped; None means a config was unreadable, so scan."""
    if _is_direct_gguf_file_ref(model_name):
        return False
    configs = _load_remote_code_configs(model_name, hf_token, load_subdirs = load_subdirs)
    if configs is None:
        return None
    # Check every nesting level: composite models declare auto_map on a sub-config.
    if not any(
        config_declares_auto_map(cfg or {}) or _config_declares_model_file(cfg) for cfg in configs
    ):
        return False
    return True


def _config_declares_model_file(cfg) -> bool:
    """MLX loaders exec a config's model_file like an auto_map entry."""
    return isinstance(cfg, dict) and bool(cfg.get("model_file"))


def _is_direct_gguf_file_ref(model_name: str) -> bool:
    """A bare org/name.gguf is a repo id that can still ship auto_map, so it is scanned."""
    name = model_name or ""
    if not name.lower().endswith(".gguf"):
        return False
    try:
        from utils.paths import is_local_path, normalize_path
        if is_local_path(name):
            # A folder named *.gguf is a model folder, auto_map and all.
            return not os.path.isdir(os.path.expanduser(normalize_path(name)))
    except Exception:
        pass
    return name.count("/") >= 2


def _load_remote_code_configs(
    model_name: str,
    hf_token: Optional[str] = None,
    *,
    load_subdirs = (),
) -> Optional[list]:
    """Returns [] only when no config exists, None when one is unreadable so the caller scans."""
    import json
    from pathlib import Path

    try:
        from utils.paths import is_local_path, normalize_path

        names = list(remote_code_config_paths(load_subdirs))
        if is_local_path(model_name):
            root = Path(normalize_path(model_name)).expanduser()
            configs = []
            if root.is_file():
                # AutoConfig reads a JSON file path as the config itself and imports its auto_map.
                try:
                    configs.append(json.loads(root.read_text(encoding = "utf-8-sig")))
                except ValueError:
                    pass
                root = root.parent
            for name in names:
                p = root.joinpath(*Path(name).parts)
                if p.is_file():
                    configs.append(json.loads(p.read_text(encoding = "utf-8-sig")))
                    names.extend(
                        [n for n in versioned_config_paths(name, configs[-1]) if n not in names]
                    )
            return configs

        configs = []
        commits: list = []
        for name in names:
            try:
                p = hub_config_path(model_name, name, hf_token, commits)
            except Exception:
                # A transient or auth failure is not "absent": return None so the caller scans.
                return None
            if p is not None:
                configs.append(json.loads(Path(p).read_text(encoding = "utf-8-sig")))
                names.extend(
                    [n for n in versioned_config_paths(name, configs[-1]) if n not in names]
                )
        return configs
    except Exception as exc:
        logger.debug("auto_map check could not read config for %s: %s", model_name, exc)
        return None


def _unscannable_decision(target: str, *, declared: bool, missing: bool) -> RemoteCodeDecision:
    from utils.hf_probe import repo_not_found_message
    from utils.hub_settings import active_source_label

    if not declared and missing:
        logger.warning(
            "Blocking load of '%s': the repo was not found on %s, so it could not be scanned.",
            target,
            active_source_label(),
        )
        return RemoteCodeDecision(
            target,
            False,
            True,
            None,
            None,
            repo_not_found_message(target),
            "blocked: repo not found on the model source",
            approvable = False,
            block_cause = NOT_ON_SOURCE,
        )
    logger.warning(
        "Blocking trust_remote_code load of '%s': %s could not be downloaded and scanned.",
        target,
        "remote code present (auto_map) but it" if declared else "its configs or code",
    )
    return RemoteCodeDecision(
        target,
        True,
        True,
        None,
        None,
        (
            "Remote code is present (auto_map) but could not be downloaded and scanned."
            if declared
            else f"Could not read this model from {active_source_label()} to check it for "
            "custom code, so it could not be downloaded and scanned."
        )
        + " Retry when the repo is reachable and the correct token is set.",
        "blocked: remote code could not be scanned",
        approvable = False,
        block_cause = UNSCANNABLE,
    )


def evaluate_remote_code_consent(
    model_name: str,
    hf_token: Optional[str] = None,
    *,
    trust_remote_code: bool,
    approved_fingerprint: Optional[str] = None,
    trusted_org: Optional[bool] = None,
    subject: Optional[str] = None,
) -> RemoteCodeDecision:
    return evaluate_remote_code_consent_for_targets(
        [model_name],
        hf_token,
        trust_remote_code = trust_remote_code,
        approved_fingerprint = approved_fingerprint,
        subject = subject,
    )


def _fingerprint_target_key(target: str) -> str:
    try:
        import os
        from pathlib import Path

        from utils.paths import is_local_path, normalize_path

        if is_local_path(target):
            path = Path(normalize_path(target)).expanduser().resolve(strict = False)
            return os.path.normcase(str(path))
    except Exception:
        return target
    return target.lower()


def _managed_refusal(primary: str) -> RemoteCodeDecision:
    return RemoteCodeDecision(
        primary,
        True,
        True,
        None,
        None,
        "",
        MANAGED_REMOTE_CODE_REFUSAL,
        approvable = False,
        block_cause = MANAGED_REFUSED,
    )


def _shown_source(target: str) -> str:
    from pathlib import Path

    from utils.paths import is_local_path, normalize_path

    if is_local_path(target):
        path = Path(normalize_path(target)).expanduser()
        if path.is_file():
            return str(path.parent)
    return target


def _code_sources(origins: dict) -> list:
    grouped: dict = {}
    for source, filename in origins.values():
        entry = grouped.setdefault(_fingerprint_target_key(source), (source, set()))
        entry[1].add(filename)
    return [{"source": source, "files": sorted(names)} for source, names in grouped.values()]


def _readable_findings(findings: list, origins: dict, *, name_source: bool) -> list:
    for finding in findings:
        if finding["file"] in origins:
            source, filename = origins[finding["file"]]
            finding["file"] = f"{source}/{filename}" if name_source else filename
    return findings


_MAX_ADAPTER_CHAIN = 4


def _adapter_base_of(target: str, hf_token) -> Optional[str]:
    import json
    from pathlib import Path

    from utils.datasets.remote_images import is_network_share

    if is_network_share(target):
        return None
    try:
        cfg = Path(target) / "adapter_config.json"
        if cfg.is_file():
            base = json.loads(cfg.read_text(encoding = "utf-8-sig")).get("base_model_name_or_path")
        else:
            from utils.transformers_version import _remote_lora_base
            base = _remote_lora_base(target, hf_token = hf_token or None)
    except Exception:
        return None
    if not isinstance(base, str) or not base.strip() or is_network_share(base.strip()):
        return None
    return base.strip()


def _discovered_root_allowed(path: str) -> bool:
    """Managed accounts scan a config-discovered root only in their workspace: scans return snippets."""
    from pathlib import Path

    from utils.paths.storage_roots import within_account

    try:
        if not Path(path).exists():
            return True  # a Hub id
        return within_account(Path(path))
    except (OSError, ValueError):
        return False


# GGUF export runs the converter on this EAGLE-3 drafter folder under the load's trust.
_DRAFTER_SUBDIR = "eagle3"


def _local_drafter_dir(target: str) -> Optional[str]:
    from pathlib import Path

    from utils.datasets.remote_images import is_network_share

    if is_network_share(target):
        return None
    try:
        drafter = Path(target) / _DRAFTER_SUBDIR
        if not (drafter / "config.json").is_file() or not _discovered_root_allowed(str(drafter)):
            return None
        return str(drafter)
    except (OSError, ValueError):
        return None


def _with_adapter_chains(targets, hf_token) -> list:
    """transformers runs auto_map code along adapter chains, so every model there is scanned."""
    out = list(targets)
    seen = set(out)
    for target in list(targets):
        drafter = _local_drafter_dir(target)
        if drafter and drafter not in seen:
            seen.add(drafter)
            out.append(drafter)
        current = target
        for _ in range(_MAX_ADAPTER_CHAIN):
            nxt = _adapter_base_of(current, hf_token)
            if not nxt or nxt in seen or not _discovered_root_allowed(nxt):
                break
            seen.add(nxt)
            out.append(nxt)
            current = nxt
    return out


def evaluate_remote_code_consent_for_targets(
    targets,
    hf_token: Optional[str] = None,
    *,
    trust_remote_code: bool,
    approved_fingerprint: Optional[str] = None,
    subject: Optional[str] = None,
    load_subdirs_by_target = None,
) -> RemoteCodeDecision:
    """One fingerprint over all targets; a prior approval skips the dialog, never the scan. Without the scan the
    code still has to be readable and the dialog still asks."""
    from utils.model_check_settings import REMOTE_CODE_CHECK, model_check_enabled

    targets = [t for t in dict.fromkeys(targets) if t]
    primary = targets[0] if targets else ""

    if not trust_remote_code:
        return RemoteCodeDecision(
            primary, False, False, None, None, "", "trust_remote_code disabled"
        )

    # A stored approval needs the current ruleset and, if resolvable, its commit SHA; scan and CRITICAL block remain.
    caller_approved_fingerprint = approved_fingerprint
    scanned = model_check_enabled(REMOTE_CODE_CHECK)
    _stored = None
    if subject:
        from utils.security import remote_code_approvals

        _ak = remote_code_approvals.approval_target_key(targets)
        _stored = remote_code_approvals.lookup(subject, _ak)
        # Code approved without a scan is asked about again once the check is back on.
        if _stored is not None and (
            not scanned or _stored.scanner_version == remote_code_approvals.SCANNER_VERSION
        ):
            _sha = remote_code_approvals.resolve_combined_sha(targets, hf_token)
            if _sha is None or _sha == _stored.commit_sha:
                approved_fingerprint = approved_fingerprint or _stored.fingerprint

    # If any target's code is present but unscannable, the whole load fails closed.
    combined: dict = {}
    origins: dict = {}
    code_files: list = []
    has_remote_code = False
    load_subdirs_by_target = load_subdirs_by_target or {}
    for target in _with_adapter_chains(targets, hf_token):
        load_subdirs = tuple(load_subdirs_by_target.get(target, ()))
        scan_kwargs = {"load_subdirs": load_subdirs} if load_subdirs else {}
        declares_code = _config_has_auto_map(target, hf_token, **scan_kwargs)
        if declares_code is False:
            continue
        if declares_code is True and managed_remote_code_refused():
            return _managed_refusal(primary)
        try:
            files = repo_remote_code_files(target, hf_token = hf_token, **scan_kwargs)
        except RemoteCodeUnscannable:
            from huggingface_hub import constants
            from utils.hf_probe import hub_repo_not_found
            from utils.hub_settings import MODELSCOPE, active_source
            from utils.paths import is_local_path
            from utils.utils import hf_cache_snapshot_dir_for_repo

            declared = declares_code is True
            on_modelscope = active_source() == MODELSCOPE
            remote = not is_local_path(target)
            # Use the Hub client's offline flag: a Studio-only offline spelling still allows downloads.
            offline = remote and bool(constants.HF_HUB_OFFLINE)
            missing = (
                not offline
                and (on_modelscope or not declared)
                and remote
                and hub_repo_not_found(target, hf_token)
            )
            # HF's 404 may only mean private, so only ModelScope's counts; offline, only the cached snapshot can run.
            snapshot = (
                hf_cache_snapshot_dir_for_repo(target)
                if offline or (missing and on_modelscope)
                else None
            )
            if snapshot is None:
                return _unscannable_decision(target, declared = declared, missing = missing)
            if _config_has_auto_map(str(snapshot), hf_token, **scan_kwargs) is False:
                continue
            try:
                files = repo_remote_code_files(str(snapshot), hf_token = hf_token, **scan_kwargs)
                for name, body in dynamic_module_copies(snapshot.name).items():
                    files.setdefault(name, body)
            except RemoteCodeUnscannable:
                return _unscannable_decision(target, declared = True, missing = False)
        has_remote_code = True
        code_files.append(files)
        # Namespace filenames by target so two repos' same-named files stay distinct.
        target_key = _fingerprint_target_key(target)
        external = getattr(files, "external", {})
        source = _shown_source(target)
        for filename, body in files.items():
            combined[f"{target_key}\0{filename}"] = body
            origins[f"{target_key}\0{filename}"] = external.get(filename, (source, filename))

    if not has_remote_code:
        return RemoteCodeDecision(
            primary, False, False, None, None, "", "no auto_map; trust_remote_code is a no-op"
        )

    if not combined:
        return RemoteCodeDecision(
            primary,
            False,
            False,
            None,
            None,
            "",
            "auto_map declared but no executable code present; trust_remote_code is a no-op",
        )

    if managed_remote_code_refused():
        return _managed_refusal(primary)

    result = scan_remote_code_files(combined) if scanned else ScanResult([])
    code_sources = _code_sources(origins)
    fingerprint = remote_code_fingerprint(combined)
    sev = result.max_severity

    # CRITICAL is never approvable; a fingerprint pins approval for lower severities only.
    approvable = sev != CRITICAL
    approved = (
        approvable and approved_fingerprint is not None and approved_fingerprint == fingerprint
    )

    if sev == CRITICAL:
        blocked, reason = True, "blocked: scan found CRITICAL patterns"
    elif approved:
        blocked, reason = False, "approved by fingerprint"
    elif sev == HIGH:
        blocked, reason = True, "blocked: scan found HIGH patterns; approval required"
    elif sev == MEDIUM:
        # MEDIUM needs pinned approval too, so trust_remote_code=True alone cannot run flagged code.
        blocked, reason = True, "blocked: scan found MEDIUM patterns; approval required"
    else:
        blocked = False
        reason = "allowed: no high-risk patterns" if scanned else "allowed: the check is off"

    if blocked:
        logger.warning(
            "Blocking trust_remote_code load of '%s': scan severity %s (fingerprint %s)",
            primary,
            sev,
            fingerprint[:12],
        )

    # Persist only the caller's own matching approval, not one seeded from the cache.
    if approved and subject and caller_approved_fingerprint == fingerprint:
        from utils.security import remote_code_approvals

        severity, scanner_version = sev, remote_code_approvals.SCANNER_VERSION
        if not scanned:
            # The same code keeps what an earlier scan said of it.
            same = _stored is not None and _stored.fingerprint == fingerprint
            severity = _stored.max_severity if same else None
            scanner_version = _stored.scanner_version if same else 0
        remote_code_approvals.record(
            subject,
            remote_code_approvals.approval_target_key(targets),
            commit_sha = remote_code_approvals.resolve_combined_sha(targets, hf_token),
            fingerprint = fingerprint,
            max_severity = severity,
            scanner_version = scanner_version,
        )

    return RemoteCodeDecision(
        primary,
        True,
        blocked,
        fingerprint,
        sev,
        result.summary() if scanned else "",
        reason,
        findings = _readable_findings(
            result.findings_payload(), origins, name_source = len(code_sources) > 1
        ),
        approvable = approvable,
        block_cause = CRITICAL_FINDINGS if sev == CRITICAL else None,
        code_sources = code_sources,
        scanned = scanned,
        code_files = code_files,
    )
