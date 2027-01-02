# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import importlib.machinery
import re
import sys


_REASON_SAC_OR_POLICY = "Smart App Control or an Application Control policy blocked the image"
_REASON_ADMIN_POLICY = "an Application Control policy blocked this program"
_REASON_SMART_APP_CONTROL = "Smart App Control blocked this program"
_REASON_INVALID_HASH_STATUS = (
    "the image failed code integrity validation (invalid or missing signature)"
)
_REASON_INVALID_HASH_WINERROR = "Windows could not verify the digital signature of the image"

# NTSTATUS refusals: SAC facility, INVALID_IMAGE_HASH, FAIL_FAST_EXCEPTION.
_BLOCK_STATUS_CODES = {
    0xC0E90002: _REASON_SAC_OR_POLICY,
    0xC0000428: _REASON_INVALID_HASH_STATUS,
    0xC0000602: "the image was refused by a code integrity fail-fast",
}

# winerror equivalents; CI_BLOCKED is from unslothai/unsloth#6648.
_BLOCK_WINERRORS = {
    577: _REASON_INVALID_HASH_WINERROR,
    1260: _REASON_ADMIN_POLICY,
    4551: _REASON_SAC_OR_POLICY,
}

_ADMIN_POLICY_REASONS = frozenset({_REASON_ADMIN_POLICY})
_SMART_APP_CONTROL_REASONS = frozenset({_REASON_SMART_APP_CONTROL})

# A hash mismatch can be corruption, not policy, so do not deny that.
_INVALID_HASH_REASONS = frozenset({_REASON_INVALID_HASH_STATUS, _REASON_INVALID_HASH_WINERROR})

_STATUS_TEXT_RE = re.compile(r"0x(c0e90002|c0000428|c0000602)\b", re.IGNORECASE)
_BAD_IMAGE_RE = re.compile(
    r"is either not designed to run on Windows or it contains an error", re.IGNORECASE
)
_SAC_TEXT_RE = re.compile(r"blocked by smart app control", re.IGNORECASE)
_ADMIN_POLICY_TEXT_RE = re.compile(r"blocked by group policy", re.IGNORECASE)
_POLICY_VIOLATION_TEXT_RE = re.compile(r"application control policy has blocked", re.IGNORECASE)
# Must match the text unsloth/_windows_refused_libraries.py writes; no other error text names a torch DLL.
_IMPORT_HOOK_TEXT_RE = re.compile(
    r"Smart App Control blocked (?P<file>.+?) \(or a library it loads\)"
    r".*?(?P<advice>If it stays blocked, .+? )?Windows said:",
    re.DOTALL,
)


def is_bad_image_text(error: object) -> bool:
    text = error if isinstance(error, str) else str(error)
    return bool(text) and _BAD_IMAGE_RE.search(text) is not None


def smart_app_control_is_on() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg
        key = r"SYSTEM\CurrentControlSet\Control\CI\Policy"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as policy:
            return winreg.QueryValueEx(policy, "VerifiedAndReputablePolicyState")[0] == 1
    except (ImportError, OSError):
        return False


@functools.lru_cache(maxsize = 1)
def _local_violation_text() -> str:
    """A failed import carries only Windows' translated 4551 text, no code."""
    if sys.platform != "win32":
        return ""
    try:
        import ctypes
        text = ctypes.FormatError(4551).strip().rstrip(".").lower()
    except Exception:  # noqa: BLE001
        return ""
    return "" if "<" in text else text


def code_integrity_block_reason(error: object) -> str | None:
    winerror = getattr(error, "winerror", None)
    if isinstance(winerror, int):
        reason = _BLOCK_WINERRORS.get(winerror)
        if reason is not None:
            return reason
        # winerror also carries the raw NTSTATUS on some launch failures.
        reason = _BLOCK_STATUS_CODES.get(winerror & 0xFFFFFFFF)
        if reason is not None:
            return reason

    returncode = getattr(error, "returncode", None)
    if isinstance(error, int):
        returncode = error
    if isinstance(returncode, int):
        # A negative return code is the same status read as signed.
        reason = _BLOCK_STATUS_CODES.get(returncode & 0xFFFFFFFF)
        if reason is not None:
            return reason

    text = error if isinstance(error, str) else str(error)
    if not text:
        return None
    match = _STATUS_TEXT_RE.search(text)
    if match is not None:
        return _BLOCK_STATUS_CODES[int(match.group(1), 16)]
    if _SAC_TEXT_RE.search(text):
        return _REASON_SMART_APP_CONTROL
    if _ADMIN_POLICY_TEXT_RE.search(text):
        return _REASON_ADMIN_POLICY
    local = _local_violation_text()
    if _POLICY_VIOLATION_TEXT_RE.search(text) or (local and local in text.lower()):
        return _REASON_SAC_OR_POLICY
    # "Bad Image" alone is not a block: a corrupt DLL prints it too.
    return None


def is_policy_refusal(error: object) -> bool:
    return code_integrity_block_reason(error) == _REASON_SAC_OR_POLICY


def code_integrity_user_message(binary: str, reason: str) -> str:
    if reason in _INVALID_HASH_REASONS:
        return (
            f"Windows refused to load part of the local model runtime: {reason}. "
            f"The refused file is under {binary}. "
            "Windows reports this both for a file a code integrity policy will not "
            "accept and for one that is damaged or was downloaded incompletely, so "
            "the error alone does not say which. Reinstalling the local runtime "
            "replaces the files and clears the damaged case. If it fails again after "
            "that, it is a policy: Smart App Control has no per-application exception "
            "and turning it off in Windows Security under App & browser control is "
            "the only local workaround, while on a device managed by an administrator "
            "the policy is theirs to change."
        )
    opening = (
        f"Windows blocked part of the local model runtime: {reason}. "
        f"The blocked file is under {binary}. "
        "This is a Windows code integrity policy refusing to load code it does not "
        "recognise, not a corrupt download, so reinstalling or running as "
        "administrator will not clear it. "
    )
    if reason in _ADMIN_POLICY_REASONS:
        return opening + (
            "The policy is set by whoever administers this device (AppLocker, WDAC "
            "or Group Policy) and can only be changed there, so ask them to allow "
            "the files in that folder. Turning off Smart App Control does not "
            "affect an administrator policy."
        )
    if reason in _SMART_APP_CONTROL_REASONS:
        return opening + (
            "Smart App Control has no per-application exception; turning it off in "
            "Windows Security under App & browser control is the only local workaround."
        )
    return opening + (
        "If Smart App Control is on, it has no per-application exception and turning "
        "it off in Windows Security under App & browser control is the only local "
        "workaround. If this device is managed by an administrator, the policy is "
        "theirs to change and turning off Smart App Control will not help."
    )


def refused_library_message(
    error: BaseException,
    feature: str,
    *,
    rest_works: bool = True,
) -> str | None:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        reason = (
            code_integrity_block_reason(current)
            if isinstance(current, (ImportError, OSError))
            else None
        )
        # An invalid hash can be a damaged file, so "try again" is no answer to it.
        if reason is not None and reason not in _INVALID_HASH_REASONS:
            hook = _IMPORT_HOOK_TEXT_RE.search(str(current))
            path = getattr(current, "path", None) or getattr(current, "filename", None)
            path = path or (hook["file"] if hook else None)
            name = getattr(current, "name", None) or path
            name = re.split(r"[\\/]", str(name))[-1] if name else ""
            library = f"a library ({name})" if name else "a library"
            return (
                f"{feature} is not available: Windows blocked {library} that it needs. This comes from Smart App "
                "Control or another Application Control policy, not from a broken install. Windows can allow a file "
                "after it has checked it, so try again in a few minutes."
                + (f" {hook['advice'].strip()}" if hook and hook["advice"] else "")
                + (" The rest of Unsloth still works." if rest_works else "")
            )
        current = current.__cause__ or current.__context__
    return None


def _refused_in_this_process() -> list[str]:
    """Files the import hook (unsloth/_windows_refused_libraries.py) could not load, in the order first refused."""
    hook = importlib.machinery.ExtensionFileLoader.create_module
    refused = getattr(hook, "__globals__", {}).get("_still_refused", ())
    return list(dict.fromkeys(re.split(r"[\\/]", str(file))[-1] for _, file, _ in refused))


def _names_missing_torch(error: BaseException | None) -> bool:
    while error is not None:
        if isinstance(error, ModuleNotFoundError) and (error.name or "").split(".")[0] == "torch":
            return True
        error = error.__cause__ or error.__context__
    return False


def failed_import_message(
    error: BaseException,
    feature: str,
    otherwise: str | None = None,
) -> str:
    """A refused library can end in an ImportError further on that no longer names it."""
    message = refused_library_message(error, feature)
    if message is not None:
        return message
    from core.inference.torch_free import torch_absent, torch_required_for

    # The pages answer this wording with the upgrade; the import error only names a module.
    if _names_missing_torch(error) and torch_absent():
        return torch_required_for(feature)
    message = f"Failed to import ML libraries: {error}" if otherwise is None else otherwise
    refused = _refused_in_this_process()
    if refused:
        message = (
            f"{message.rstrip('. ')}. Windows Smart App Control blocked {', '.join(refused[-3:])}, which can be the "
            "cause. If so, this is not a broken install: Windows can allow a file after it has checked it, so try "
            "again in a few minutes."
        )
    return message
