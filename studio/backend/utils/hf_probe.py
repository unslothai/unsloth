# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Probe optional Hub files via metadata, since hf_hub_download can leave a dangling ref after a 404."""

from __future__ import annotations

from typing import Optional

from loggers import get_logger

logger = get_logger(__name__)


def hf_file_definitely_absent(
    repo_id: str,
    filename: str,
    *,
    repo_type: str = "model",
    revision: Optional[str] = None,
    token: Optional[str] = None,
    commits: Optional[list] = None,
) -> bool:
    """True only if the Hub confirms absence; other failures fall through to existing handling.
    ``commits`` collects the commit an answer was given for, a 404 included."""
    try:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

        from hub.utils.hf_tokens import call_with_anonymous_retry
    except Exception:  # noqa: BLE001 - an unimportable hub is the caller's problem, not ours
        return False

    try:
        url = hf_hub_url(
            repo_id = repo_id,
            filename = filename,
            repo_type = repo_type,
            revision = revision,
        )
        # A refused credential is not an answer about the file: ask once more without it.
        found = call_with_anonymous_retry(lambda sent: get_hf_file_metadata(url, token = sent), token)
        if commits is not None:
            commits.append(found.commit_hash)
    except LocalEntryNotFoundError:
        return False
    except EntryNotFoundError as exc:
        if commits is not None:
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            commits.append(headers.get("X-Repo-Commit"))
        return True
    except Exception as exc:  # noqa: BLE001 - no answer is not an answer of "absent"
        logger.debug("Could not probe %s for %s: %s", repo_id, filename, exc)
        return False
    return False


def is_repo_not_found(exc: BaseException) -> bool:
    """A gated repo subclasses this error but exists."""
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    return isinstance(exc, RepositoryNotFoundError) and not isinstance(exc, GatedRepoError)


def hub_repo_not_found(repo_id: str, token: Optional[str] = None) -> bool:
    """True only if the source says no such repo for this caller; other failures are no answer."""
    try:
        from huggingface_hub import HfApi

        from hub.utils.hf_tokens import call_with_anonymous_retry
        call_with_anonymous_retry(
            lambda sent: HfApi().model_info(repo_id, token = sent, timeout = 10.0), token
        )
    except Exception as exc:  # noqa: BLE001 - no answer is not an answer of "absent"
        return is_repo_not_found(exc)
    return False


def repo_not_found_message(repo_id: str) -> str:
    from utils.hub_settings import MODELSCOPE, active_source
    if active_source() == MODELSCOPE:
        return (
            f"{repo_id} is not on ModelScope. "
            "Switch the model source to Hugging Face in Settings to use it."
        )
    return (
        f"{repo_id} was not found on Hugging Face. "
        "Check the name, or set a token with access if the repository is private."
    )
