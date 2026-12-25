# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keeps what a temporary chat makes out of the galleries and the Library until that chat is saved"""

from __future__ import annotations

import time
from contextvars import ContextVar
from pathlib import Path
from typing import Optional

from core.inference import gallery_flags
from loggers import get_logger

logger = get_logger(__name__)

# The id of the temporary chat this request answers; None for every other request.
temporary_chat: ContextVar[Optional[str]] = ContextVar("temporary_chat", default = None)

# A page can outlive a restart with its temporary chat still open, and save it then.
_KEEP_S = 24 * 3600


def _galleries() -> tuple:
    from core.inference import audio_gallery, image_gallery, transcript_gallery, video_gallery
    return image_gallery, video_gallery, audio_gallery, transcript_gallery


def _saved(chat_id: str) -> bool:
    # A save that failed can leave the thread row behind without its messages.
    from storage.studio_db import chat_thread_has_messages
    return chat_thread_has_messages(chat_id)


def unsaved_chats() -> set[str]:
    chats: set[str] = set()
    for gallery in _galleries():
        try:
            chats.update(
                held["chat"] for held in gallery_flags.held(gallery.gallery_dir()).values()
            )
        except Exception as exc:  # noqa: BLE001 -- one unavailable gallery must not hide the others' holds
            logger.warning("temporary_media.holds_unreadable: %s", exc)
    return {chat_id for chat_id in chats if not _saved(chat_id)}


def hold(directory: Path, item_id: str) -> None:
    """Called before the item's file is in place, so no listing sees it first."""
    chat_id = temporary_chat.get()
    if chat_id is None:
        return
    with gallery_flags.exclusive(directory):
        # Read under the lock: a chat saved during the render has already released its items.
        if not _saved(chat_id):
            gallery_flags.hold_locked(directory, item_id, chat_id)


def release(chat_id: str) -> None:
    for gallery in _galleries():
        try:
            gallery_flags.release(gallery.gallery_dir(), chat_id)
        except Exception as exc:  # noqa: BLE001 -- the chat is saved; sweep() releases what is left
            logger.warning("temporary_media.release_failed: %s", exc)


def _expire(gallery, directory: Path, item_id: str) -> None:
    from core.inference import video_gallery
    from storage.studio_db import get_chat_thread

    with gallery_flags.exclusive(directory):
        # Again under the lock: a save since the scan has released it, and it must not be deleted.
        held = gallery_flags.held(directory).get(item_id)
        if held is None or _saved(held["chat"]):
            return
        try:
            deleted = gallery.delete(item_id)
        except OSError as exc:
            logger.warning("temporary_media.delete_failed: %s", exc)
            return
        # Still on disk: it stays unlisted and the next sweep retries.
        if not deleted and any(directory.glob(f"{item_id}.*")):
            return
        if get_chat_thread(held["chat"]) is None:
            gallery_flags.forget_locked(directory, [item_id])
        else:
            # A failed save left this row: the hold keeps the chat's own copy unlisted.
            gallery_flags.hold_locked(directory, item_id, held["chat"])
    if gallery is video_gallery:
        gallery.forget_job(item_id)


def sweep() -> None:
    """Deletes what temporary chats left behind, a day after it was made."""
    cutoff = time.time() - _KEEP_S
    for gallery in _galleries():
        try:
            directory = gallery.gallery_dir()
            for item_id, held in gallery_flags.held(directory).items():
                if _saved(held["chat"]):
                    gallery_flags.release(directory, held["chat"])
                elif held["at"] < cutoff:
                    _expire(gallery, directory, item_id)
        except Exception as exc:  # noqa: BLE001 -- housekeeping
            logger.warning("temporary_media.sweep_failed: %s", exc)
