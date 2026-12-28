# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import time
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator, Optional

from core.inference import gallery_flags
from loggers import get_logger
from utils.account_context import current_account_id

logger = get_logger(__name__)

temporary_chat: ContextVar[Optional[str]] = ContextVar("temporary_chat", default = None)

_KEEP_S = 24 * 3600
# Drafts whose first message named their chat: an edit may still end under the draft's key.
_named: OrderedDict[tuple[str, str], str] = OrderedDict()
_MAX_NAMED = 256


@contextmanager
def made_in(chat_id: Optional[str]) -> Iterator[None]:
    """``chat_id`` names an unsaved chat (the page's draft key before its first message); None changes nothing."""
    if chat_id is None:
        yield
        return
    token = temporary_chat.set(chat_id)
    try:
        yield
    finally:
        temporary_chat.reset(token)


def _galleries() -> tuple:
    from core.inference import audio_gallery, image_gallery, transcript_gallery, video_gallery
    return image_gallery, video_gallery, audio_gallery, transcript_gallery


def _saved(chat_id: str) -> bool:
    # A failed save can leave the thread row without messages.
    from storage.studio_db import chat_thread_has_messages
    return chat_thread_has_messages(chat_id)


def unsaved_chats() -> set[str]:
    chats: set[str] = set()
    for gallery in _galleries():
        try:
            chats.update(
                held["chat"] for held in gallery_flags.held(gallery.gallery_dir()).values()
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("temporary_media.holds_unreadable: %s", exc)
    return {chat_id for chat_id in chats if not _saved(chat_id)}


def hold(
    directory: Path,
    item_id: str,
    source_id: Optional[str] = None,
) -> None:
    """Call before the item's file is in place, or a listing may show it. An edit of a held picture is held with it."""
    chat_id = temporary_chat.get()
    if chat_id is None and source_id:
        chat_id = gallery_flags.held(directory).get(source_id, {}).get("chat")
    if chat_id is None:
        return
    with gallery_flags.exclusive(directory):
        chat_id = _named.get((current_account_id(), chat_id), chat_id)
        if not _saved(chat_id):
            gallery_flags.hold_locked(directory, item_id, chat_id)


def name_draft(draft: str, chat_id: str) -> None:
    """The first message of an unsaved chat: what was made before it is held with that chat from now on."""
    _named[current_account_id(), draft] = chat_id
    while len(_named) > _MAX_NAMED:
        _named.popitem(last = False)
    for gallery in _galleries():
        try:
            gallery_flags.rename_hold(gallery.gallery_dir(), draft, chat_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("temporary_media.name_draft_failed: %s", exc)


def release(chat_id: str) -> None:
    for gallery in _galleries():
        try:
            gallery_flags.release(gallery.gallery_dir(), chat_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("temporary_media.release_failed: %s", exc)


def _expire(gallery, directory: Path, item_id: str) -> None:
    from core.inference import video_gallery
    from storage.studio_db import get_chat_thread

    with gallery_flags.exclusive(directory):
        # Recheck under the lock: a save since the scan may have released the item.
        held = gallery_flags.held(directory).get(item_id)
        if held is None or _saved(held["chat"]):
            return
        try:
            deleted = gallery.delete(item_id)
        except OSError as exc:
            logger.warning("temporary_media.delete_failed: %s", exc)
            return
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
    cutoff = time.time() - _KEEP_S
    for gallery in _galleries():
        try:
            directory = gallery.gallery_dir()
            for item_id, held in gallery_flags.held(directory).items():
                if _saved(held["chat"]):
                    gallery_flags.release(directory, held["chat"])
                elif held["at"] < cutoff:
                    _expire(gallery, directory, item_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("temporary_media.sweep_failed: %s", exc)
