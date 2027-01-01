# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The memory files as a conversation is shown them: fixed until it is compacted. What changes in the
meantime comes with the owner's next message, because a changed system prompt makes the model read
the whole conversation again."""

from __future__ import annotations

import hashlib
import re
from typing import Optional

from core.claw import store, workspace

STATE_KEY = "memory_views"
KEPT_CONVERSATIONS = 8
NOTE_CHARS = 1600
LINE_CHARS = 300
GONE_KEY = "memory_gone"
KEPT_GONE = 1000


def _compacted_at(thread_id: str) -> Optional[list]:
    """Where the newest reply's prompt began: another place means that Studio rebuilt the prompt."""
    from core.scheduled_tasks.scheduler import _shown_branch
    from storage import studio_db

    if not studio_db.chat_thread_has_context_truncation(thread_id):
        return None
    for message in reversed(_shown_branch(studio_db.list_chat_messages(thread_id))):
        metadata = message.get("metadata") or {}
        if message.get("role") == "assistant" and "delivery" not in (metadata.get("claw") or {}):
            cut = metadata.get("contextTruncation")
            # None gone means that only earlier thoughts were left out: the prompt still begins as before.
            if not isinstance(cut, dict) or cut.get("boundary_messages") == 0:
                return None
            return [cut.get("boundary_messages"), cut.get("boundary_anchor")]
    return None


def _lines(text: str) -> list[str]:
    return [line.rstrip() for line in text.splitlines() if line.strip()]


def _moved(before: dict[str, str], after: dict[str, str]) -> bool:
    """Whether lines that stay are at another place, or there another number of times: the heading above a
    line can say whom it is about, and a note of what came and went does not show that."""
    for name, text in after.items():
        old, new = _lines(before.get(name, "")), _lines(text)
        both = set(old) & set(new)
        if [line for line in old if line in both] != [line for line in new if line in both]:
            return True
    return False


def _changes(before: dict[str, str], after: dict[str, str]) -> str:
    """The lines exactly as they stand in the file: a model copies them into its next edit."""
    out = []
    for name, text in after.items():
        old, new = _lines(before.get(name, "")), _lines(text)
        for title, here, there in (("No longer in", old, new), ("Now in", new, old)):
            if changed := [line[:LINE_CHARS] for line in here if line not in there]:
                out += [f"{title} {name}:", *changed]
    return "\n".join(out)


def names(text: str) -> set[str]:
    """Numbers and names: what a note says about its subject. Hashed, so a forgotten one is not kept."""
    words = (w for w in re.findall(r"\w{3,}", text) if not w.islower() or not w.isalpha())
    return {hashlib.sha256(word.encode()).hexdigest()[:16] for word in words}


def gone() -> set[str]:
    """Names and numbers that were corrected or deleted in the memory files, by whoever did it."""
    text = "\n".join(workspace.shown_files().values())
    known = store.get_state(GONE_KEY) or {}
    now, before = names(text), set(known.get("now") or [])
    words = known.get("gone") or []
    if now != before:
        words = [w for w in words if w not in now] + sorted(before - now)
        store.set_state(GONE_KEY, {"now": sorted(now), "gone": words[-KEPT_GONE:]})
    return set(words)


def held(thread_id: Optional[str], window: Optional[int]) -> Optional[dict[str, str]]:
    view = store.get_state(STATE_KEY, {}).get(thread_id or "")
    return view["files"] if view and view["key"][0] == window else None


def update(thread_id: str, window: Optional[int]) -> tuple[dict[str, str], str]:
    """The files to show in the system prompt, and what to tell about changes since."""
    views = store.get_state(STATE_KEY, {})
    view, now, note = views.pop(thread_id, None), workspace.shown_files(), ""
    key = [window, _compacted_at(thread_id)]
    if view is not None and view["key"] == key:
        if view["told"] == now:
            return view["files"], ""
        note = _changes(view["told"], now)
        if _moved(view["told"], now):
            view = None
    if view is None or view["key"] != key or len(note) > NOTE_CHARS:
        view, note = {"key": key, "files": now}, ""
    views[thread_id] = {**view, "told": now}
    store.set_state(STATE_KEY, dict(list(views.items())[-KEPT_CONVERSATIONS:]))
    if note:
        note = f"[Your memory files have changed since you were shown them.\n{note}\n]"
    return view["files"], note
