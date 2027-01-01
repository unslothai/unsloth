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


_HEADING = re.compile(r"\s*(#{1,6})\s")


def _lines(text: str) -> list[tuple[tuple[str, ...], str]]:
    """Every line with the headings that it stands under: they can say whom it is about."""
    found, above = [], []
    for line in text.splitlines():
        if not (line := line.rstrip()):
            continue
        heading = _HEADING.match(line)
        level = len(heading.group(1)) if heading else 7
        above = [(at, title) for at, title in above if at < level]
        found.append((tuple(title for _, title in above), line))
        if heading:
            above.append((level, line))
    return found


def _shown_by_note(before: dict[str, str], after: dict[str, str]) -> bool:
    """Whether a note of what came and went tells it all: no line that stays is at another place or under other
    headings, and none of the changed ones is too long for a note."""
    for name, text in after.items():
        old, new = _lines(before.get(name, "")), _lines(text)
        both = {line for _, line in old} & {line for _, line in new}
        if [item for item in old if item[1] in both] != [item for item in new if item[1] in both]:
            return False
        if any(len(line) > LINE_CHARS for _, line in (*old, *new) if line not in both):
            return False
    return True


def _changes(before: dict[str, str], after: dict[str, str]) -> str:
    """The lines exactly as they stand in the file: a model copies them into its next edit."""
    out = []
    for name, text in after.items():
        old, new = _lines(before.get(name, "")), _lines(text)
        for title, here, there in (("No longer in", old, new), ("Now in", new, old)):
            other = {line for _, line in there}
            if not (changed := [item for item in here if item[1] not in other]):
                continue
            out.append(f"{title} {name}:")
            under: tuple[str, ...] = ()
            for headings, line in changed:
                same = 0
                while same < min(len(headings), len(under)) and headings[same] == under[same]:
                    same += 1
                out += headings[same:]
                out.append(line)
                under = (*headings, line) if _HEADING.match(line) else headings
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


def _all_there(thread_id: str, noted: list[str]) -> bool:
    """Whether the messages with the notes since the files were shown are still in the conversation: an
    earlier message that was edited leaves them behind."""
    from core.scheduled_tasks.scheduler import _shown_branch
    from storage import studio_db

    if not noted:
        return True
    shown = {message["id"] for message in _shown_branch(studio_db.list_chat_messages(thread_id))}
    return shown.issuperset(noted)


def update(
    thread_id: str,
    window: Optional[int],
    message_id: Optional[str] = None,
) -> tuple[dict[str, str], str]:
    """The files to show in the system prompt, and what to tell with `message_id` about changes since."""
    views = store.get_state(STATE_KEY, {})
    view, now, note = views.pop(thread_id, None), workspace.shown_files(), ""
    key = [window, _compacted_at(thread_id)]
    if view is not None and not _all_there(thread_id, view.get("noted") or []):
        view = None
    if view is not None and view["key"] == key:
        if view["told"] == now:
            return view["files"], ""
        note = _changes(view["told"], now)
        if not _shown_by_note(view["told"], now):
            view = None
    if view is None or view["key"] != key or len(note) > NOTE_CHARS:
        view, note = {"key": key, "files": now}, ""
    if note and message_id:
        view["noted"] = [*(view.get("noted") or []), message_id]
    views[thread_id] = {**view, "told": now}
    store.set_state(STATE_KEY, dict(list(views.items())[-KEPT_CONVERSATIONS:]))
    if note:
        note = f"[Your memory files have changed since you were shown them.\n{note}\n]"
    return view["files"], note
