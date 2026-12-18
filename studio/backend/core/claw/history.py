# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The claw's earlier conversations, for its search_past_conversations tool: search, read, list.

The conversations are the Claw project's unarchived Studio threads (the window and Telegram share
them), minus the current one. Job and heartbeat runs are archived threads and stay out; a report
that reached the owner is a message in the conversation, so it is found there. Only what the owner
saw is searched: their messages, the replies, the tools the replies ran (with short arguments) and
delivered reports, on the shown branch. Tool results and reasoning are not.

Each search indexes the text in an in-memory SQLite FTS5 table, any query word matching (bm25
ranks); a thread's text is parsed once per change and cached. No model is called, and nothing about
earlier conversations goes into the prompt: the model finds them when it needs them.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone as dt_timezone
from typing import Optional
from zoneinfo import ZoneInfo

TOOL_NAME = "search_past_conversations"
# Search: the best conversations, each with its best matching messages; the best one also with
# its last messages, where a decision made after the matching words usually is.
SEARCH_CONVERSATIONS = 5
SEARCH_SNIPPETS = 2
SNIPPET_CHARS = 300
ENDING_MESSAGES = 2
# Read: the opening message and the newest that fit; matching parts with a query.
READ_CHARS = 8000
READ_MATCH_CHARS = 6000
MESSAGE_CHARS = 2000
LIST_COUNT = 10
LABEL_CHARS = 80
TOOL_ARGS_CHARS = 200
# Owner scoping: conversations before a newly paired Telegram account are not its owner's.
SINCE_KEY = "history_since_ms"

# Words that only make a query match everything.
_STOPWORDS = frozenset(
    """a an the and or of to in on at for from with by about as is are was were be been it its
    this that these those i me my we our you your he she they them his her their what which who
    when where why how did do does done we've i've you've again last time ever any some there
    conversation conversations talked talk said earlier before previous one ones""".split()
)

_cache_lock = threading.Lock()
# thread id -> (updated_at, rows).
_cache: dict[str, tuple[Optional[int], list]] = {}


def _zone(tz: str):
    try:
        return ZoneInfo(tz)
    except Exception:
        return ZoneInfo("UTC")


def _stamp(ms: Optional[int], tz: str) -> str:
    moment = datetime.fromtimestamp((ms or 0) / 1000, tz = dt_timezone.utc)
    return moment.astimezone(_zone(tz)).strftime("%Y-%m-%d %H:%M")


def _tool_calls(content) -> list[tuple[str, str]]:
    """(name, arguments as one line) for each tool call in a reply."""
    calls = []
    for part in content if isinstance(content, list) else []:
        if not isinstance(part, dict) or part.get("type") != "tool-call":
            continue
        args = part.get("args")
        if not isinstance(args, dict):
            try:
                args = json.loads(part.get("argsText") or "{}")
            except ValueError:
                args = {}
        shown = " ".join(str(value) for value in args.values() if value not in (None, "", []))
        calls.append((str(part.get("toolName") or "tool"), " ".join(shown.split())))
    return calls


# A message: (id, created_at ms, who, text, tool calls). who is owner, you, or the job's report.
Row = tuple[str, int, str, str, list]


def _row(message: dict) -> Optional[Row]:
    from core.claw.prompt import _text_of, strip_tool_notes

    meta = (message.get("metadata") or {}).get("claw") or {}
    role = message.get("role")
    calls: list = []
    if role == "user":
        who = "owner"
        text = meta.get("modelText") or _text_of(message.get("content"))
    elif role == "assistant" and isinstance(meta.get("delivery"), dict):
        delivery = meta["delivery"]
        if delivery.get("jobKind") == "heartbeat":
            who = "heartbeat report"
        else:
            who = f"job {delivery.get('job') or ''} report".replace("  ", " ")
        text = _text_of(message.get("content"))
    elif role == "assistant":
        who = "you"
        text = strip_tool_notes(_text_of(message.get("content")))
        calls = _tool_calls(message.get("content"))
    else:
        return None
    text = (text or "").strip()
    if not text and not calls:
        return None
    return (str(message.get("id")), int(message.get("createdAt") or 0), who, text, calls)


def _indexed(row: Row) -> str:
    calls = " ".join(f"{name} {args[:TOOL_ARGS_CHARS]}" for name, args in row[4])
    return f"{row[2]} {row[3]} {calls}"


def _who(row: Row, detail: bool) -> str:
    """owner, you (ran terminal x2, send_file), or with `detail` each call's arguments."""
    calls = row[4]
    if not calls:
        return row[2]
    if detail:
        shown = [f"{name}: {_cut(args, 80)}" if args else name for name, args in calls[:3]]
        more = f"; {len(calls) - 3} more" if len(calls) > 3 else ""
        return f"{row[2]} (ran {'; '.join(shown)}{more})"
    counts: dict[str, int] = {}
    for name, _ in calls:
        counts[name] = counts.get(name, 0) + 1
    listed = ", ".join(f"{n} x{c}" if c > 1 else n for n, c in counts.items())
    return f"{row[2]} (ran {listed})"


def _thread_rows(thread_id: str, updated_at: Optional[int]) -> list[Row]:
    from core.scheduled_tasks.scheduler import _shown_branch
    from storage import studio_db

    with _cache_lock:
        hit = _cache.get(thread_id)
    if hit is not None and hit[0] == updated_at:
        return hit[1]
    branch = _shown_branch(studio_db.list_chat_messages(thread_id))
    rows = [row for row in (_row(message) for message in branch) if row is not None]
    with _cache_lock:
        _cache[thread_id] = (updated_at, rows)
    return rows


def conversations(current: Optional[str]) -> list[dict]:
    """The earlier conversations, newest first: id, created and updated times."""
    from core.claw import store, workspace
    from storage import studio_db

    project_id = store.get_state(workspace.PROJECT_STATE_KEY)
    if not project_id:
        return []
    since = int(store.get_state(SINCE_KEY) or 0)
    conn = studio_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, created_at, updated_at FROM chat_threads"
            " WHERE project_id = ? AND archived = 0 AND id != ? AND created_at >= ?"
            " ORDER BY created_at DESC, id DESC",
            (project_id, current or "", since),
        ).fetchall()
    finally:
        conn.close()
    found = [{"id": r["id"], "created": r["created_at"], "updated": r["updated_at"]} for r in rows]
    with _cache_lock:
        known = {item["id"] for item in found} | {current}
        for gone in [key for key in _cache if key not in known]:
            _cache.pop(gone, None)
    return found


def short_id(thread_id: str) -> str:
    return thread_id.replace("-", "")[:8]


def _cut(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    return (cut[:space] if space > limit // 2 else cut) + "..."


def label(rows: list[Row]) -> str:
    """A conversation's label: how the owner opened it."""
    first = next((row[3] for row in rows if row[2] == "owner" and row[3]), "")
    return f'"{_cut(first, LABEL_CHARS)}"' if first else "(no owner message)"


def _header(conversation: dict, rows: list, tz: str) -> str:
    return (
        f"[{short_id(conversation['id'])}] {_stamp(conversation['created'], tz)}, "
        f"{len(rows)} messages: {label(rows)}"
    )


def _words(query: str) -> list[str]:
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 1 or not w.isascii()]
    kept = [w for w in words if w not in _STOPWORDS]
    return list(dict.fromkeys(kept or words))


def _snippet(
    text: str,
    words: list[str],
    limit: int = SNIPPET_CHARS,
) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    lower = text.lower()
    # A stem finds "booked" for "booking".
    hits = [lower.find(w[:5] if len(w) > 5 else w) for w in words]
    hits = [h for h in hits if h >= 0]
    start = max(0, min(hits) - limit // 3) if hits else 0
    end = min(len(text), start + limit)
    start = max(0, end - limit)
    return ("..." if start else "") + text[start:end] + ("..." if end < len(text) else "")


def _line(
    row: Row,
    tz: str,
    text: str,
    detail: bool = False,
) -> str:
    return f"[{_stamp(row[1], tz)}] {_who(row, detail)}: {text or '(no text)'}"


def _rank(
    found: list[dict], words: list[str]
) -> tuple[list[tuple[dict, list[tuple[int, float]]]], list[str]]:
    """Conversations by their best matching message, each with its matches (index, score), and
    the words nothing matched."""
    db = sqlite3.connect(":memory:")
    try:
        db.execute(
            "CREATE VIRTUAL TABLE m USING fts5(body, conv UNINDEXED, idx UNINDEXED,"
            " tokenize = 'porter unicode61 remove_diacritics 2')"
        )
        for number, conversation in enumerate(found):
            db.executemany(
                "INSERT INTO m (body, conv, idx) VALUES (?, ?, ?)",
                [(_indexed(row), number, index) for index, row in enumerate(conversation["rows"])],
            )
        quoted = ['"' + w.replace('"', "") + '"' for w in words]
        hits = db.execute(
            "SELECT conv, idx, bm25(m) FROM m WHERE m MATCH ? ORDER BY bm25(m)",
            (" OR ".join(quoted),),
        ).fetchall()
        missing = [
            w
            for w, q in zip(words, quoted)
            if not db.execute("SELECT 1 FROM m WHERE m MATCH ? LIMIT 1", (q,)).fetchone()
        ]
    except sqlite3.OperationalError:
        hits, missing = [], []
    finally:
        db.close()
    if not hits:
        # unicode61 does not split unspaced scripts (Chinese, Japanese) into words: substrings.
        for number, conversation in enumerate(found):
            for index, row in enumerate(conversation["rows"]):
                text = _indexed(row).lower()
                count = sum(1 for w in words if w in text)
                if count:
                    hits.append((number, index, -float(count)))
        hits.sort(key = lambda hit: hit[2])
        if hits:
            texts = [_indexed(row).lower() for c in found for row in c["rows"]]
            missing = [w for w in words if not any(w in text for text in texts)]
    by_conv: dict[int, list[tuple[int, float]]] = {}
    for number, index, score in hits:
        by_conv.setdefault(int(number), []).append((int(index), float(score)))
    order = sorted(by_conv, key = lambda n: (by_conv[n][0][1], -(found[n]["created"] or 0)))
    return [(found[n], by_conv[n]) for n in order], missing


def _load(current: Optional[str]) -> list[dict]:
    found = conversations(current)
    for conversation in found:
        conversation["rows"] = _thread_rows(conversation["id"], conversation["updated"])
    return [c for c in found if c["rows"]]


def search(query: str, current: Optional[str], tz: str) -> str:
    words = _words(query)
    if not words:
        return listing(current, tz)
    ranked, missing = _rank(_load(current), words)
    if not ranked:
        return (
            f'No earlier conversation mentions "{query}". Try other words, or call '
            f"{TOOL_NAME} with no arguments to list recent conversations."
        )
    shown = ranked[:SEARCH_CONVERSATIONS]
    count = len(ranked)
    lines = [
        f'{count} earlier conversation{"s" if count != 1 else ""} match "{query}"'
        + (f"; the best {len(shown)}, best first:" if count > len(shown) else ", best first:")
    ]
    if missing:
        # Matches on the other words only: say so, so a missing topic does not look found.
        lines[0] = f"No earlier conversation mentions {', '.join(missing)}. " + lines[0]
    for rank, (conversation, matches) in enumerate(shown):
        rows = conversation["rows"]
        lines.append(_header(conversation, rows, tz))
        picked = sorted(index for index, _ in matches[:SEARCH_SNIPPETS])
        for index in picked:
            row = rows[index]
            in_text = any(w[:5] in row[3].lower() for w in words)
            lines.append(
                "  " + _line(row, tz, _snippet(row[3], words), detail = not in_text and bool(row[4]))
            )
        ending = [
            i for i in range(max(0, len(rows) - ENDING_MESSAGES), len(rows)) if i > picked[-1]
        ]
        if rank == 0 and ending:
            lines.append("  ... how it ended:")
            lines += ["  " + _line(rows[i], tz, _cut(rows[i][3], SNIPPET_CHARS)) for i in ending]
    lines.append(f"To read a whole conversation, call {TOOL_NAME} with its id.")
    return "\n".join(lines)


def resolve(raw: str, current: Optional[str]) -> tuple[Optional[dict], str]:
    key = re.sub(r"[\s\[\]#\"'-]", "", str(raw)).lower()
    if not key:
        return None, "Error: give a conversation id from a search result."
    matches = [c for c in conversations(current) if c["id"].replace("-", "").startswith(key)]
    if not matches:
        return None, f"No earlier conversation has the id {raw}. Use an id from a search result."
    if len(matches) > 1:
        return None, f"The id {raw} matches several conversations; give more of it."
    return matches[0], ""


def _fit(lines: list[str], limit: int) -> tuple[list[str], int]:
    """The first line and the newest that fit in `limit` characters, with how many were left out."""
    if not lines:
        return [], 0
    kept, size = [], len(lines[0])
    for line in reversed(lines[1:]):
        if size + len(line) + 1 > limit:
            break
        kept.append(line)
        size += len(line) + 1
    kept.reverse()
    return [lines[0], *kept], len(lines) - 1 - len(kept)


def read(
    raw_id: str,
    current: Optional[str],
    tz: str,
    query: str = "",
) -> str:
    conversation, error = resolve(raw_id, current)
    if conversation is None:
        return error
    rows = _thread_rows(conversation["id"], conversation["updated"])
    if not rows:
        return f"Conversation [{short_id(conversation['id'])}] has no messages."
    head = (
        f"Conversation [{short_id(conversation['id'])}], {_stamp(rows[0][1], tz)} to "
        f"{_stamp(rows[-1][1], tz)}, {len(rows)} messages: {label(rows)}"
    )
    lines = [_line(row, tz, _cut(row[3], MESSAGE_CHARS), detail = True) for row in rows]
    words = _words(query) if query else []
    if words:
        ranked, _missing = _rank([{**conversation, "rows": rows}], words)
        picked: set[int] = set()
        for index, _ in ranked[0][1] if ranked else []:
            picked.update({index - 1, index, index + 1})
        picked = {i for i in picked if 0 <= i < len(rows)}
        if not picked:
            return head + f'\nNothing in it mentions "{query}".'
        out, size, last = [head], len(head), None
        for index in sorted(picked):
            if last is not None and index != last + 1:
                out.append("[...]")
            if size + len(lines[index]) > READ_MATCH_CHARS:
                out.append("[... more matches not shown]")
                break
            out.append(lines[index])
            size += len(lines[index]) + 1
            last = index
        return "\n".join(out)
    kept, left = _fit(lines, READ_CHARS - len(head))
    if left:
        kept.insert(
            1,
            f"[... {left} messages not shown; call again with this id and a query to find a part]",
        )
    return "\n".join([head, *kept])


def listing(current: Optional[str], tz: str) -> str:
    found = _load(current)
    if not found:
        return "No earlier conversations."
    shown = found[:LIST_COUNT]
    lines = [
        f"{len(found)} earlier conversation{'s' if len(found) != 1 else ''}; "
        + (f"the newest {len(shown)}:" if len(found) > len(shown) else "newest first:")
    ]
    lines += [_header(c, c["rows"], tz) for c in shown]
    if len(found) > len(shown):
        lines.append("For older ones, search with a query.")
    lines.append(f"To read one, call {TOOL_NAME} with its id.")
    return "\n".join(lines)
