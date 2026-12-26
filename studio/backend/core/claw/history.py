# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from typing import Callable, Optional

TOOL_NAME = "search_past_conversations"
SEARCH_SNIPPETS = (4, 3, 1, 1, 1)
SNIPPET_CHARS = 300
ENDING_MESSAGES = 2
READ_CHARS = 8000
READ_MATCH_CHARS = 6000
MESSAGE_CHARS = 2000
LIST_COUNT = 10
LABEL_CHARS = 80
TOOL_ARGS_CHARS = 200
RELATED_COUNT = 2
RELATED_CHARS = 240
RELATED_QUERY_CHARS = 600
RELATED_SHARE = 0.4
RELATED_NEW_WORDS = 2
RELATED_ROWS = 50_000
# Owner scoping: conversations before a newly paired Telegram account are not its owner's.
SINCE_KEY = "history_since_ms"

_STOPWORDS = frozenset(
    """a an the and or of to in on at for from with by about as is are was were be been it its
    this that these those i me my we our you your he she they them his her their what which who
    when where why how did do does done we've i've you've again last time ever any some there
    conversation conversations talked talk said earlier before previous one ones""".split()
)

INDEX_CHARS = 24_000_000
LOAD_THREADS = 200
_ROW_SPAN = 1 << 20
_index_lock = threading.RLock()
_index: Optional["_Index"] = None


def _stamp(ms: Optional[int], tz: str) -> str:
    from core.claw.store import local_time
    return local_time(ms or 0, tz).strftime("%Y-%m-%d %H:%M")


def _tool_calls(content) -> list[tuple[str, str]]:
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
        shown = " ".join(shown.split())[:TOOL_ARGS_CHARS]
        calls.append((str(part.get("toolName") or "tool"), shown))
    return calls


Row = tuple[str, int, str, str, list]


def _row(message: dict) -> Optional[Row]:
    from core.claw.files import FORWARDED
    from core.claw.prompt import _text_of, strip_tool_notes

    meta = (message.get("metadata") or {}).get("claw") or {}
    role = message.get("role")
    calls: list = []
    if role == "user":
        who = "owner"
        text = meta.get("modelText") or _text_of(message.get("content"))
        if text.startswith(FORWARDED):
            who = "forwarded by owner"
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
    calls = " ".join(f"{name} {args}" for name, args in row[4])
    return f"{row[2]} {row[3]} {calls}"


def _who(row: Row, detail: bool) -> str:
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


class _Index:
    def __init__(self, source: str = "") -> None:
        self.source = source
        self.held: dict[str, tuple[Optional[tuple], int, list[Row]]] = {}
        self.chars = 0
        self._number = 0
        self.db = sqlite3.connect(":memory:", check_same_thread = False)
        self.db.execute(
            "CREATE VIRTUAL TABLE m USING fts5(body, content = '',"
            " tokenize = 'porter unicode61 remove_diacritics 2')"
        )

    def _write(self, number: int, rows: list[Row], add: bool) -> None:
        # A contentless table forgets a row only when given the very text it indexed.
        sql = (
            "INSERT INTO m (rowid, body) VALUES (?, ?)"
            if add
            else "INSERT INTO m (m, rowid, body) VALUES ('delete', ?, ?)"
        )
        texts = [_indexed(row) for row in rows]
        self.db.executemany(sql, [(number * _ROW_SPAN + i, text) for i, text in enumerate(texts)])
        self.chars += sum(map(len, texts)) * (1 if add else -1)

    def sync(self, found: list[dict]) -> None:
        stamps = {c["id"]: c.get("stamp") for c in found}
        for thread_id, (stamp, number, rows) in list(self.held.items()):
            if thread_id not in stamps or stamps[thread_id] != stamp:
                self._write(number, rows, add = False)
                del self.held[thread_id]
        for conversation in found:
            if conversation["id"] not in self.held:
                self._number += 1
                self._write(self._number, conversation["rows"], add = True)
                self.held[conversation["id"]] = (
                    conversation.get("stamp"),
                    self._number,
                    conversation["rows"],
                )

    def matches(self, words: list[str]) -> list[tuple[str, int, float]]:
        ids = {number: thread_id for thread_id, (_, number, _rows) in self.held.items()}
        query = " OR ".join(f'"{word}"' for word in words)
        return [
            (ids[rowid // _ROW_SPAN], rowid % _ROW_SPAN, score)
            for rowid, score in self.db.execute(
                "SELECT rowid, bm25(m) FROM m WHERE m MATCH ?", (query,)
            )
        ]

    def mentions(self, word: str) -> bool:
        found = self.db.execute("SELECT 1 FROM m WHERE m MATCH ? LIMIT 1", (f'"{word}"',))
        return found.fetchone() is not None


def _shared_index() -> _Index:
    global _index
    from storage import studio_db

    source = str(studio_db.studio_db_path())
    if _index is None or _index.source != source:
        _drop_index()
        _index = _Index(source)
    return _index


def _drop_index() -> None:
    global _index
    with _index_lock:
        if _index is not None:
            _index.db.close()
        _index = None


def _with_rows(found: list[dict]) -> list[dict]:
    from core.scheduled_tasks.scheduler import _shown_branch
    from storage import studio_db

    with _index_lock:
        same = _index is not None and _index.source == str(studio_db.studio_db_path())
        held = dict(_index.held) if same else {}
    missing = []
    for conversation in found:
        stamp, _, rows = held.get(conversation["id"], (None, 0, []))
        if stamp is not None and stamp == conversation["stamp"]:
            conversation["rows"] = rows
        else:
            missing.append(conversation)
    for start in range(0, len(missing), LOAD_THREADS):
        batch = missing[start : start + LOAD_THREADS]
        messages: dict[str, list[dict]] = {}
        for message in studio_db.list_chat_messages_for_threads([c["id"] for c in batch]):
            messages.setdefault(message["threadId"], []).append(message)
        for conversation in batch:
            branch = _shown_branch(messages.get(conversation["id"], []))
            conversation["rows"] = [row for row in map(_row, branch) if row is not None]
    return [c for c in found if c["rows"]]


def conversations(current: Optional[str]) -> list[dict]:
    from core.claw import store, workspace
    from storage import studio_db

    project_id = store.get_state(workspace.PROJECT_STATE_KEY)
    if not project_id:
        return []
    since = int(store.get_state(SINCE_KEY) or 0)
    with studio_db.connection() as conn:
        rows = conn.execute(
            "SELECT t.id, t.created_at, t.updated_at, r.revision FROM chat_threads t"
            " LEFT JOIN chat_history_revisions r ON r.scope = t.id"
            " WHERE t.project_id = ? AND t.archived = 0 AND t.id != ? AND t.created_at >= ?"
            " ORDER BY t.created_at DESC, t.id DESC",
            (project_id, current or "", since),
        ).fetchall()
    return [
        {"id": r["id"], "created": r["created_at"], "stamp": (r["revision"], r["updated_at"])}
        for r in rows
    ]


def owner_said() -> list[str]:
    """The owner's messages of all conversations, oldest first."""
    rows = [row for c in _with_rows(conversations(None)) for row in c["rows"] if row[2] == "owner"]
    return [row[3] for row in sorted(rows, key = lambda row: row[1])]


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


def _densest(text: str, words: list[str], width: int) -> int:
    stems = {w[:5] if len(w) > 5 else w for w in words}
    hits = sorted(
        (match.start(), stem) for stem in stems for match in re.finditer(re.escape(stem), text)
    )
    best = at = first = 0
    inside: dict[str, int] = {}
    for position, stem in hits:
        inside[stem] = inside.get(stem, 0) + 1
        while hits[first][0] < position - width:
            gone = hits[first][1]
            inside[gone] -= 1
            if not inside[gone]:
                del inside[gone]
            first += 1
        if len(inside) > best:
            best, at = len(inside), hits[first][0]
    return at


def _snippet(
    text: str,
    words: list[str],
    limit: int = SNIPPET_CHARS,
) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    start = max(0, _densest(text.lower(), words, limit * 2 // 3) - limit // 3)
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
    found: list[dict],
    words: list[str],
    index: Optional[_Index] = None,
) -> tuple[list[tuple[dict, list[tuple[int, float]]]], list[str]]:
    numbers = {conversation["id"]: number for number, conversation in enumerate(found)}
    own = None
    try:
        if index is None:
            index = own = _Index()
        index.sync(found)
        hits = [(numbers[i], at, score) for i, at, score in index.matches(words)]
        missing = [w for w in words if not index.mentions(w)]
    except sqlite3.OperationalError:
        hits, missing = [], []
        if own is None:
            _drop_index()
    finally:
        if own is not None:
            own.db.close()
    if not hits:
        # unicode61 does not split unspaced scripts (Chinese, Japanese) into words: substrings.
        for number, conversation in enumerate(found):
            for at, row in enumerate(conversation["rows"]):
                text = _indexed(row).lower()
                count = sum(1 for w in words if w in text)
                if count:
                    hits.append((number, at, -float(count)))
        if hits:
            texts = [_indexed(row).lower() for c in found for row in c["rows"]]
            missing = [w for w in words if not any(w in text for text in texts)]
    hits.sort(key = lambda hit: (hit[2], hit[0], hit[1]))
    by_conv: dict[int, list[tuple[int, float]]] = {}
    for number, at, score in hits:
        by_conv.setdefault(number, []).append((at, score))
    order = sorted(by_conv, key = lambda n: (by_conv[n][0][1], -(found[n]["created"] or 0)))
    return [(found[n], by_conv[n]) for n in order], missing


def _picked(
    rows: list[Row], matches: list[tuple[int, float]], words: list[str], count: int
) -> list[int]:
    """The best matches, plus the newest one naming as much of the query: it may correct them."""
    best = [index for index, _ in matches[:count]]
    if count == 1:
        return best

    def named(index: int) -> int:
        text = rows[index][3].lower()
        return sum(word[:5] in text for word in words)

    most = max(map(named, best))
    newest = [i for i, _ in matches if named(i) >= most and not rows[i][3].endswith("?")]
    return sorted({*best, *([max(newest)] if newest else [])})


def search(query: str, current: Optional[str], tz: str) -> str:
    words = _words(query)
    if not words:
        return listing(current, tz)
    with _index_lock:
        index = _shared_index()
        ranked, missing = _rank(_with_rows(conversations(current)), words, index)
        if index.chars > INDEX_CHARS:
            _drop_index()
    if not ranked:
        return (
            f'No earlier conversation mentions "{query}". Try other words, or call '
            f"{TOOL_NAME} with no arguments to list recent conversations."
        )
    shown = ranked[: len(SEARCH_SNIPPETS)]
    count = len(ranked)
    lines = [
        f'{count} earlier conversation{"s" if count != 1 else ""} match "{query}"'
        + (f"; the best {len(shown)}, best first:" if count > len(shown) else ", best first:")
    ]
    if missing:
        lines[0] = f"No earlier conversation mentions {', '.join(missing)}. " + lines[0]
    several = len(shown) > 1
    for rank, (conversation, matches) in enumerate(shown):
        rows = conversation["rows"]
        lines.append(_header(conversation, rows, tz))
        picked = _picked(rows, matches, words, SEARCH_SNIPPETS[rank])
        several = several or len(picked) > 1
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
    if several:
        lines.append("Where two messages differ, the one said later holds.")
    lines.append(f"To read a whole conversation, call {TOOL_NAME} with its id.")
    return "\n".join(lines)


def related(
    text: str,
    current: Optional[str],
    tz: str,
    seen: str = "",
    outdated: Callable[[str], bool] = lambda text: False,
) -> str:
    """What the owner said about this in earlier conversations, found without asking the model."""
    asked = _words(text[:RELATED_QUERY_CHARS])
    if not asked:
        return ""
    with _index_lock:
        index = _shared_index()
        found = _with_rows(conversations(current))
        if sum(len(c["rows"]) for c in found) > RELATED_ROWS:
            return ""
        index.sync(found)
        rows = {c["id"]: c["rows"] for c in found}
        total = sum(map(len, rows.values()))
        hits: dict[tuple[str, int], float] = {}
        weights = []
        for word in asked:
            at = [(i, n) for i, n, _ in index.matches([word]) if rows[i][n][2] == "owner"]
            # A word nobody wrote before says no more than one written once.
            weights.append(math.log((total + 1) / (max(len(at), 1) + 0.5)))
            for key in at:
                hits[key] = hits.get(key, 0.0) + weights[-1]
    least = RELATED_SHARE * sum(weights)
    found = [(weight, rows[i][n]) for (i, n), weight in hits.items() if weight >= least]
    found.sort(key = lambda item: item[1][1], reverse = True)
    best: list[tuple[float, Row]] = []
    said_later = 0.0
    for weight, row in found:
        # A message that only repeats this one, such as the same question, says nothing new.
        if len(set(_words(row[3])) - set(asked)) < RELATED_NEW_WORDS:
            continue
        # Out of the memory files alone proves nothing (an edit may have hit the wrong line): the
        # owner must also have come back to the subject.
        if said_later < weight or not outdated(row[3]):
            best.append((weight, row))
        said_later = max(said_later, weight)
    best.sort(key = lambda item: -item[0])
    kept = sorted((row for _, row in best[:RELATED_COUNT]), key = lambda row: row[1])
    lines = [f"- {_stamp(row[1], tz)}: {_snippet(row[3], asked, RELATED_CHARS)}" for row in kept]
    lines = [line for line in lines if line not in seen]
    if not lines:
        return ""
    head = "[From earlier conversations, found by the words of this message. The owner said:"
    later = "\nWhere two differ, the one said later holds." if len(lines) > 1 else ""
    return "\n".join([head, *lines]) + later + "]"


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
    if not _with_rows([conversation]):
        return f"Conversation [{short_id(conversation['id'])}] has no messages."
    rows = conversation["rows"]
    head = (
        f"Conversation [{short_id(conversation['id'])}], {_stamp(rows[0][1], tz)} to "
        f"{_stamp(rows[-1][1], tz)}, {len(rows)} messages: {label(rows)}"
    )
    lines = [_line(row, tz, _cut(row[3], MESSAGE_CHARS), detail = True) for row in rows]
    words = _words(query) if query else []
    if words:
        ranked, _missing = _rank([conversation], words)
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
    from storage import studio_db

    left, shown = conversations(current), []
    while left and len(shown) < LIST_COUNT:
        shown += _with_rows(left[:LIST_COUNT])
        left = left[LIST_COUNT:]
    if not shown:
        return "No earlier conversations."
    count = len(shown) + studio_db.count_threads_with_content([c["id"] for c in left])
    shown = shown[:LIST_COUNT]
    lines = [
        f"{count} earlier conversation{'s' if count != 1 else ''}; "
        + (f"the newest {len(shown)}:" if count > len(shown) else "newest first:")
    ]
    lines += [_header(c, c["rows"], tz) for c in shown]
    if count > len(shown):
        lines.append("For older ones, search with a query.")
    lines.append(f"To read one, call {TOOL_NAME} with its id.")
    return "\n".join(lines)
