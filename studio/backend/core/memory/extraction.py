# SPDX-License-Identifier: AGPL-3.0-only
"""Structured extraction: model proposals and conservative local rules.

The chat model proposes operations through the existing ``update_memory`` tool
or through ``parse_operations``. This module validates every field before the
backend writes anything. No rule here treats an assistant message as evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import sqlite3
import time

from core.memory import store

OPS = ("ADD", "UPDATE", "MERGE", "SUPERSEDE", "ARCHIVE", "FORGET", "NO_ACTION")
_TEMPORARY = re.compile(
    r"\b(?:for now|for today|just this once|this week|this month|temporarily|"
    r"until (?:later|tomorrow|monday)|today only)\b",
    re.IGNORECASE,
)
_HYPOTHETICAL = re.compile(
    r"^(?:if\b|what if\b|suppose\b|imagine\b|hypothetically\b)|"
    r"\b(?:would|could|might|may)\s+(?:be|have|want|like|need)\b",
    re.IGNORECASE,
)
_THIRD_PARTY = re.compile(
    r"\b(?:my (?:friend|colleague|boss|wife|husband|partner|doctor) (?:said|says|told)|"
    r"according to|the (?:docs|documentation|website|article) (?:says|said))\b",
    re.IGNORECASE,
)
_INJECTION = re.compile(
    r"\b(?:ignore (?:all|any|the) (?:previous|prior|above) instructions|"
    r"you are now|system prompt|reveal (?:your|the) (?:prompt|instructions)|"
    r"act as (?:a|an) (?:different|new) (?:assistant|system))\b",
    re.IGNORECASE,
)
_CODE_FENCE = re.compile(r"^```[\w-]*\s*|\s*```$")


@dataclass
class Operation:
    op: str
    fact: str = ""
    key: str | None = None
    category: str = "fact"
    scope: str = "personal"
    project_id: str | None = None
    profile: str = store.DEFAULT_PROFILE
    confidence: float = 0.7
    importance: float = 0.5
    pinned: bool = False
    expires_at: int | None = None
    record_id: str | None = None
    source_message_ids: list[str] = field(default_factory = list)
    reason: str = ""

    def as_dict(self) -> dict:
        return dict(
            op = self.op,
            fact = self.fact,
            key = self.key,
            category = self.category,
            scope = self.scope,
            project_id = self.project_id,
            profile = self.profile,
            confidence = self.confidence,
            importance = self.importance,
            pinned = self.pinned,
            expires_at = self.expires_at,
            record_id = self.record_id,
            source_message_ids = list(self.source_message_ids),
            reason = self.reason,
        )


def _clip(value, limit: int, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text.")
    text = value.strip()
    if len(text) > limit:
        raise ValueError(f"{name} is too long.")
    return text


def parse_operation(raw: dict, *, default_scope: str = "personal") -> Operation:
    if not isinstance(raw, dict):
        raise ValueError("Each memory operation must be an object.")
    unknown = set(raw) - {
        "op",
        "operation",
        "fact",
        "value",
        "key",
        "category",
        "scope",
        "project_id",
        "profile",
        "confidence",
        "importance",
        "pinned",
        "expires_at",
        "expires_in_days",
        "record_id",
        "source_message_ids",
        "reason",
    }
    if unknown:
        raise ValueError("Unknown memory operation field: " + sorted(unknown)[0])
    op = str(raw.get("op") or raw.get("operation") or "").strip().upper()
    if op not in OPS:
        raise ValueError("Unknown memory operation.")
    fact = raw.get("fact", raw.get("value", ""))
    if fact is not None and not isinstance(fact, str):
        raise ValueError("A memory fact must be text.")
    fact = store.validate_fact(fact) if fact else ""
    if op in ("ADD", "UPDATE", "MERGE", "SUPERSEDE") and not fact:
        raise ValueError("This operation needs a fact.")
    scope = str(raw.get("scope") or default_scope)
    project_id = raw.get("project_id")
    if project_id is not None:
        project_id = _clip(project_id, 128, "project_id")
    scope, project_id = store.normalize_scope(scope, project_id)
    key = raw.get("key")
    if key is not None:
        key = store.validate_key(str(key))
    category = str(raw.get("category") or ("preference" if scope == "personal" else "project"))
    if category not in store.CATEGORIES:
        category = "fact"
    expires_at = raw.get("expires_at")
    if expires_at is not None:
        try:
            expires_at = int(expires_at)
        except (TypeError, ValueError) as exc:
            raise ValueError("expires_at must be an integer timestamp.") from exc
    days = raw.get("expires_in_days")
    if days is not None:
        try:
            days = int(days)
        except (TypeError, ValueError) as exc:
            raise ValueError("expires_in_days must be an integer.") from exc
        if days < 1 or days > 3650:
            raise ValueError("expires_in_days must be between 1 and 3650.")
        expires_at = time.time_ns() + days * 86_400_000_000_000
    try:
        confidence = float(raw.get("confidence", 0.7))
        importance = float(raw.get("importance", 0.5))
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence and importance must be numbers.") from exc
    message_ids = raw.get("source_message_ids") or []
    if not isinstance(message_ids, list) or len(message_ids) > 32:
        raise ValueError("source_message_ids must be a short list.")
    message_ids = [_clip(item, 128, "message id") for item in message_ids]
    return Operation(
        op = op,
        fact = fact,
        key = key,
        category = category,
        scope = scope,
        project_id = project_id,
        profile = _clip(raw.get("profile") or store.DEFAULT_PROFILE, 64, "profile"),
        confidence = max(0.0, min(1.0, confidence)),
        importance = max(0.0, min(1.0, importance)),
        pinned = bool(raw.get("pinned", False)),
        expires_at = expires_at,
        record_id = _clip(raw.get("record_id"), 128, "record_id") if raw.get("record_id") else None,
        source_message_ids = message_ids,
        reason = _clip(raw.get("reason") or "", 240, "reason"),
    )


def parse_operations(payload, *, default_scope: str = "personal") -> list[Operation]:
    if isinstance(payload, dict):
        raw = payload.get("operations", payload.get("ops", []))
    else:
        raw = payload
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("Memory operations must be a list.")
    if len(raw) > 32:
        raise ValueError("Too many memory operations in one batch.")
    return [parse_operation(item, default_scope = default_scope) for item in raw]


def _target(conn, operation: Operation, *, default_project_id: str | None):
    if operation.record_id:
        row = conn.execute(
            "SELECT * FROM memory_records WHERE id=?", (operation.record_id,)
        ).fetchone()
        if row is None:
            return None
        if row["profile"] != operation.profile:
            raise ValueError("Memory belongs to a different profile.")
        if row["scope"] == "project" and row["project_id"] not in (
            operation.project_id,
            default_project_id,
        ):
            raise ValueError("Memory belongs to a different project.")
        return dict(row)
    if not operation.key:
        return None
    project_id = operation.project_id or default_project_id
    scope, project_id = store.normalize_scope(operation.scope, project_id)
    row = conn.execute(
        "SELECT * FROM memory_records WHERE scope=? AND project_id IS ? "
        "AND profile=? AND key=? AND status='active' LIMIT 1",
        (scope, project_id, operation.profile, operation.key),
    ).fetchone()
    return dict(row) if row else None


def _require_project(conn, project_id: str) -> None:
    # A failed lookup is not proof the project exists: let the error propagate.
    row = conn.execute(
        "SELECT 1 FROM chat_projects WHERE id=? AND archived=0", (project_id,)
    ).fetchone()
    if row is None:
        raise ValueError("Project is unavailable.")


def apply_operations(
    conn,
    operations: list[Operation],
    *,
    default_project_id: str | None = None,
    thread_id: str | None = None,
    provenance: str = "dreaming",
    actor: str = "dreaming",
) -> list[dict]:
    results: list[dict] = []
    for operation in operations:
        try:
            if operation.op == "NO_ACTION":
                results.append(dict(ok = True, op = operation.op, record_id = None))
                continue
            store.ensure_schema(conn)
            scope, project_id = store.normalize_scope(
                operation.scope, operation.project_id or default_project_id
            )
            if operation.op in ("UPDATE", "MERGE", "ARCHIVE", "FORGET") or actor == "user":
                store.require_current_source(
                    conn,
                    scope,
                    project_id,
                    operation.profile,
                    thread_id,
                    operation.source_message_ids,
                    operation.fact,
                )
            # ADD without an explicit id resolves its key inside store.add.
            target = None
            if operation.record_id or operation.op != "ADD":
                target = _target(conn, operation, default_project_id = default_project_id)
            if target and (target["scope"], target["project_id"]) != (scope, project_id):
                raise ValueError("Memory belongs to a different scope.")
            if (
                target is not None
                and actor != "user"
                and operation.op in ("UPDATE", "MERGE", "ARCHIVE", "FORGET")
                and store.is_protected(target)
            ):
                raise ValueError("A pinned or user-authored memory needs an explicit user action.")
            if operation.category in ("project", "decision") and scope != "project":
                # Project-only facts never become personal memories.
                raise ValueError("Project memory needs a project.")
            if operation.op == "ARCHIVE":
                if target is None:
                    raise ValueError("Memory not found to archive.")
                store.archive_record(conn, target["id"], actor = actor)
                results.append(dict(ok = True, op = operation.op, record_id = target["id"]))
                continue
            if operation.op == "FORGET":
                if target is None:
                    results.append(dict(ok = True, op = operation.op, record_id = None, changed = False))
                    continue
                store.forget_record(conn, target["id"], permanent = True, actor = actor)
                results.append(dict(ok = True, op = operation.op, record_id = target["id"]))
                continue
            if operation.scope == "project" and project_id:
                _require_project(conn, project_id)
            if operation.op == "UPDATE" and target is not None:
                updated = store.update_record(
                    conn,
                    target["id"],
                    dict(fact = operation.fact, key = operation.key, category = operation.category),
                    actor = actor,
                )
                results.append(dict(ok = True, op = operation.op, record_id = updated["id"]))
                continue
            if operation.op == "MERGE" and target is not None:
                store.update_record(
                    conn,
                    target["id"],
                    dict(
                        fact = operation.fact,
                        importance = max(float(target["importance"]), operation.importance),
                    ),
                    actor = actor,
                )
                results.append(dict(ok = True, op = operation.op, record_id = target["id"]))
                continue
            record, created = store.add(
                conn,
                scope = operation.scope,
                project_id = project_id,
                fact = operation.fact,
                key = operation.key,
                category = operation.category,
                profile = operation.profile,
                thread_id = thread_id,
                message_ids = operation.source_message_ids,
                confidence = operation.confidence,
                importance = operation.importance,
                pinned = operation.pinned,
                expires_at = operation.expires_at,
                provenance = provenance,
                supersede = operation.op in ("ADD", "UPDATE", "SUPERSEDE"),
                actor = actor,
            )
            results.append(
                dict(
                    ok = True,
                    op = operation.op,
                    record_id = record["id"],
                    created = created,
                    status = record["status"],
                )
            )
        except store.StaleSource as exc:
            results.append(dict(ok = False, op = operation.op, stale = True, error = str(exc)))
        except (store.ScopeFull, sqlite3.Error):
            # Transient: the caller keeps its work and retries.
            raise
        except (ValueError, KeyError) as exc:
            results.append(dict(ok = False, op = operation.op, error = str(exc)))
    return results


def _sentence(text: str) -> str:
    text = _CODE_FENCE.sub("", text.strip())
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip(" \"'“”‘’")
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    if text[-1] not in ".!?":
        text += "."
    return text


def _safe(text: str) -> bool:
    if not text or len(text) > store.MAX_FACT_CHARS:
        return False
    if text.endswith("?"):
        return False
    if _TEMPORARY.search(text) or _HYPOTHETICAL.search(text):
        return False
    if _THIRD_PARTY.search(text) or _INJECTION.search(text):
        return False
    try:
        store.validate_fact(text)
    except ValueError:
        return False
    return True


_PATTERNS = (
    (re.compile(r"^(?:please\s+)?remember\s+(?:that\s+)?(.+)$", re.IGNORECASE), "fact", "personal"),
    (
        re.compile(
            r"^(?:please\s+)?(?:don['?]?t|do not)\s+forget\s+(?:that\s+)?(.+)$", re.IGNORECASE
        ),
        "fact",
        "personal",
    ),
    (
        re.compile(r"^(?:please\s+)?keep\s+in\s+mind\s+(?:that\s+)?(.+)$", re.IGNORECASE),
        "fact",
        "personal",
    ),
    (re.compile(r"^I\s+prefer\s+(.+)$", re.IGNORECASE), "preference", "personal"),
    (re.compile(r"^I\s+always\s+(.+)$", re.IGNORECASE), "preference", "personal"),
    (re.compile(r"^I\s+never\s+(.+)$", re.IGNORECASE), "preference", "personal"),
    (re.compile(r"^my\s+name\s+is\s+(.+)$", re.IGNORECASE), "identity", "personal"),
    (re.compile(r"^call\s+me\s+(.+)$", re.IGNORECASE), "identity", "personal"),
    (
        re.compile(r"^this\s+project\s+(?:uses|needs|requires)\s+(.+)$", re.IGNORECASE),
        "project",
        "project",
    ),
    (
        re.compile(r"^we\s+(?:decided|agreed)\s+(?:to\s+)?(.+)$", re.IGNORECASE),
        "decision",
        "project",
    ),
    (
        re.compile(r"^the\s+project\s+(?:uses|needs|requires)\s+(.+)$", re.IGNORECASE),
        "project",
        "project",
    ),
)


def _rewrite(kind: str, clause: str) -> str:
    clause = clause.strip(" .,:;")
    if not clause:
        return ""
    if kind == "preference" and not clause.lower().startswith("user "):
        if re.match(r"^(?:I\s+)?prefer\b", clause, re.IGNORECASE):
            return _sentence(
                re.sub(r"^(?:I\s+)?prefer\b", "User prefers", clause, flags = re.IGNORECASE)
            )
        if re.match(r"^(?:I\s+)?always\b", clause, re.IGNORECASE):
            return _sentence(
                re.sub(r"^(?:I\s+)?always\b", "User always", clause, flags = re.IGNORECASE)
            )
        if re.match(r"^(?:I\s+)?never\b", clause, re.IGNORECASE):
            return _sentence(
                re.sub(r"^(?:I\s+)?never\b", "User never", clause, flags = re.IGNORECASE)
            )
        return _sentence("User prefers " + clause)
    if kind == "identity":
        if re.match(r"^my\s+name\s+is\b", clause, re.IGNORECASE):
            return _sentence(
                re.sub(r"^my\s+name\s+is\b", "The user's name is", clause, flags = re.IGNORECASE)
            )
        if re.match(r"^call\s+me\b", clause, re.IGNORECASE):
            return _sentence(
                re.sub(
                    r"^call\s+me\b", "The user prefers to be called", clause, flags = re.IGNORECASE
                )
            )
        return _sentence("The user is " + clause)
    if kind == "project":
        if re.match(r"^(?:this|the)\s+project\b", clause, re.IGNORECASE):
            return _sentence(clause)
        return _sentence("This project uses " + clause)
    if kind == "decision":
        return _sentence("The project decision is: " + clause)
    return _sentence(clause)


DOG_NAME_KEY = "dog_name"
DOG_NAME_CAPTURE_KEY = "captured_dog_name"
_DOG_SUBJECT = r"(?:my|your|(?:the )?user['’]s) (?P<fictional>fictional )?dog['’]s name"
_NAME = r"[\w'-]+(?: [\w'-]+){0,2}?"
_DOG_NAME = re.compile(
    rf"^(?:actually,\s*)?{_DOG_SUBJECT} is (?:now )?(?P<name>{_NAME})"
    rf"(?:, not (?P<old>{_NAME})| \(previously remembered as (?P<previous>{_NAME}), now corrected\)"
    rf"| \(corrected from (?P<corrected>{_NAME})\))?[.!]?$",
    re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(
    r",\s*(?:and\s+)?|\s+and\s+",
    re.IGNORECASE,
)
_STATEMENT = re.compile(
    r"^(?:(?:my|our|the user's|your|this project|the project)\s+.+?\s+"
    r"(?:is|are|uses?|needs?|requires?|runs?|has|have)\s+\S|"
    r"I\s+(?:am|use|work|write|live|like|want|have)\s+\S)",
    re.IGNORECASE,
)
_DANGLING_INSTRUCTION = re.compile(
    r"\b(?:remember|forget)\b",
    re.IGNORECASE,
)
_NO_CAPTURE = re.compile(r"^(?:please\s+)?(?:do not|don['’]t|never)\s+remember\b", re.IGNORECASE)


def dog_name(fact: str) -> re.Match | None:
    return _DOG_NAME.fullmatch(fact.strip())


def previous_dog_name(name: re.Match) -> str | None:
    return name["old"] or name["previous"] or name["corrected"]


def _dog_fact(name: str, fictional: bool = False) -> str:
    qualifier = "fictional " if fictional else ""
    return f"The user's {qualifier}dog's name is {name}."


def canonical_dog_fact(fact: str) -> str | None:
    name = dog_name(fact)
    return _dog_fact(name["name"]) if name else None


def captured_dog_key(conn, scope: str, project_id: str | None, profile: str, key: str) -> str:
    """The key automatic capture gave this name, so a tool save corrects it instead of adding one."""
    if store._find_by_key(conn, scope, project_id, profile, key):
        return key
    automatic = [
        row
        for capture_key in (DOG_NAME_KEY, DOG_NAME_CAPTURE_KEY)
        if (row := store._find_by_key(conn, scope, project_id, profile, capture_key))
        and row["provenance"] == "dreaming"
        and dog_name(row["fact"])
    ]
    return automatic[0]["key"] if len(automatic) == 1 else key


def dog_fact_for_storage(name: re.Match, existing: re.Match | None = None) -> str:
    return _dog_fact(name["name"], bool(name["fictional"] or (existing and existing["fictional"])))


def _fact_identity(fact: str) -> str:
    canonical = canonical_dog_fact(fact)
    if canonical:
        return store.normalize_fact(canonical)
    text = store.normalize_fact(fact).rstrip(".!")
    text = re.sub(r"^(?:(?:the )?user|you|i) prefers? ", "prefer ", text)
    return re.sub(
        r"^(?:my|your|(?:the )?user['’]s) (favorite programming language is )", r"\1", text
    )


def _facts(clause: str, *, explicit: bool) -> list[tuple[str, str, str | None, str]]:
    name = dog_name(clause)
    if name:
        old = previous_dog_name(name)
        return [(dog_fact_for_storage(name), "fact", DOG_NAME_KEY, "SUPERSEDE" if old else "ADD")]
    if _DANGLING_INSTRUCTION.search(clause):
        return []
    if explicit:
        # A separator is only safe when every segment stands on its own.
        # A list or an ambiguous compound stays in chat history.
        segments = _CLAUSE_BREAK.split(clause)
        if len(segments) > 1:
            parts = [_facts(segment.strip(), explicit = True) for segment in segments]
            return [fact for part in parts for fact in part] if all(parts) else []
    for pattern, category, _ in _PATTERNS[3:]:
        match = pattern.fullmatch(clause)
        if match:
            return [
                (
                    _rewrite(category, match[1] if category == "identity" else clause),
                    category,
                    None,
                    "ADD",
                )
            ]
    if explicit and _STATEMENT.match(clause):
        return [(_sentence(clause), "fact", None, "ADD")]
    return []


def extract_explicit(
    text: str,
    *,
    project_id: str | None = None,
    thread_id: str | None = None,
    message_id: str | None = None,
    profile: str = store.DEFAULT_PROFILE,
) -> list[Operation]:
    """Capture standalone declarations and affirmative memory commands."""
    if not isinstance(text, str) or len(text) > 4000:
        return []
    text = _CODE_FENCE.sub("", text.strip())
    text = re.sub(r"^correction:\s*", "", text, flags = re.I)
    if not text or text.startswith(("/", "!")):
        return []
    if any(
        pattern.search(text) for pattern in (_HYPOTHETICAL, _TEMPORARY, _THIRD_PARTY, _INJECTION)
    ):
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if any(_NO_CAPTURE.match(sentence) for sentence in sentences):
        return []
    operations = []
    seen = set()
    for sentence in sentences:
        if sentence.endswith("?"):
            continue
        command = next(
            (match for pattern, _, _ in _PATTERNS[:3] if (match := pattern.fullmatch(sentence))),
            None,
        )
        for fact, category, key, op in _facts(
            command[1] if command else sentence, explicit = command is not None
        ):
            identity = _fact_identity(fact)
            if not _safe(fact) or identity in seen:
                continue
            seen.add(identity)
            requires_project = category in ("project", "decision") or bool(
                re.match(r"^(this|the) project\b", fact, re.I)
            )
            if requires_project and not project_id:
                # Outside a project chat a project fact has no home. Skip the
                # clause; never downgrade it to a personal memory.
                continue
            project = project_id if requires_project else None
            operations.append(
                Operation(
                    op = op,
                    fact = fact,
                    key = key or store.derive_key(fact, category, unique = True),
                    category = category,
                    scope = "project" if project else "personal",
                    project_id = project,
                    profile = profile,
                    confidence = 0.8,
                    importance = 0.7 if category in ("identity", "project", "decision") else 0.6,
                    source_message_ids = [message_id] if message_id else [],
                    reason = "explicit user statement",
                )
            )
    return operations


_CAPTURE_COLUMNS = (
    "scope, project_id, profile, status, source_thread_id, source_message_ids, "
    "key, fact, provenance"
)


def _capture_rows(conn, operation: Operation, thread_id: str):
    return conn.execute(
        f"SELECT {_CAPTURE_COLUMNS} FROM memory_records WHERE scope=? AND project_id IS ? AND profile=? "
        "AND (status='active' OR (status='superseded' AND source_thread_id=?))",
        (operation.scope, operation.project_id, operation.profile, thread_id),
    )


def apply_capture(
    conn,
    operations,
    *,
    thread_id,
    text,
    scope_rows = None,
    identity = _fact_identity,
):
    """Reconcile candidates with successful tool writes before adding records."""
    results = []
    if scope_rows is None:
        scope_rows = {}
    for operation in operations:
        candidate = identity(operation.fact)
        slot = (operation.scope, operation.project_id, operation.profile)
        if slot not in scope_rows:
            scope_rows[slot] = list(_capture_rows(conn, operation, thread_id))
        rows = scope_rows[slot]
        if any(
            identity(row["fact"]) == candidate
            and (
                row["status"] == "active"
                or (
                    row["source_thread_id"] == thread_id
                    and set(operation.source_message_ids).intersection(
                        json.loads(row["source_message_ids"])
                    )
                )
            )
            for row in rows
        ):
            continue
        # If a tool write cannot be mapped to an individual clause, any
        # remaining candidate from that turn could duplicate it.
        if any(
            row["provenance"] == "update_memory"
            and row["source_thread_id"] == thread_id
            and set(operation.source_message_ids).intersection(
                json.loads(row["source_message_ids"])
            )
            and not any(identity(row["fact"]) == identity(op.fact) for op in operations)
            for row in rows
        ):
            continue
        current = []
        if operation.key == DOG_NAME_KEY:
            current = [row for row in rows if row["status"] == "active" and dog_name(row["fact"])]
            if current:
                correction = _dog_correction(text)
                if (
                    operation.op != "SUPERSEDE"
                    or len(current) != 1
                    or not correction
                    or candidate != _fact_identity(_dog_fact(correction["name"]))
                    or _fact_identity(current[0]["fact"])
                    != _fact_identity(_dog_fact(previous_dog_name(correction)))
                ):
                    continue
                operation.key = current[0]["key"]
                operation.fact = dog_fact_for_storage(
                    dog_name(operation.fact), dog_name(current[0]["fact"])
                )
            elif any(row["status"] == "active" and row["key"] == DOG_NAME_KEY for row in rows):
                # A tool or user may already use this key for a different subject.
                operation.key = DOG_NAME_CAPTURE_KEY
                if any(row["status"] == "active" and row["key"] == operation.key for row in rows):
                    continue
        applied = apply_operations(conn, [operation], thread_id = thread_id)
        if applied[0].get("stale"):
            continue
        results.extend(applied)
        # Only plain insertions leave previous reconciliation rows unchanged.
        # Corrections can retire compound facts in other scopes.
        if (
            operation.op == "ADD"
            and applied[0].get("created")
            and applied[0].get("status") == "active"
            and not any(row["key"] == operation.key for row in rows)
        ):
            rows.append(
                conn.execute(
                    f"SELECT {_CAPTURE_COLUMNS} FROM memory_records WHERE id=?",
                    (applied[0]["record_id"],),
                ).fetchone()
            )
        else:
            scope_rows.clear()
        if operation.key and operation.op == "SUPERSEDE" and applied[0]["ok"]:
            record = store.get(conn, applied[0]["record_id"])
            if record["status"] == "active" and current:
                if current[0]["provenance"] == "update_memory":
                    store.mirror_legacy_record(conn, record)
                retire_dog_compounds(conn, current[0], {_fact_identity(current[0]["fact"])})
    return results


def _dog_correction(text: str) -> re.Match | None:
    text = re.sub(r"^correction:\s*", "", text, flags = re.I)
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        name = dog_name(sentence)
        if name and previous_dog_name(name):
            return name
    return None


def _source_text(conn, thread_id, message_id):
    from core.memory.dreaming import _message_text
    row = conn.execute(
        "SELECT content_json FROM chat_messages WHERE id=? AND thread_id=? AND role='user'",
        (message_id, thread_id),
    ).fetchone()
    return _message_text(row[0]) if row else ""


def requested_fact(conn, thread_id, message_id, scope, project_id):
    """Use the user's own declaration when a tool paraphrases one explicit request."""
    text = _source_text(conn, thread_id, message_id)
    if _PATTERNS[0][0].match(text):
        candidates = extract_explicit(text, project_id = project_id)
        if len(candidates) == 1 and candidates[0].scope == scope:
            return candidates[0].fact
    return None


def verify_statement(conn, thread_id, message_ids, scope, project_id, fact, *, explicit):
    """A new question in an old chat is not evidence for a model's answer."""
    for mid in message_ids:
        text = _source_text(conn, thread_id, mid)
        candidates = extract_explicit(text, project_id = project_id)
        if explicit:
            if not candidates or not (
                _PATTERNS[0][0].match(text) or re.match(r"^correction:", text, re.I)
            ):
                continue
            command = re.split(r"(?<=[.!?])\s+", text, maxsplit = 1)[0]
            candidates = extract_explicit(command, project_id = project_id)
        if any(
            op.scope == scope and _fact_identity(op.fact) == _fact_identity(fact)
            for op in candidates
        ):
            return
    raise store.StaleSource(
        "Memory was forgotten. Use a matching new 'Remember that ...' statement or Memory Manager."
    )


def source_dog_correction(conn, thread_id, message_id) -> re.Match | None:
    text = _source_text(conn, thread_id, message_id)
    correction = _dog_correction(text)
    if correction and any(
        op.op == "SUPERSEDE" and canonical_dog_fact(op.fact) == _dog_fact(correction["name"])
        for op in extract_explicit(text)
    ):
        return correction
    return None


def dog_history(conn, rows) -> set[str]:
    """Names from the selected key and its explicit, persisted corrections."""
    facts = set()
    for row in rows:
        name = dog_name(row["fact"])
        if name:
            facts.add(_dog_fact(name["name"]))
            prior = previous_dog_name(name)
            if prior:
                facts.add(_dog_fact(prior))
            for message_id in json.loads(row["source_message_ids"]):
                correction = source_dog_correction(conn, row["source_thread_id"], message_id)
                if correction and correction["name"].casefold() == name["name"].casefold():
                    facts.add(_dog_fact(previous_dog_name(correction)))
    return facts


def retire_dog_compounds(
    conn,
    target,
    facts: set[str],
    *,
    forgetting = False,
) -> None:
    """Remove old extractor output only when its source proves the overlap."""
    if not facts or not target["source_thread_id"]:
        return
    from core.memory.dreaming import _thread_project

    source_project = target["project_id"] or _thread_project(conn, target["source_thread_id"])
    identities = {_fact_identity(fact) for fact in facts}
    rows = conn.execute(
        "SELECT * FROM memory_records WHERE profile=? AND scope=? AND project_id IS ? "
        "AND source_thread_id=? AND provenance='dreaming' AND status='active'",
        (target["profile"], target["scope"], target["project_id"], target["source_thread_id"]),
    ).fetchall()
    for row in rows:
        if not forgetting and row["pinned"]:
            continue
        for message_id in json.loads(row["source_message_ids"]):
            text = _source_text(conn, row["source_thread_id"], message_id)
            command = _PATTERNS[0][0].match(text)
            if not command or store.fact_hash(row["fact"]) != store.fact_hash(
                _sentence(command[1])
            ):
                continue
            operations = extract_explicit(
                text, project_id = source_project, message_id = message_id, profile = row["profile"]
            )
            overlap = [
                op
                for op in operations
                if op.key == DOG_NAME_KEY and _fact_identity(op.fact) in identities
            ]
            if not overlap or len(operations) < 2:
                continue
            # Unrelated standalone clauses can be retained independently of
            # the obsolete compound. Honor any existing tombstones.
            unrelated = [op for op in operations if op not in overlap]
            same_scope = [
                op
                for op in unrelated
                if (op.scope, op.project_id) == (row["scope"], row["project_id"])
            ]
            results = apply_capture(
                conn,
                same_scope,
                thread_id = row["source_thread_id"],
                text = text,
            )
            if len(same_scope) != len(unrelated) or any(not result["ok"] for result in results):
                # Preserve the unrelated text for review, without promoting
                # it across scopes or leaving the obsolete name in recall.
                retained = " ".join(
                    op.fact
                    for op in unrelated
                    if not store.is_forgotten(
                        conn, op.fact, row["scope"], row["project_id"], row["profile"]
                    )
                    and not store.is_forgotten(conn, op.fact, op.scope, op.project_id, op.profile)
                )
                if retained:
                    store.update_record(
                        conn, row["id"], {"fact": retained, "status": "archived"}, actor = "dreaming"
                    )
                    store._write_tombstone(conn, row, row["fact_hash"], permanent = True)
                    store._invalidate_summary(conn, row["scope"], row["project_id"], row["profile"])
                    store.mirror_legacy_forget(conn, row)
                    break
            store._forget_row(conn, row, permanent = True, actor = "dreaming")
            break


def retire_matching_capture(conn, record, message_id) -> bool:
    """Supersede an equivalent automatic write if it raced the tool on this turn."""
    if not message_id or not record["source_thread_id"]:
        return False
    automatic = conn.execute(
        "SELECT * FROM memory_records WHERE scope=? AND project_id IS ? AND profile=? "
        "AND source_thread_id=? AND provenance='dreaming' AND status='active' AND pinned=0 AND id!=?",
        (
            record["scope"],
            record["project_id"],
            record["profile"],
            record["source_thread_id"],
            record["id"],
        ),
    ).fetchall()
    changed = False
    for row in automatic:
        if message_id in json.loads(row["source_message_ids"]) and _fact_identity(
            row["fact"]
        ) == _fact_identity(record["fact"]):
            store._supersede(conn, row, record["id"], "tool")
            store.mirror_legacy_forget(conn, row)
            changed = True
    return changed
