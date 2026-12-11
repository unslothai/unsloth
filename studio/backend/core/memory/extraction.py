# SPDX-License-Identifier: AGPL-3.0-only
"""Structured extraction: model proposals and conservative local rules.

The chat model proposes operations through the existing ``update_memory`` tool
or through ``parse_operations``. This module validates every field before the
backend writes anything. No rule here treats an assistant message as evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
        record_id = _clip(raw.get("record_id"), 128, "record_id")
        if raw.get("record_id")
        else None,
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


def _target(
    conn,
    operation: Operation,
    *,
    default_project_id: str | None,
):
    store.ensure_schema(conn)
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
        "SELECT * FROM memory_records WHERE scope=? AND IFNULL(project_id, '')=IFNULL(?, '') "
        "AND profile=? AND key=? AND status='active' LIMIT 1",
        (scope, project_id, operation.profile, operation.key),
    ).fetchone()
    return dict(row) if row else None


def _require_project(conn, project_id: str) -> None:
    try:
        row = conn.execute(
            "SELECT 1 FROM chat_projects WHERE id=? AND archived=0", (project_id,)
        ).fetchone()
    except Exception:
        return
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
    allow_forgotten: bool = False,
) -> list[dict]:
    results: list[dict] = []
    for operation in operations:
        try:
            target = _target(conn, operation, default_project_id = default_project_id)
            if operation.op == "NO_ACTION":
                results.append(dict(ok = True, op = operation.op, record_id = None))
                continue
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
            project_id = operation.project_id or default_project_id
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
                    dict(fact = operation.fact, importance = max(float(target["importance"]), operation.importance)),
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
                allow_forgotten = allow_forgotten,
                supersede = operation.op in ("ADD", "UPDATE", "SUPERSEDE"),
                actor = actor,
            )
            results.append(
                dict(ok = True, op = operation.op, record_id = record["id"], created = created)
            )
        except (ValueError, KeyError, sqlite3.Error) as exc:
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
    (re.compile(r"\b(?:please\s+)?remember\s+(?:that\s+)?(.+)$", re.IGNORECASE), "fact", "personal"),
    (re.compile(r"\bdon'?t\s+forget\s+(?:that\s+)?(.+)$", re.IGNORECASE), "fact", "personal"),
    (re.compile(r"\bkeep\s+in\s+mind\s+(?:that\s+)?(.+)$", re.IGNORECASE), "fact", "personal"),
    (re.compile(r"\bI\s+prefer\s+(.+)$", re.IGNORECASE), "preference", "personal"),
    (re.compile(r"\bI\s+always\s+(.+)$", re.IGNORECASE), "preference", "personal"),
    (re.compile(r"\bI\s+never\s+(.+)$", re.IGNORECASE), "preference", "personal"),
    (re.compile(r"\bmy\s+name\s+is\s+(.+)$", re.IGNORECASE), "identity", "personal"),
    (re.compile(r"\bcall\s+me\s+(.+)$", re.IGNORECASE), "identity", "personal"),
    (re.compile(r"\bthis\s+project\s+(?:uses|needs|requires)\s+(.+)$", re.IGNORECASE), "project", "project"),
    (re.compile(r"\bwe\s+(?:decided|agreed)\s+(?:to\s+)?(.+)$", re.IGNORECASE), "decision", "project"),
    (re.compile(r"\bthe\s+project\s+(?:uses|needs|requires)\s+(.+)$", re.IGNORECASE), "project", "project"),
)


def _rewrite(kind: str, clause: str) -> str:
    clause = clause.strip(" .,:;")
    if not clause:
        return ""
    if kind == "preference" and not clause.lower().startswith("user "):
        if re.match(r"^(?:I\s+)?prefer\b", clause, re.IGNORECASE):
            return _sentence(re.sub(r"^(?:I\s+)?prefer\b", "User prefers", clause, flags = re.IGNORECASE))
        if re.match(r"^(?:I\s+)?always\b", clause, re.IGNORECASE):
            return _sentence(re.sub(r"^(?:I\s+)?always\b", "User always", clause, flags = re.IGNORECASE))
        if re.match(r"^(?:I\s+)?never\b", clause, re.IGNORECASE):
            return _sentence(re.sub(r"^(?:I\s+)?never\b", "User never", clause, flags = re.IGNORECASE))
        return _sentence("User prefers " + clause)
    if kind == "identity":
        if re.match(r"^my\s+name\s+is\b", clause, re.IGNORECASE):
            return _sentence(re.sub(r"^my\s+name\s+is\b", "The user's name is", clause, flags = re.IGNORECASE))
        if re.match(r"^call\s+me\b", clause, re.IGNORECASE):
            return _sentence(re.sub(r"^call\s+me\b", "The user prefers to be called", clause, flags = re.IGNORECASE))
        return _sentence("The user is " + clause)
    if kind == "project":
        if re.match(r"^(?:this|the)\s+project\b", clause, re.IGNORECASE):
            return _sentence(clause)
        return _sentence("This project uses " + clause)
    if kind == "decision":
        return _sentence("The project decision is: " + clause)
    return _sentence(clause)


def extract_explicit(
    text: str,
    *,
    project_id: str | None = None,
    thread_id: str | None = None,
    message_id: str | None = None,
    profile: str = store.DEFAULT_PROFILE,
) -> list[Operation]:
    """Conservative extraction of explicit user statements only."""
    if not isinstance(text, str) or len(text) > 4000:
        return []
    text = _CODE_FENCE.sub("", text.strip())
    if not text or text.lstrip().startswith(("/", "!")):
        return []
    # Reject the whole message before clause extraction: a hypothetical,
    # temporary or injected sentence must not leak a clean-looking subclause.
    if (
        _HYPOTHETICAL.search(text)
        or _TEMPORARY.search(text)
        or _THIRD_PARTY.search(text)
        or _INJECTION.search(text)
    ):
        return []
    operations: list[Operation] = []
    seen: set[str] = set()
    for pattern, category, scope_hint in _PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        clause = match.group(1).strip()
        # Stop at the end of the sentence, not the whole message.
        clause = re.split(r"(?<=[.!?])\s+", clause, maxsplit = 1)[0]
        fact = _rewrite(category, clause)
        if not _safe(fact):
            continue
        digest = store.fact_hash(fact)
        if digest in seen:
            continue
        seen.add(digest)
        if project_id and re.search(r"\b(?:this|the)\s+project\b", fact, re.IGNORECASE):
            scope_hint, category = "project", "project"
        scope = "project" if scope_hint == "project" and project_id else "personal"
        operations.append(
            Operation(
                op = "ADD",
                fact = fact,
                key = store.derive_key(fact, category, unique = True),
                category = category,
                scope = scope,
                project_id = project_id if scope == "project" else None,
                profile = profile,
                confidence = 0.8,
                importance = 0.7 if category in ("identity", "project", "decision") else 0.6,
                source_message_ids = [message_id] if message_id else [],
                reason = "explicit user statement",
            )
        )
    return operations
