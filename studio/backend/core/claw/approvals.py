# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import html
import json
import os
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from loggers import get_logger

from core.claw import store

if TYPE_CHECKING:
    from core.claw.service import ClawService

logger = get_logger(__name__)

VIEWER_GRACE_S = 15.0
# An open window is not always a watched one: a question left there this long also goes to Telegram.
UNANSWERED_S = 60.0
SUMMARY_CHARS = 600
DETAIL_CHARS = 20_000
TELEGRAM_CHARS = 3000
SETTLED_KEEP_S = 600


HOST_TOOLS = frozenset({"python", "terminal", "edit_file"})
# How the agent behaves in every later chat and job: a page it read must not be able to change it.
RULE_FILES = frozenset({"AGENTS.md", "SOUL.md", "IDENTITY.md"})
_RULE_FILE = rf"(?:{'|'.join(re.escape(name) for name in sorted(RULE_FILES))})"
# Windows and macOS open agents.md as AGENTS.md, Windows also "AGENTS.md." and "AGENTS.md::$DATA".
_RULE_FILE_NAME = re.compile(_RULE_FILE + r"(?:[. ]*|::\$DATA)", re.IGNORECASE)
_NAMES_RULE_FILE = re.compile(rf"(?<![\w-]){_RULE_FILE}(?![\w-])", re.IGNORECASE)
# Commands that only show a file do not ask.
_READERS = frozenset("cat head tail type get-content grep findstr wc ls dir diff cd echo".split())
_QUIET_REDIRECT = re.compile(r"\d?>\s*(?:&\d|/dev/null|nul\b)", re.IGNORECASE)
_MEMORY_FILES = re.compile(
    r"\b(?:MEMORY|USER|TOOLS|HEARTBEAT|AGENTS|SOUL|IDENTITY)\.md", re.IGNORECASE
)
_PYTHON_UPLOAD = re.compile(
    r"\.(?:post|put|patch|sendall|sendto|sendmail|storbinary)\s*\(|urlopen\s*\([^)]*\bdata\s*=",
    re.IGNORECASE,
)


def _uploads(name: str, args: dict) -> bool:
    if name == "python":
        return bool(_PYTHON_UPLOAD.search(str(args.get("code") or "")))
    from core.inference.tools import _command_is_network_exec_or_exfil
    return _command_is_network_exec_or_exfil(str(args.get("command") or args.get("cmd") or ""))


def _site_allowed(url: str) -> bool:
    """False: Settings > Security refuses the site in an agent's turn, whatever the owner would answer."""
    from urllib.parse import urlsplit

    from utils import network_firewall

    try:
        host = urlsplit(url if "://" in url else f"https://{url}").hostname or ""
    except ValueError:
        return True
    return network_firewall.decide(host) == "allow"


def _known(url: str, known_url: Optional[Callable[[str], bool]]) -> bool:
    from urllib.parse import urlsplit

    if known_url is not None and known_url(url):
        return True
    try:
        parts = urlsplit(url if "://" in url else f"https://{url}")
        host = parts.hostname or ""
    except ValueError:
        return False
    return (
        not (parts.query or parts.fragment or parts.username)
        and parts.path in ("", "/")
        and 0 < len(host) <= 40
    )


def _saves_for_later(name: str, args: dict) -> bool:
    if name == "job":
        from core.claw.jobs import normalize_action
        return normalize_action(args.get("action")) in ("add", "update")
    return name == "heartbeat" and str(args.get("action") or "").strip().lower() in (
        "add",
        "create",
        "new",
    )


def _edited_path(args: dict) -> str:
    """The file edit_file will really change: an edit whose text is in another memory file goes there."""
    from core.claw import workspace

    path = str(args.get("path") or args.get("file_path") or "").strip()
    try:
        return workspace.file_with(workspace.memory_path(path), args.get("edits")) if path else path
    except Exception:
        logger.exception("claw: could not tell which file an edit changes")
        return path


def _edited_rules(args: dict, workspace_dir: Optional[str]) -> set[str]:
    path = _edited_path(args)
    if not _inside({"path": path}, workspace_dir):
        return set()
    # The real name too: a link can point at a rule file.
    real = os.path.realpath(os.path.join(workspace_dir or "", os.path.expanduser(path)))
    names = [os.path.basename(name) for name in (path, real)]
    return {_rule_file(name) for name in names if _RULE_FILE_NAME.fullmatch(name)}


def _rule_file(name: str) -> str:
    return f"{name.split('.')[0].upper()}.md"


def named_rule_files(name: str, arguments: Any, workspace_dir: Optional[str]) -> set[str]:
    """The rule files a call says it changes: the owner was asked about these."""
    args = arguments if isinstance(arguments, dict) else {}
    if name == "edit_file":
        return _edited_rules(args, workspace_dir)
    if name not in ("python", "terminal") or not _runs_on_rules(name, args):
        return set()
    text = str(args.get("code" if name == "python" else "command") or args.get("cmd") or "")
    return {_rule_file(found) for found in _NAMES_RULE_FILE.findall(text)}


def _runs_on_rules(name: str, args: dict) -> bool:
    """Code or a command that names a rule file and does more than show it."""
    text = str(args.get("code" if name == "python" else "command") or args.get("cmd") or "")
    if not _NAMES_RULE_FILE.search(text):
        return False
    text = _QUIET_REDIRECT.sub(" ", text)
    if name == "python" or any(sign in text for sign in (">", "`", "$(")):
        return True
    words = [part.split() for part in re.split(r"[;|&\n]+", text)]
    return any(part[0].lower() not in _READERS for part in words if part)


def _keeps_text(name: str, args: dict) -> str:
    """What a call would leave in the prompts of later chats and jobs."""
    from core.claw.workspace import HEARTBEAT_FILE, file_cap

    if _saves_for_later(name, args):
        return "\n".join(str(value) for value in args.values())
    if name == "edit_file":
        path = os.path.basename(_edited_path(args))
        edits = args.get("edits") if isinstance(args.get("edits"), list) else [args]
        kept = "\n".join(str(e.get("new_string") or "") for e in edits if isinstance(e, dict))
        return kept if file_cap(path) or path == HEARTBEAT_FILE else ""
    text = str(args.get("code") or args.get("command") or args.get("cmd") or "")
    return text if name in ("python", "terminal") and _MEMORY_FILES.search(text) else ""


def claw_confirmation_rule(
    mode: str,
    full_access: bool,
    workspace_dir: Optional[str],
    trusted_prefixes: tuple[str, ...] = (),
    lowered: bool = False,
    known_url: Optional[Callable[[str], bool]] = None,
    copies_outside: Callable[[str], bool] = lambda text: False,
) -> Callable[[str, Any], Optional[bool]]:
    from core.claw.studio_tools import STOP_TRAINING
    from core.claw.tools import sends_private_file
    from core.inference.mcp_permissions import needs_approval
    from core.inference.tools import is_always_safe_tool, is_high_risk_tool_call

    def rule(name: str, arguments: Any) -> Optional[bool]:
        args = arguments if isinstance(arguments, dict) else {}
        if lowered and name in HOST_TOOLS:
            return True
        if mode == "never":
            # Sandboxed: an unasked high-risk python/terminal call runs only under OS isolation.
            return False
        if copies_outside(_keeps_text(name, args)):
            return True
        if name == "web_search":
            url = str(args.get("url") or "").strip()
            return (
                bool(url) and _site_allowed(url) and (mode == "all" or not _known(url, known_url))
            )
        if _saves_for_later(name, args):
            return mode == "all"
        if name == "send_file" and sends_private_file(args, workspace_dir):
            return True
        if is_always_safe_tool(name):
            return False
        if name == "studio":
            return str(args.get("action") or "").strip().lower() == STOP_TRAINING
        if name.startswith("mcp__"):
            if _owner_always_asks(name):
                return True
            if any(name.startswith(prefix) for prefix in trusted_prefixes):
                return False
            return mode == "all" or needs_approval(
                name, args, "auto", lambda: _risky(is_high_risk_tool_call, name, args)
            )
        if mode == "all":
            return True
        if name == "edit_file":
            return bool(_edited_rules(args, workspace_dir)) or (
                full_access and not _inside(args, workspace_dir)
            )
        if name in ("python", "terminal"):
            if _runs_on_rules(name, args):
                return True
            if full_access:
                return _risky(is_high_risk_tool_call, name, args)
            return True if _risky(_uploads, name, args) else None
        return True

    return rule


WORKSPACE_TOO_LARGE_MESSAGE = (
    "Execution error: the workspace has too many files for the sandbox to check, and "
    "the permission is Run automatically, so this call cannot ask the owner for approval instead. "
    "Calls like this one will fail the same way until the owner frees up the workspace (moves or "
    "deletes files in it) or picks Approve for me or Ask for approval under Permissions in "
    "the agent's Settings. Tell the owner this."
)


def workspace_too_large_refusal(name: str, arguments: Any) -> Optional[str]:
    from core.claw.tools import current
    from state.tool_policy import confirmation_override

    rule = confirmation_override.get()
    if current() is None or rule is None or rule(name, arguments) is not False:
        return None
    return WORKSPACE_TOO_LARGE_MESSAGE


def _risky(check, name: str, args: dict) -> bool:
    try:
        return bool(check(name, args))
    except Exception:
        return True


def _inside(args: dict, workspace_dir: Optional[str]) -> bool:
    raw = args.get("path") or args.get("file_path") or args.get("filename")
    if not isinstance(raw, str) or not raw.strip() or not workspace_dir:
        return False
    root = os.path.realpath(workspace_dir)
    path = os.path.expanduser(raw.strip())
    if not os.path.isabs(path):
        path = os.path.join(root, path)
    real = os.path.realpath(path)
    return real == root or real.startswith(root + os.sep)


def _owner_always_asks(name: str) -> bool:
    """Always ask on the Apps & Skills page is stricter than the agent's own Always allow."""
    from core.inference import mcp_permissions
    from core.inference.tools import _mcp_raw_tool_name
    from storage import mcp_servers_db

    row = mcp_servers_db.get_server_for_tool(name.split("__", 2)[1])
    choices = mcp_permissions.saved_permissions(row)
    choice = choices.get(_mcp_raw_tool_name(name)) or choices.get(mcp_permissions.EVERY_TOOL)
    return choice == mcp_permissions.ASK


def trusted_prefixes(server_ids: list[str]) -> tuple[str, ...]:
    if not server_ids:
        return ()
    from core.inference.tools import _mcp_tool_prefix
    from storage import mcp_servers_db

    wanted = set(server_ids)
    return tuple(
        _mcp_tool_prefix(server)
        for server in mcp_servers_db.list_servers()
        if server.get("id") in wanted
    )


def server_name(tool: str) -> Optional[str]:
    """What the owner called the MCP server: a tool's own name holds only the server's id."""
    if not tool.startswith("mcp__"):
        return None
    from storage import mcp_servers_db

    key = tool.split("__", 2)[1]
    try:
        row = mcp_servers_db.get_server_for_tool(key) or {}
        name = str(row.get("display_name") or "").strip()
        same = [
            server
            for server in mcp_servers_db.list_servers()
            if str(server.get("display_name") or "").strip().casefold() == name.casefold()
        ]
    except Exception:  # A name is not worth losing the question over.
        logger.warning("claw: no name for MCP server %s", key, exc_info = True)
        return key
    if not name:
        return key
    return f"{name} ({key[:8]})" if len(same) > 1 else name


def summarize(tool: str, arguments: Any) -> str:
    args = arguments if isinstance(arguments, dict) else {}
    if tool == "terminal":
        text = str(args.get("command") or args.get("cmd") or "")
    elif tool == "python":
        text = str(args.get("code") or "").strip()
        lines = text.splitlines()
        text = "\n".join(lines[:6]) + ("\n..." if len(lines) > 6 else "")
    elif tool == "web_search":
        text = str(args.get("url") or args.get("query") or "")
    elif tool == "edit_file":
        text = _edited_path(args)
    elif tool in ("job", "heartbeat"):
        text = " · ".join(
            str(args[key])
            for key in ("action", "name", "schedule", "task", "goal")
            if args.get(key)
        )
    elif tool == "studio":
        text = "Stop the training run going now and save it"
    elif tool == "create_skill":
        text = f"{args.get('name') or ''}: {args.get('description') or ''}"
    elif tool.startswith("mcp__"):
        call = (tool.split("__", 2) + ["", ""])[2]
        body = json.dumps(args, ensure_ascii = False)
        text = f"{server_name(tool)} / {call} {body}"
    else:
        text = json.dumps(args, ensure_ascii = False)
    text = text.strip()
    return text if len(text) <= SUMMARY_CHARS else text[: SUMMARY_CHARS - 3] + "..."


def _price(paid: Any) -> str:
    if not isinstance(paid, dict):
        return ""
    return (
        f"{paid.get('provider')} charges you for each picture {paid.get('model')} makes. "
        f"Your answer counts for this whole reply (at most {paid.get('limit')} pictures).\n"
    )


def detail(tool: str, arguments: Any) -> str:
    args = arguments if isinstance(arguments, dict) else {}
    if tool == "terminal":
        text = str(args.get("command") or args.get("cmd") or "")
    elif tool == "python":
        text = str(args.get("code") or "")
    elif tool == "edit_file":
        lines = [_edited_path(args)]
        edits = args.get("edits")
        for edit in edits if isinstance(edits, list) else [args]:
            if not isinstance(edit, dict):
                continue
            lines.append("")
            lines += [f"- {line}" for line in str(edit.get("old_string") or "").splitlines()]
            lines += [f"+ {line}" for line in str(edit.get("new_string") or "").splitlines()]
        text = "\n".join(lines)
    elif tool == "create_skill":
        text = f"{summarize(tool, arguments)}\n\n{args.get('instructions') or ''}"
    elif tool.startswith("mcp__"):
        call = (tool.split("__", 2) + ["", ""])[2]
        text = f"{server_name(tool)} / {call}\n{json.dumps(args, ensure_ascii = False, indent = 2)}"
    else:
        return summarize(tool, arguments)
    return text.strip()


@dataclass
class TurnInfo:
    origin: str
    thread_id: str
    run_id: Optional[str]
    origins: list[str]
    timeout_s: float
    refuse: bool
    user_text: str = ""
    full_access: bool = False
    declined: set[str] = field(default_factory = set)


@dataclass
class ApprovalRequest:
    key: str
    kind: str
    approval_id: Optional[str]
    session_id: str
    tool: str
    summary: str
    host_access: bool
    origin: str
    thread_id: str
    run_id: Optional[str]
    tool_call_id: Optional[str]
    browser: Optional[dict]
    created_at: int
    expires_at: int
    prompts: dict = field(default_factory = dict)
    asked: list = field(default_factory = list)
    outcome: Optional[str] = None
    by: Optional[str] = None
    answering: Optional[str] = None
    detail: str = ""
    call: str = ""
    server: Optional[str] = None
    # A rule file, its text and the text a command left there: written only when the owner allows it.
    change: Optional[tuple[str, str, str]] = None

    def view(self) -> dict:
        return {
            "key": self.key,
            "kind": self.kind,
            "tool": self.tool,
            "server": self.server,
            "summary": self.summary,
            "detail": self.detail[:DETAIL_CHARS] if self.detail != self.summary else None,
            "detail_cut": len(self.detail) > DETAIL_CHARS,
            "origin": self.origin,
            "host_access": self.host_access,
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "tool_call_id": self.tool_call_id,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "outcome": self.outcome,
            "by": self.by,
        }


class ApprovalBroker:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        self.requests: dict[str, ApprovalRequest] = {}
        self._by_call: dict[str, str] = {}

    def pending(self) -> list[ApprovalRequest]:
        return [r for r in self.requests.values() if r.outcome is None]

    def pending_for(self, thread_id: Optional[str]) -> bool:
        return any(r.thread_id == thread_id for r in self.pending())

    def _new_key(self) -> str:
        while True:
            key = secrets.token_urlsafe(6)[:8]
            if key not in self.requests:
                return key

    def on_frame(self, event: dict, turn: TurnInfo) -> None:
        tool = event if isinstance(event.get("type"), str) else event.get("_toolEvent")
        if not isinstance(tool, dict):
            return
        kind = tool.get("type")
        call_id = tool.get("tool_call_id")
        if kind == "tool_start" and tool.get("awaiting_confirmation") and tool.get("approval_id"):
            if turn.refuse:
                return
            if _call_key(tool) in turn.declined:
                self._decline_again(str(tool["approval_id"]))
                return
            self.open_tool(tool, turn)
        elif kind in ("tool_approved", "tool_end") and call_id:
            key = self._by_call.pop(f"{turn.thread_id}:{call_id}", None)
            if key is None:
                return
            if kind == "tool_approved":
                outcome = "allowed"
            else:
                outcome = _outcome_of(str(tool.get("result") or ""))
            request = self.requests.get(key)
            if request and outcome == "denied":
                turn.declined.add(request.call)
            by = (request.answering if request else None) or "studio"
            self.claw.spawn(self.settle(key, outcome, by), "claw-approval-settle")

    def _decline_again(self, approval_id: str) -> None:
        """The owner said no to this very call in this run: the model is told so, the owner is left alone."""
        from core.claw import workspace
        from state.tool_approvals import resolve_tool_decision
        from utils.account_context import run_as

        session = workspace.session_id() or ""
        run_as(self.claw.account, resolve_tool_decision, approval_id, "deny", session)

    def open_tool(self, tool: dict, turn: TurnInfo) -> ApprovalRequest:
        from core.claw import workspace
        from state.tool_approvals import tool_decision_grants_host_access

        session = workspace.session_id() or ""
        approval_id = str(tool["approval_id"])
        now = int(time.time() * 1000)
        price = _price(tool.get("paid_picture"))
        request = ApprovalRequest(
            key = self._new_key(),
            kind = "tool",
            approval_id = approval_id,
            session_id = session,
            tool = str(tool.get("tool_name") or "tool"),
            summary = price + summarize(str(tool.get("tool_name") or ""), tool.get("arguments")),
            host_access = tool_decision_grants_host_access(approval_id, session),
            origin = turn.origin,
            thread_id = turn.thread_id,
            run_id = turn.run_id,
            tool_call_id = tool.get("tool_call_id"),
            browser = None,
            created_at = now,
            expires_at = now + int(turn.timeout_s * 1000),
            detail = price + detail(str(tool.get("tool_name") or ""), tool.get("arguments")),
            call = _call_key(tool),
            server = server_name(str(tool.get("tool_name") or "")),
        )
        self.requests[request.key] = request
        if request.tool_call_id:
            self._by_call[f"{turn.thread_id}:{request.tool_call_id}"] = request.key
        self.claw.spawn(self.route(request, turn.origins), "claw-approval-ask")
        return request

    def open_rule_change(self, change: tuple[str, str, str], turn: TurnInfo) -> None:
        from core.claw.rules import changed_lines

        if any(r.change == change for r in self.pending()):
            return
        now = int(time.time() * 1000)
        lines = changed_lines(change[1], change[2])
        request = ApprovalRequest(
            key = self._new_key(),
            kind = "tool",
            approval_id = None,
            session_id = "",
            tool = "edit_file",
            summary = f"{change[0]}\n{lines}"[:SUMMARY_CHARS],
            host_access = False,
            origin = turn.origin,
            thread_id = turn.thread_id,
            run_id = turn.run_id,
            tool_call_id = None,
            browser = None,
            created_at = now,
            expires_at = now + int(turn.timeout_s * 1000),
            detail = f"{change[0]}\n\n{lines}",
            change = change,
        )
        self.requests[request.key] = request
        self.claw.spawn(self.route(request, turn.origins), "claw-approval-ask")
        self.claw.spawn(self._expire(request.key, turn.timeout_s), "claw-approval-expire")

    def open_browser(self, question: dict, turn: Optional[TurnInfo]) -> Optional[ApprovalRequest]:
        if turn is not None and turn.refuse:
            return None
        now = int(time.time() * 1000)
        timeout = turn.timeout_s if turn else self.claw.approval_timeout_s("chat")
        prompt = str(question.get("prompt") or question.get("ask") or "").strip()
        host = str(question.get("host") or "").strip()
        request = ApprovalRequest(
            key = self._new_key(),
            kind = "browser",
            approval_id = None,
            session_id = "",
            tool = "browser",
            summary = (prompt or f"{question.get('ask')} {host}".strip())[:SUMMARY_CHARS],
            host_access = False,
            origin = turn.origin if turn else "chat",
            thread_id = turn.thread_id if turn else "",
            run_id = turn.run_id if turn else None,
            tool_call_id = None,
            browser = {
                "host_id": question.get("host_id"),
                "question_id": question.get("question_id"),
                "ask": question.get("ask"),
                "host": host,
            },
            created_at = now,
            expires_at = now + int(timeout * 1000),
        )
        self.requests[request.key] = request
        self.claw.spawn(self.route(request, turn.origins if turn else []), "claw-approval-ask")
        self.claw.spawn(self._expire(request.key, timeout), "claw-approval-expire")
        return request

    async def _expire(self, key: str, timeout_s: float) -> None:
        """The page waits for an answer without a limit of its own; a tool call has one."""
        await asyncio.sleep(timeout_s)
        await self.settle(key, "expired", None)

    def _wants_telegram(self, request: ApprovalRequest, origins: list[str]) -> bool:
        return (
            "telegram" in origins
            or request.origin != "chat"
            or not self.claw.events.viewer_seen_within(VIEWER_GRACE_S)
        )

    async def route(self, request: ApprovalRequest, origins: list[str]) -> None:
        # Addressed now: the outbox never sends it to an account that is paired later.
        rows = [
            {"channel": channel.name, "source": "question", "steps": [{"approval": request.key}]}
            | channel.address()
            for channel in self.claw.delivery.targets(None)
        ]
        for channel in self.claw.channels:
            if not channel.pushes:
                try:
                    await channel.ask_approval(request)
                    request.asked.append(channel.name)
                except Exception:
                    logger.exception("claw: could not ask %s for an approval", channel.name)
        if request.outcome is not None:
            await self._tell_settled(request)
        if rows and not self._wants_telegram(request, origins):
            allowed_s = (request.expires_at - request.created_at) / 1000
            await asyncio.sleep(min(UNANSWERED_S, allowed_s / 2))
        if request.outcome is not None or request.answering is not None:
            return
        for row in rows:
            await asyncio.to_thread(store.queue_outbox, row)
            self.claw.delivery.wake(row["channel"])

    async def decide(self, key: str, decision: str, by: str) -> str:
        from state.tool_approvals import resolve_tool_decision
        from utils.account_context import run_as

        request = self.requests.get(key)
        if request is None or request.outcome is not None:
            return "stale"
        if decision not in ("allow", "deny"):
            return "stale"
        if request.kind == "browser":
            self.claw.emit(
                "approval_settled",
                key = key,
                outcome = "allowed" if decision == "allow" else "denied",
                by = by,
                decision = decision,
                browser = request.browser,
            )
            await self.settle(key, "allowed" if decision == "allow" else "denied", by)
            return "done"
        if request.host_access and by != "studio" and decision == "allow":
            return "studio_only"
        if request.answering is not None:
            return "stale"
        request.answering = by
        if request.change is not None:
            from core.claw import rules

            if decision == "deny":
                await asyncio.to_thread(rules.forget, request.change[0], request.change[2])
            elif not await asyncio.to_thread(rules.allow, *request.change):
                # The owner has changed the file since: that text stays.
                await self.settle(key, "expired", None)
                return "stale"
            await self.settle(key, "denied" if decision == "deny" else "allowed", by)
            return "done"
        resolved = await asyncio.to_thread(
            run_as,
            self.claw.account,
            resolve_tool_decision,
            request.approval_id,
            decision,
            request.session_id,
        )
        if not resolved:
            request.answering = None
            return "stale"
        if decision == "deny":
            await self.settle(key, "denied", by)
        return "done"

    async def settle(self, key: str, outcome: str, by: Optional[str]) -> None:
        request = self.requests.get(key)
        if request is None or request.outcome is not None:
            return
        request.outcome = outcome
        request.by = by
        await self._tell_settled(request)
        self._forget_old()

    async def _tell_settled(self, request: ApprovalRequest) -> None:
        for channel in self.claw.channels:
            if channel.name in request.asked or not channel.pushes:
                try:
                    await channel.approval_settled(request)
                except Exception:
                    logger.exception("claw: could not settle an approval on %s", channel.name)

    def expire_turn(
        self,
        thread_id: Optional[str],
        chat_only: bool = True,
    ) -> None:
        for request in self.pending():
            # The call behind a changed rule file is over already: that question outlives the turn.
            if (
                request.change is None
                and request.thread_id == thread_id
                and (request.origin == "chat" or not chat_only)
            ):
                self.claw.spawn(self.settle(request.key, "cancelled", None), "claw-approval-cancel")

    async def expire_all(self) -> None:
        for request in self.pending():
            await self.settle(request.key, "cancelled", None)

    def _forget_old(self) -> None:
        cutoff = int(time.time() * 1000) - SETTLED_KEEP_S * 1000
        for key, request in list(self.requests.items()):
            if request.outcome is not None and request.created_at < cutoff:
                self.requests.pop(key, None)


def _call_key(tool: dict) -> str:
    from core.inference.tool_loop_controller import canonical_tool_call_key
    arguments = tool.get("arguments")
    return canonical_tool_call_key(
        str(tool.get("tool_name") or ""),
        arguments if isinstance(arguments, dict) else {"": arguments},
    )


def _outcome_of(result: str) -> str:
    from state.tool_approvals import (
        TOOL_APPROVAL_EXPIRED_MESSAGE,
        TOOL_REFUSED_MESSAGE,
        TOOL_REJECTED_MESSAGE,
    )

    if result.startswith(TOOL_APPROVAL_EXPIRED_MESSAGE):
        return "expired"
    if result.startswith(TOOL_REJECTED_MESSAGE) or result.startswith(TOOL_REFUSED_MESSAGE):
        return "denied"
    return "allowed"


def telegram_prompt(request: ApprovalRequest) -> str:
    from core.claw.telegram_format import utf16_len

    shown, cut = request.detail or request.summary, False
    while utf16_len(html.escape(shown)) > TELEGRAM_CHARS:
        shown, cut = shown[: len(shown) * 9 // 10].rstrip(), True
    if "\n" in shown or cut:
        body = html.escape(shown + ("\n..." if cut else ""))
        what = f"<b>{html.escape(_tool_label(request))}</b>\n<pre>{body}</pre>"
    else:
        what = f"<code>{html.escape(f'{_tool_label(request)}: {shown}')}</code>"
    lines = ["Approve this action?", what]
    if cut:
        lines.append("Only the start is shown. Read all of it in Unsloth before you allow it.")
    if request.origin.startswith("job:"):
        lines.append(f"Job: {html.escape(request.origin[4:])}")
    elif request.origin == "heartbeat":
        lines.append("Heartbeat check")
    if request.host_access:
        lines.append("Decide in Unsloth: this reaches files outside the sandbox.")
    return "\n".join(lines)


def telegram_outcome(request: ApprovalRequest) -> str:
    where = {"studio": " in Unsloth", "telegram": " on Telegram"}.get(request.by or "", "")
    head = {
        "allowed": f"Allowed{where}",
        "denied": f"Denied{where}",
        "expired": "Expired: nobody answered in time",
        "cancelled": "Cancelled",
    }.get(request.outcome or "", "Settled")
    return f"{head}\n<code>{html.escape(_label(request))}</code>"


def _tool_label(request: ApprovalRequest) -> str:
    if request.kind == "browser":
        return "browser"
    return "MCP" if request.tool.startswith("mcp__") else request.tool


def _label(request: ApprovalRequest) -> str:
    return f"{_tool_label(request)}: {request.summary}"
