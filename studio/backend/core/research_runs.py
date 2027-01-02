# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import weakref
from core.training.account_jobs import account_is_retired, account_key, job_accounts
from utils.account_context import arun_as, current_account, current_account_id, run_as
import asyncio
import contextlib
import hashlib
import json
import math
import os
import re
import sqlite3
import string
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import partial
from itertools import groupby, zip_longest
from typing import Any, AsyncIterator, Callable, Iterable, NamedTuple

import httpx

from auth import storage as auth_storage
from core.characters.cards import assistant_config
from core.inference.api_monitor import REPLY_SAVED_HEADER
from core.inference.external_provider import _SERVED_WINDOW_PROVIDERS, ExternalProviderClient
from core.inference.llama_admission import llama_admission_config_from_env
from core.inference.marco_reasoning import is_marco_deepresearch
from core.inference.message_content import (
    content_to_text,
    message_text_with_pastes,
    pasted_text_body,
)
from core.inference.npu_backend import is_npu_model_path
from core.inference.providers import validate_provider_base_url
from core.inference.http_stream import aiter_sse_lines
from core.inference.sse_control_frames import delta_reasoning_text
from core.inference.stream_errors import LlamaStreamError, stream_error_from_chunk
from core.inference.tool_loop_controller import is_tool_error, strip_result_for_model
from core.inference.tools import (
    _PAGE_READ_ON_RE,
    RAG_SOURCES_SENTINEL,
    execute_mcp_tool,
    is_unreadable_page,
    execute_tool,
    found_nothing,
    is_high_risk_tool_call,
    mcp_search_tools,
    mcp_thread_scope,
    rag_autoinject_reaches_retrieval,
)
from core.inference.web_access_policy import (
    check_url_access,
    hostname_allowed,
    website_policy_prompt,
)
from core.research.parsing import (
    _closing_fence,
    _MAX_PREVIEW_LABELS,
    _next_unused_seed_action,
    _normalize_research_state,
    _normalize_synthesis_audit,
    _parse_and_validate_action,
    _parse_and_validate_plan,
    _parse_json_object,
    _recover_report_from_reasoning,
    _report_after_boundary,
    _streamed_titles,
    _unused_seed_actions,
)
from core.research.citations import (
    _allowed_document_citations,
    _citation_title,
    _document_source_citation,
    _escape_link_destination,
    _mcp_source_label,
    _trim_url_tail,
    _validate_report,
)
from core.research.language import (
    is_all_english,
    names_english,
    own_request,
    own_words,
    request_turns,
)
from core.research.redaction import _sanitize_public_query, _shield_untrusted
from core.research.prompts import (
    _AGENT_SYSTEM_PROMPT,
    _ATTACHMENTS_PROMPT,
    _LANGUAGE_PROMPT,
    _MARCO_REPORT_GRAMMAR,
    _MARCO_REPORT_INSTRUCTION,
    _NO_REPLY_PROMPT,
    _OWN_REQUEST_PROMPT,
    _PAGE_PART_LABEL,
    _READ_ON_MARK,
    _READ_ON_PROMPT,
    _REPORT_BOUNDARY_MARKER,
    _REPORT_SYSTEM_PROMPT,
    _SYNTHESIS_AUDIT_SYSTEM_PROMPT,
    _WISHES_PROMPT,
    _planner_response_format,
    _planner_system_prompt,
    _system_prompt_with_instructions,
)
from loggers import get_logger
from state import network_requests
from state.tool_policy import get_tool_policy, tools_off_message
from core.inference.reported_cost import reported_cost
from storage import characters_db, credential_secrets, providers_db
from storage import research_runs_db as db
from storage.api_usage_db import cache_writes, hour_cache_writes, note_app_usage
from storage.studio_db import (
    get_chat_message,
    get_chat_project,
    get_chat_thread,
    is_sqlite_busy_error,
    list_chat_messages,
    upsert_chat_message,
)
from utils.host_policy import (
    LOOPBACK_FALLBACK_HOST,
    dial_host,
    prefer_loopback,
    scope_request_host,
)

logger = get_logger(__name__)
_served_context_lengths: dict[tuple[Any, Any], int] = {}
_URL_BLOCK = re.compile(
    r"Title:\s*(?P<title>[^\n]*)\nURL:\s*(?P<url>https?://[^\s]+)\nSnippet:[ \t]*(?P<snippet>.*?)(?=\n\n---|\Z)",
    re.DOTALL,
)
_ATTACHMENT_WRAPPER_LINE = re.compile(
    r"^(?:\[(?:PDF|DOCX|HTML|ODS|ODT|XLSX|PPTX|RTF): [^\n]*\]"
    r"|\[[^\n]*(?:: only the python tool can read this file| could not be uploaded, so it cannot be read)\]"
    r"|PDF (?:has no readable text|file could not be read): [^\n]*"
    r"|Slide \d+|Sheet: [^\t\n]*|\[Truncated: [^\n]*\]|\[Evidence truncated\]"
    r"|<(?:attachment|pasted_text) name=[^\n]*>|</(?:attachment|pasted_text)>)$",
    re.MULTILINE,
)
_OPENAI_RESPONSES_FIXED_SAMPLING_MODEL = re.compile(
    r"^(?:gpt-6-astra(?:[-.]|$)|gpt-5(?:[-.]|$)|gpt-4\.5(?:[-.]|$)|"
    r"o\d+(?:[-.]|$)|codex-mini(?:[-.]|$))"
)
_OPENAI_NON_REASONING_CHAT_ALIAS = re.compile(r"-chat(?:-latest)?$")
_EDIT_RECEIPT = re.compile(r"Edited \./([^\r\n]+) \([1-9]\d* replacements?\)(?:\n|$)")
# RFC 3986 bars unencoded []{}|\^; typographic quotes and CJK punctuation end a URL in prose.
_QUESTION_URL = re.compile(
    r"https?://[^\s<>\"`\x00\[\]{}|\\^\u00ab\u00bb\u2018-\u201f\u3000-\u303f\uff00-\uffef]+",
    re.IGNORECASE,
)
_LINK_MARKUP = re.compile(
    r"^\s*\d+[.)]\s|\[(?:\\.|[^\[\]\\])*\]\(https?://\S+(?:\s+(?:\"[^\"]*\"|'[^']*'))?\)",
    re.IGNORECASE,
)
_QUESTION_URL_PAIRS = {('"', '"'), ("`", "`"), ("<", ">")}
_WALL_CLOCK_TIMEOUT_CANCEL_MESSAGE = "research-wall-clock-timeout"
_MAX_ERROR_CHARS = 500
# Twice what the longest chat costs, so a model with an unknown window gets the answer whole.
_MAX_CONTEXT_PROMPT_COST = 144_000
_MAX_CONTEXT_CHARS = 12_000
_MAX_CONTEXT_MESSAGE_CHARS = 4_000
_MAX_ATTACHMENT_CHARS = 12_000
_MAX_MADE_FILES = 5
_MAX_MADE_FILES_CHARS = 48_000
_CHAT_FILES_SECONDS = 5
_MAX_STEP_RESULT_CHARS = 12_000
_MAX_PASSAGE_CHARS = 4_000
_MAX_SEARCH_PASSAGES_CHARS = 6_000
_MORE_PASSAGES_CHARS = 10_500
_MAX_SYNTHESIS_EVIDENCE_CHARS = 32_000
_LONG_EVIDENCE_ABOVE_TOKENS = 32_768
# The synthesis prompt must fit context or it is silently truncated.
_MIN_SYNTHESIS_EVIDENCE_CHARS = 1_500
# Each section keeps a floor: overflow on a tiny context is recoverable, an empty prompt is not.
_MIN_QUESTION_CHARS = 800
_SYNTHESIS_EVIDENCE_CHARS_PER_TOKEN = 3.0
# Digits, punctuation and non-ASCII letters can take a token each.
_SPARSE_CHARS = string.ascii_letters + " "
# So do the letters of embedded base64.
_ENCODED_RUN = re.compile(r"[A-Za-z0-9+/=_-]{64,}")
_MAX_WHOLE_INSTRUCTIONS_CHARS = 32_000
_SYNTHESIS_CONTEXT_RESERVE_TOKENS = 4_096
_SYNTHESIS_MAX_TOKENS = 16_384
_SYNTHESIS_AUDIT_MAX_TOKENS = 2_048
# Nothing between here and the provider bounds what is sent, and published caps reach 384_000.
_SYNTHESIS_MAX_TOKENS_CEILING = 65_536
# Deliberately pessimistic: overshooting the wall clock loses the run, undershooting shortens it.
_SYNTHESIS_TOKENS_PER_SECOND = 50
_CAP_UNREADABLE = object()
_CAP_LOOKUP_ATTEMPTS = 3
_CAP_LOOKUP_RETRY_SECONDS = 0.2
_PROGRESS_FLUSH_CHARS = 512
_PROGRESS_FLUSH_SECONDS = 0.25
_PROGRESS_FLUSH_CHARS_PER_SECOND = 131_072
# Mirrors EXTERNAL_MIN_OUTPUT_TOKENS_BY_PROVIDER in the client module.
_EXTERNAL_MIN_OUTPUT_TOKENS_BY_PROVIDER = {"kimi": 16_000}
_EXTERNAL_MIN_OUTPUT_TOKENS = 64
# Below this loaded context the prompt scaffolding alone fills the window, so grounding is skipped.
_AUTO_SCRAPE_MIN_CONTEXT_TOKENS = 8_192
# Off by default; enable with UNSLOTH_RESEARCH_AUTO_SCRAPE=1; safe only with the context gate.
_AUTO_SCRAPE_TOP_K = 3
_AUTO_SCRAPE_TOTAL_CHARS = 6_000
_WEB_RAG_TOP_N = 6
_WEB_RAG_MIN_SCORE = 0.30
# routes.inference's 400 when nothing is loaded is transient, not a bad request.
_MODEL_WAIT_POLL_SECONDS = 2.0
# A model that keeps disappearing would re-send forever, so cap how many times one call may wait.
_MAX_MODEL_WAITS = 3
_NO_MODEL_LOADED_DETAIL = "No model loaded"
# Every "no grammar engine here" refusal says this; a re-send fixes those only.
_NO_GRAMMAR_ENGINE_DETAIL = "needs a grammar engine"
# routes.inference reports the same unloaded state this way when auto-switch finds no local match.
_MODEL_NOT_FOUND_CODE = "model_not_found"
# routes.inference 503s with this while an auto-switch to the run's model is still loading.
_MODEL_SWITCH_FAILED_CODE = "model_switch_failed"
# Used when the 503 carries no usable Retry-After, and as the step between switch retries.
_MODEL_SWITCH_RETRY_SECONDS = 5.0
# Long enough for a load already in flight; past that the refusal is the honest answer.
_NAMED_MODEL_WAIT_SECONDS = 60.0
# Transport keepalives prevent HTTP read timeouts without proving that a model is progressing.
_MODEL_FIRST_OUTPUT_TIMEOUT_SECONDS = 120.0
_FIRST_OUTPUT_PROMPT_TOKENS = 12_000
_MODEL_OUTPUT_IDLE_TIMEOUT_SECONDS = 120.0
# FastFlowLM serves one request at a time and Lemonade sends headers at once, so queue wait counts.
_NPU_FIRST_OUTPUT_TIMEOUT_SECONDS = 900.0
# Cancellation is cooperative, so bound the unwind; a stuck iterator keeps a timed-out call open.
_STREAM_CLEANUP_TIMEOUT_SECONDS = 5.0
# The SSE comment routes/inference.py sends while queued, not while the backend is silent.
_ADMISSION_WAIT_COMMENT = ": admission-wait"
_ADMISSION_DONE_COMMENT = ": admission-done"
# Sent only while llama-server's prompt eval advances, so a long prefill is progress, not a stall.
_PREFILL_PROGRESS_COMMENT = ": prefill-progress"
# Queue notices arrive on the configured heartbeat, so allow for a few missed ones.
_ADMISSION_HEARTBEAT_MISSES = 3
# Also the ceiling for any budget, so the poll loop stays bounded however long generation itself runs.
_DEFAULT_MODEL_TIMEOUT_SECONDS = 900.0
_MAX_MODEL_WAIT_BUDGET_SECONDS = 3600.0
# Past hourly provider reset windows, short of parking a run and its lease on a mistaken header.
_MAX_RATE_LIMIT_WAIT_SECONDS = 3600.0
# Retry waits measure against this: a key that expires mid-backoff fails auth locally.
_MODEL_CALL_KEY_LIFETIME_SECONDS = 2 * 60 * 60
# Headroom so the named stall guards expire before HTTPX's own read timeout does.
_STREAM_READ_TIMEOUT_MARGIN_SECONDS = 30.0


def _first_output_budget(config: dict, prompt_tokens: int = 0) -> float:
    budgets = config["budgets"]
    budget = float(budgets.get("firstOutputTimeoutSeconds", _MODEL_FIRST_OUTPUT_TIMEOUT_SECONDS))
    inference = config.get("inferenceRequest") or {}
    if not _external_provider_run(inference) and is_npu_model_path(
        inference.get("model") or config.get("model")
    ):
        budget = max(budget, _NPU_FIRST_OUTPUT_TIMEOUT_SECONDS)
    budget *= max(1.0, prompt_tokens / _FIRST_OUTPUT_PROMPT_TOKENS)
    model_timeout = float(budgets["modelTimeoutSeconds"])
    if model_timeout > 0:
        budget = min(budget, model_timeout)
    return budget


def _model_wait_budget(run: dict) -> float:
    timeout = float(run["config"]["budgets"]["modelTimeoutSeconds"])
    capped = min(timeout or _DEFAULT_MODEL_TIMEOUT_SECONDS, _MAX_MODEL_WAIT_BUDGET_SECONDS)
    return capped / (_MAX_MODEL_WAITS + 1)


def _select_synthesis_report(content: str, reasoning: str) -> str:
    content_report = _report_after_boundary(content, _REPORT_BOUNDARY_MARKER)
    if content_report:
        return content_report
    reasoning_report = _report_after_boundary(reasoning, _REPORT_BOUNDARY_MARKER)
    if content_report == "":
        return reasoning_report or ""
    if content.strip():
        return content.strip()
    return reasoning_report or ""


def _synthesis_needs_recovery(report: str, finish_reason: str | None) -> bool:
    return finish_reason == "length" or not report


def _asks_back(content: str) -> bool:
    return (
        _REPORT_BOUNDARY_MARKER not in content
        and re.search(r"[?？؟]", content) is not None
        and re.search(r"\[(?:Source|Document|MCP)\b|\]\(https?://", content) is None
        and len(re.findall(r"(?m)^#{1,6} ", content)) < 2
    )


def _is_assistant_chat(thread_id: str) -> bool:
    cast = (characters_db.get_chat_scene(thread_id) or {}).get("cast") or ()
    character = characters_db.get_character(cast[0]["characterId"]) if len(cast) == 1 else None
    return assistant_config((character or {}).get("extensions")) is not None


# Missing/unknown finish reasons may be a bare EOF, so only 'stop' counts as natural.
_NATURAL_FINISH_REASONS = frozenset({"stop"})


def _auto_scrape_default() -> int:
    raw = os.environ.get("UNSLOTH_RESEARCH_AUTO_SCRAPE", "").strip().lower()
    if not raw:
        return 0
    if raw in ("0", "false", "no", "off"):
        return 0
    if raw in ("1", "true", "yes", "on"):
        return _AUTO_SCRAPE_TOP_K
    try:
        return max(0, min(int(raw), _AUTO_SCRAPE_TOP_K))
    except ValueError:
        return 0


# Nav menus, language sidebars and percent-encoded link lists are not evidence and derail retrieval.
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_PERCENT_ESCAPE = re.compile(r"%[0-9A-Fa-f]{2}")
_LIST_PREFIX = re.compile(r"^(?:[\*\-\+•]|\d+[.)])\s")
_BLANK_RUN = re.compile(r"\n\n\n+")
# Tracking URLs are single 80+ char tokens that small models echo.
_LONG_TOKEN = re.compile(r"\S{80,}")


def _clean_scraped_text(text: str) -> str:
    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append("")
            continue
        if len(_PERCENT_ESCAPE.findall(stripped)) >= 4:
            continue
        if _LONG_TOKEN.search(stripped):
            continue
        prose = _MD_LINK.sub(r"\1", stripped).strip()
        if "](" in stripped and (
            _LIST_PREFIX.match(stripped) or len(prose) <= max(30, len(stripped) // 3)
        ):
            continue
        kept.append(line)
    return _BLANK_RUN.sub("\n\n", "\n".join(kept)).strip()


class RunCancelled(Exception):
    pass


class LeaseLost(Exception):
    pass


class ModelOutputIdleTimeout(httpx.ReadTimeout):
    def __init__(self, message: str = "Local model stopped producing output"):
        super().__init__(message)


class ModelFirstOutputTimeout(httpx.ReadTimeout):
    def __init__(self, message: str = "Local model never produced output"):
        super().__init__(message)


class ModelWallClockTimeout(httpx.ReadTimeout):
    pass


# Every separator, not just "\n": one survivor lets provider text open a block of its own.
_LINE_SEPARATOR = re.compile(r"[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]+")


def _safe_error(exc: BaseException) -> str:
    if isinstance(exc, ModelFirstOutputTimeout):
        return "Local model never started producing output"
    if isinstance(exc, ModelOutputIdleTimeout):
        return "Local model stopped producing output before completion"
    if isinstance(exc, ModelWallClockTimeout):
        return "Local model request exhausted its total time budget"
    if isinstance(exc, httpx.TimeoutException):
        return "Local model request timed out"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"Local model request failed with HTTP {exc.response.status_code}"
    # str() must stay the server text: routes/inference.py's token-count regex matches it.
    friendly = getattr(exc, "friendly", None)
    text = friendly if isinstance(friendly, str) and friendly else str(exc)
    text = _LINE_SEPARATOR.sub(" ", text).strip()
    return (text or exc.__class__.__name__)[:_MAX_ERROR_CHARS]


def _extract_text(message: dict) -> str:
    return message_text_with_pastes(message).strip()


def _linked_pages(*texts: str) -> list[str]:
    return list(
        dict.fromkeys(
            _question_url(text, match)
            for text in dict.fromkeys(texts)
            for match in _QUESTION_URL.finditer(text)
        )
    )


def _is_link_entry(line: str) -> bool:
    beside = _QUESTION_URL.sub("", _LINK_MARKUP.sub("", line))
    return len(_linked_pages(line)) == 1 and not re.search(r"[^\W_]", beside)


def _is_link_list(text: str) -> bool:
    return all(_is_link_entry(line) for line in text.splitlines() if line.strip())


def _typed_text(message: dict) -> str:
    return content_to_text(message.get("content")).strip()


def _agreed_site(account_id: str, run: dict, refused: list[str], host: str) -> bool:
    if network_requests.granted(account_id, run["threadId"], host, "clicked"):
        return True
    config = run["config"]
    if "namedSites" in config and not config.get("viaApiKey"):
        policy = config.get("websitePolicy") or {}
        if host.removeprefix("www.") in config["namedSites"] or (
            policy.get("allowedDomains") and hostname_allowed(host, policy)
        ):
            return True
    refused.append(host)
    return False


def _research_question_context(
    thread_id: str,
    user_message_id: str,
    override: str = "",
    text_of: Callable[[dict], str] = _extract_text,
) -> tuple[str, str, str]:
    messages = list_chat_messages(thread_id)
    by_id = {str(message["id"]): message for message in messages}
    user = by_id.get(user_message_id)
    user_text = text_of(user or {})
    question = override.strip() or user_text
    if not user:
        return question, "[]", user_text

    ancestors: list[dict] = []
    seen = {user_message_id}
    parent_id = user.get("parentId")
    while isinstance(parent_id, str) and parent_id and parent_id not in seen:
        seen.add(parent_id)
        parent = by_id.get(parent_id)
        if parent is None:
            break
        ancestors.append(parent)
        parent_id = parent.get("parentId")
    ancestors.reverse()

    remaining = _MAX_CONTEXT_CHARS
    whole = False
    turns: list[dict[str, str]] = []
    for message in reversed(ancestors):
        text = text_of(message).strip()
        role = str(message.get("role") or "").strip()
        if not text or role not in {"user", "assistant"}:
            continue
        kept = text[: min(_MAX_CONTEXT_MESSAGE_CHARS, remaining)]
        if not kept:
            break
        remaining -= len(kept)
        if (
            role == "assistant"
            and not whole
            and _MAX_CONTEXT_MESSAGE_CHARS == len(kept) < len(text)
        ):
            whole = True
            kept = text[:_MAX_CONTEXT_CHARS]
        turns.append({"role": role, "content": kept})
        if remaining <= 0:
            break
    turns.reverse()
    return question, json.dumps(turns, ensure_ascii = False), user_text


def _language_prompt(
    run: dict,
    question: str,
    output: str,
    *,
    report: bool = False,
) -> str:
    # A small model ignores "answer in English" when it plans a request in another language.
    english = names_english(str(run["config"].get("instructions") or ""))
    wishes = report and not run["config"].get("pastedText")
    if english and not wishes:
        return ""
    _, context, typed = _research_question_context(
        run["threadId"], run["userMessageId"], "", _typed_text
    )
    if not typed:
        return ""
    earlier = json.loads(context)
    words = "" if english else own_words(typed, question, earlier)
    prompt = _LANGUAGE_PROMPT.format(words = _shield_untrusted(words), output = output) if words else ""
    if not wishes:
        return prompt
    turns = request_turns(typed, [] if "?" in typed else earlier, _asks_back)
    asked = [own_request(turn) for turn in turns]
    if not all(asked):
        return prompt
    if words or typed == question:
        return prompt + _WISHES_PROMPT if asked == turns else prompt
    said = "\n".join(asked)
    if not is_all_english(said, question):
        return ""
    return _OWN_REQUEST_PROMPT.format(words = _shield_untrusted(said)) + _WISHES_PROMPT


def _cut_messages(context: str) -> str:
    turns = json.loads(context)
    for turn in turns:
        turn["content"] = turn["content"][:_MAX_CONTEXT_MESSAGE_CHARS]
    return json.dumps(turns, ensure_ascii = False)


def _fit_conversation_context(
    context: str,
    limit: int,
    room: int | None = None,
) -> str:
    cut = _cut_messages(context)
    fitted = _trim_conversation(cut, min(limit, _MAX_CONTEXT_CHARS))
    if cut == context or limit <= _MAX_CONTEXT_CHARS:
        return fitted
    turns = json.loads(fitted)
    for turn, long in zip(reversed(turns), reversed(json.loads(context))):
        if len(long["content"]) > _MAX_CONTEXT_MESSAGE_CHARS:
            turn["content"] = long["content"]
    whole = json.dumps(turns, ensure_ascii = False)
    # The rest of the prompt is counted in characters; dense scripts need more tokens for it.
    most = limit // 2 if room is None else min(limit // 2, room)
    return whole if _prompt_cost(whole) <= most else fitted


def _trim_conversation(context: str, limit: int) -> str:
    if len(context) <= limit or limit < len("[]"):
        return context[:limit]
    remaining = limit - len("[]")
    turns: list[dict[str, str]] = []
    for turn in reversed(json.loads(context)):
        cost = len(json.dumps(turn, ensure_ascii = False)) + (len(", ") if turns else 0)
        if cost > remaining:
            separator = len(", ") if turns else 0
            low, high = 0, len(turn["content"])
            while low < high:
                mid = (low + high + 1) // 2
                candidate = {**turn, "content": turn["content"][:mid]}
                if len(json.dumps(candidate, ensure_ascii = False)) + separator <= remaining:
                    low = mid
                else:
                    high = mid - 1
            content = turn["content"][:low]
            if content:
                turns.append({**turn, "content": content})
            break
        turns.append(turn)
        remaining -= cost
    turns.reverse()
    return json.dumps(turns, ensure_ascii = False)


def _chat_file(
    thread_id: str,
    session: str,
    name: str,
    label: str,
    original: str = "",
) -> str | None:
    from core.chat_originals import MAX_BYTES
    from core.inference import file_history
    from core.library import _open_regular
    from core.rag import parsers
    from routes.inference import _contained_sandbox_path

    try:
        if name.startswith(("/", "\\")):
            return None
        name = name.replace(os.sep, "/")
        folder, path = _contained_sandbox_path(session, name)
        if os.path.relpath(path, folder).replace(os.sep, "/") != name:
            return None
        with _open_regular(path) as source:
            data = source.read(MAX_BYTES + 1)
        digest = hashlib.sha256(data).hexdigest()
        history = file_history.store()
        shared = session != thread_id or name in history.others_texts(thread_id, session)
        own = history.last_wrote if shared else history.no_other_chat_wrote
        if len(data) > MAX_BYTES or digest == original or not own(thread_id, folder, name, digest):
            return None
        with tempfile.TemporaryDirectory() as spare:
            copy = os.path.join(spare, os.path.basename(path))
            with open(copy, "wb") as target:
                target.write(data)
            text = "\n\n".join(page.text for page in parsers.parse_for_chat(copy)).strip()
    except Exception:
        logger.debug("research.chat_file_unreadable", exc_info = True)
        return None
    return f"<attachment name={label}>\n{text}\n</attachment>" if text else ""


def _moved_name(thread_id: str, copies: dict, session: str, name: str) -> str:
    from core.inference.moved_chats import _history
    own = _history("moved_files", thread_id, session).get(name, ("", None))[1]
    return copies.get(own, "") if own else ""


def _saved_names(
    thread_id: str, copies: dict, reply: dict, session: str, project: dict
) -> list[tuple[str, ...]]:
    from core.inference.tools import _ATTACHMENTS_DIR
    from core.rag.config import DOCUMENT_UPLOAD_EXTS, SUPPORTED_UPLOAD_EXTS
    from core.rag.conversation_archive import _sandbox_wrapper

    kinds = SUPPORTED_UPLOAD_EXTS | DOCUMENT_UPLOAD_EXTS | {".csv", ".tsv"}
    content = reply.get("content")
    names: list[tuple[str, ...]] = []
    for part in reversed(content if isinstance(content, list) else []):
        result = part.get("result") if isinstance(part, dict) else None
        if not _sandbox_wrapper(result, part.get("toolName")):
            continue
        saved = [file["name"] for file in result.get("files") or []]
        if part["toolName"] == "edit_file" and (edit := _EDIT_RECEIPT.match(result["text"])):
            saved.append(edit[1])
        ran_in = result["sessionId"], result.get("folder", project.get("unmarkedFolder"))
        here = ran_in == (session, project.get("folder"))
        for name in saved:
            if ran_in[0] != session:
                moved = _moved_name(thread_id, copies, ran_in[0], name)
            else:
                moved = copies.get(name, "")
            candidates = (name, moved) if here and name != moved else (moved,)
            choices = tuple(
                path
                for path in candidates
                if os.path.splitext(path)[1].lower() in kinds
                and not path.startswith(_ATTACHMENTS_DIR)
            )
            if choices and choices not in names:
                names.append(choices)
                if len(names) == _MAX_MADE_FILES:
                    return names
    return names


def _message_attachments(message: dict):
    attachments = message.get("attachments")
    if message.get("role") == "user" and isinstance(attachments, (list, tuple)):
        for index, item in enumerate(attachments):
            if isinstance(item, dict):
                yield (message["id"], str(item.get("id") or index)), item


def _read_chat_files(
    thread_id: str, user_message_id: str, changed: dict[tuple[str, str], str], made: dict[str, str]
) -> None:
    from core.chat_originals import attachment_sha256
    from core.inference.moved_chats import _history
    from core.inference.tools import project_session_id, sandbox_attachment_path
    from core.scheduled_tasks.scheduler import _message_pictures

    until = time.monotonic() + _CHAT_FILES_SECONDS
    project = get_chat_project((get_chat_thread(thread_id) or {}).get("projectId") or "") or {}
    session = project_session_id(project["id"]) if project else thread_id
    moved = _history("moved_files", thread_id, session).items()
    copies = {name: copy for copy, (_digest, name) in moved}
    by_id = {message["id"]: message for message in list_chat_messages(thread_id)}
    branch: list[dict] = []
    message = by_id.pop(user_message_id, None)
    while message is not None:
        branch.append(message)
        message = by_id.pop(message.get("parentId"), None)
    read: set[str] = set()
    for key, attachment in (pair for message in branch for pair in _message_attachments(message)):
        original = attachment_sha256(attachment)
        if original is None:
            continue
        path = sandbox_attachment_path(original, str(attachment.get("name") or ""))
        place = attachment.get("projectPlace")
        there, own = (
            (place.get("sessionId"), place.get("file")) if isinstance(place, dict) else ("", "")
        )
        there, _, folder = str(there or "").partition("@")
        elsewhere = there == session and folder not in ("", str(project.get("folder")))
        if (
            there
            and not elsewhere
            and not content_to_text(attachment.get("content")).startswith("<document_annotations ")
        ):
            name = own if there == session else _moved_name(thread_id, copies, there, own)
        else:
            name = copies.get(path, path)
        if name and time.monotonic() < until:
            text = _chat_file(thread_id, session, name, os.path.basename(path), original)
            if text is not None:
                changed[key] = text
                read.add(name)
    if len(branch) < 2 or any(map(_message_pictures, branch[:3])):
        return
    for choices in _saved_names(thread_id, copies, branch[1], session, project):
        for name in choices:
            if name in read or time.monotonic() >= until:
                break
            text = _chat_file(thread_id, session, name, name)
            if text is not None:
                if text:
                    made[text] = name
                break


def _research_attachments(
    thread_id: str, user_message_id: str, question: str, changed: dict[tuple[str, str], str]
) -> dict[str, str]:
    by_id = {str(message["id"]): message for message in list_chat_messages(thread_id)}
    texts: list[tuple[str, str]] = []
    seen: set[str] = set()
    message = by_id.get(user_message_id)
    while message is not None and str(message["id"]) not in seen:
        seen.add(str(message["id"]))
        for key, attachment in reversed(list(_message_attachments(message))):
            text = (
                changed[key]
                if key in changed
                else content_to_text(attachment.get("content")).strip()
            )
            if text and (pasted_text_body(text) or text) not in question:
                texts.append((text, str(attachment.get("name") or "attachment")))
        parent_id = message.get("parentId")
        message = by_id.get(parent_id) if isinstance(parent_id, str) else None
    grouped = {}
    for text, name in reversed(texts):
        names = grouped.setdefault(text, [])
        if name not in names:
            names.append(name)
    return {text: ", ".join(names) for text, names in grouped.items()}


def _thread_documents(
    run: dict, question: str
) -> tuple[dict[str, list[dict]], dict[str, tuple[str, int]]]:
    from core.rag import config, store
    from core.rag.tool import whole_document_context
    from storage import rag_db

    scope = run["config"]["ragScope"]
    thread_id = scope.get("thread_id")
    if thread_id != run["threadId"] or scope.get("autoinject") == "off":
        return {}, {}
    asked = [{"role": "user", "content": question}]
    if config.WHOLE_DOC_MAX_TOKENS <= 0 or not rag_autoinject_reaches_retrieval(asked, scope)[1]:
        return {}, {}
    limit = config.WHOLE_DOC_MAX_TOKENS
    if config.WHOLE_DOC_FILLS_CONTEXT and not _external_provider_run(_run_inference_request(run)):
        limit = sys.maxsize
    whole = whole_document_context(scope_thread_id = thread_id, max_tokens = limit)
    if not whole:
        conn = rag_db.get_connection()
        try:
            files = store.list_documents(conn, store.thread_scope(thread_id))
        finally:
            conn.close()
        return {}, {
            doc["id"]: (doc["filename"], doc["num_chunks"])
            for doc in reversed(files)
            if doc["status"] == "completed" and doc["num_chunks"]
        }
    documents: dict[str, list[dict]] = {}
    inventory = {}
    for doc_id, passages in groupby(whole[1], lambda source: source["documentId"]):
        sources = list(passages)
        inventory[doc_id] = sources[0]["filename"], len(sources)
        pages = []
        for _, chunks in groupby(sources, _document_source_citation):
            page = list(chunks)
            pages.append({**page[0], "text": "\n".join(chunk["text"] for chunk in page)})
        documents[doc_id] = pages
    return documents, inventory


def _research_pictures(run: dict) -> list[dict]:
    from core.scheduled_tasks.scheduler import _HISTORY_PICTURES, _message_pictures

    if _external_provider_run(_run_inference_request(run)):
        return []
    by_id = {message["id"]: message for message in list_chat_messages(run["threadId"])}
    urls: list[str] = []
    message = by_id.get(run["userMessageId"])
    for _ in range(3):
        if urls or message is None:
            break
        urls = _message_pictures(message)
        message = by_id.get(message.get("parentId"))
    return [{"type": "image_url", "image_url": {"url": url}} for url in urls[-_HISTORY_PICTURES:]]


def _kept_slot(run: dict) -> Any:
    return _slot_of(_run_inference_request(run).get("model") or run["config"].get("model"))


def _slot_of(model: str | None) -> Any:
    # As chat routes the run's requests; None is the primary.
    from core.inference import model_slots
    from routes.inference import _loaded_satisfies

    kept = model_slots.visible()
    return model_slots.serving_slot(model, kept, _loaded_satisfies) if model and kept else None


def _run_reads_pictures(run: dict) -> bool:
    from core.inference import model_slots
    from core.scheduled_tasks.scheduler import serving_model_reads_pictures
    return model_slots.in_slot(_kept_slot(run), serving_model_reads_pictures)


def _sent_size(backend: Any, picture: dict) -> tuple[int, int] | None:
    # Chat's resize_image shrinks a photo before the worker reads it.
    from core.inference.context_window import image_dimensions

    size = image_dimensions(picture)
    if size is None:
        return None
    ratio = min(1, backend.image_max_side() / max(size))
    return max(1, int(size[0] * ratio)), max(1, int(size[1] * ratio))


def _count_pictures(pictures: list[dict], cancel: threading.Event) -> None:
    from core.inference.context_window import image_dimensions
    from routes.inference import get_llama_cpp_backend

    llama = get_llama_cpp_backend()
    if llama.is_loaded:
        for size in filter(None, map(image_dimensions, pictures)):
            if cancel.is_set():
                break
            llama.image_tokens(*size)
    elif backend := _peek_inference_backend():
        for size in filter(None, (_sent_size(backend, picture) for picture in pictures)):
            if cancel.is_set():
                break
            try:
                backend.image_tokens(*size, screenshot = False, cancel_event = cancel)
            except Exception:
                logger.debug("research.picture_count_failed", exc_info = True)


def _picture_tokens(picture: dict) -> int:
    from core.inference.llama_cpp import _image_token_price
    from routes.inference import get_llama_cpp_backend

    llama = get_llama_cpp_backend()
    if llama.is_loaded:
        return _image_token_price(llama, picture)
    if backend := _peek_inference_backend():
        # Only what _count_pictures cached: asking the worker here would block the event loop.
        generation, counts = backend._image_token_counts
        if counts and generation == backend.load_generation:
            tokens = counts.get((_sent_size(backend, picture), False))
            if tokens is not None:
                # Llama 3.2 Vision leaves its date line out beside a picture, so it counts below zero.
                return max(1, tokens)
    return _image_token_price(None, picture)


def _positive_int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _peek_inference_backend() -> Any:
    """Never builds an orchestrator: that would block the loop on a torch import."""
    from core.inference import get_inference_backend

    # Read the orchestrator the API layer uses, not the subprocess singleton.
    try:
        from core.inference.orchestrator import get_inference_backend as _real
        from core.inference.orchestrator import peek_inference_backend
    except Exception:
        return get_inference_backend()
    return (
        get_inference_backend() if get_inference_backend is not _real else peek_inference_backend()
    )


def _external_provider_run(inference: dict[str, Any] | None) -> bool:
    return bool((inference or {}).get("providerType"))


def _run_inference_request(run: dict) -> dict[str, Any]:
    return (run.get("config") or {}).get("inferenceRequest") or {}


def _uses_local_marco(run: dict) -> bool:
    inference = _run_inference_request(run)
    return not _external_provider_run(inference) and is_marco_deepresearch(
        inference.get("model") or run["config"].get("model")
    )


def _served_window_key(inference: dict[str, Any]) -> tuple[Any, Any]:
    return inference.get("providerId"), inference.get("externalModel")


def _saved_connection_client(run: dict) -> ExternalProviderClient | None:
    inference = _run_inference_request(run)
    provider_id = inference["providerId"]
    provider = providers_db.get_provider(provider_id)
    if provider is None or not provider["is_enabled"]:
        return None
    headers = provider.get("extra_headers")
    client = ExternalProviderClient(
        provider_type = provider["provider_type"],
        base_url = validate_provider_base_url(provider["base_url"]),
        api_key = credential_secrets.resolve_provider_api_key(provider_id, None),
        api_type = provider.get("api_type", "chat_completions"),
        **({"extra_headers": headers} if headers else {}),
    )
    client.set_header_context(f"research:{run['id']}", inference["externalModel"])
    return client


async def _guarded_connection_client(run: dict) -> ExternalProviderClient | None:
    from routes.provider_credentials import provider_config_guard

    provider_id = _run_inference_request(run)["providerId"]
    provider = await asyncio.to_thread(providers_db.get_provider, provider_id)
    if provider is None:
        return None
    # A concurrent edit must not pair the old endpoint with the new key.
    async with provider_config_guard(
        provider_id, shared_by_owner = bool(provider.get("shared_by_owner"))
    ):
        return await asyncio.to_thread(_saved_connection_client, run)


async def _refresh_served_context_length(run: dict) -> None:
    inference = _run_inference_request(run)
    window = None
    if inference.get("providerType") in _SERVED_WINDOW_PROVIDERS:
        try:
            client = await _guarded_connection_client(run)
            if client is not None:
                window = await client.served_context_window(inference["externalModel"])
        except Exception:
            logger.debug("research.served_window_probe_failed", exc_info = True)
    if window:
        _served_context_lengths[_served_window_key(inference)] = window
    else:
        _served_context_lengths.pop(_served_window_key(inference), None)


def _loaded_context_length(inference: dict[str, Any] | None = None) -> int | None:
    """Reads the orchestrator the routes use, not the ML worker."""
    if _external_provider_run(inference):
        return _served_context_lengths.get(_served_window_key(inference))
    try:
        from routes.inference import get_llama_cpp_backend
        llama = get_llama_cpp_backend()
        if getattr(llama, "is_loaded", False):
            ctx = _positive_int_or_none(getattr(llama, "context_length", None))
            if ctx is not None:
                return ctx
    except Exception:
        logger.debug("research.context_probe_llama_failed", exc_info = True)
    try:
        backend = _peek_inference_backend()
        name = getattr(backend, "active_model_name", None)
        models = getattr(backend, "models", {}) or {}
        info = models.get(name) if (name and isinstance(models, dict)) else None
        for candidate in (
            (info or {}).get("context_length"),
            getattr(backend, "context_length", None),
            getattr(backend, "max_seq_length", None),
        ):
            ctx = _positive_int_or_none(candidate)
            if ctx is not None:
                return ctx
    except Exception:
        logger.debug("research.context_probe_failed", exc_info = True)
    return None


def _estimate_prompt_tokens(messages: list[dict]) -> int:
    chars = pictures = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            chars += len(content)
            continue
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str):
                        chars += len(text)
                    elif part.get("type") == "image_url":
                        pictures += _picture_tokens(part)
    tokens = int(chars / _SYNTHESIS_EVIDENCE_CHARS_PER_TOKEN) + pictures
    return max(1, tokens + len(messages) * 4)


def _local_prompt_tokens(messages: list[dict], inference: dict[str, Any] | None) -> int | None:
    """Blocks: call it off the event loop."""
    if _external_provider_run(inference):
        return None
    texts, pictures = [], 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            parts = [part for part in content if isinstance(part, dict)]
            pictures += sum(_picture_tokens(p) for p in parts if p.get("type") == "image_url")
            content = "".join(p["text"] for p in parts if isinstance(p.get("text"), str))
        texts.append({**message, "content": content})

    def count() -> int:
        from routes.inference import get_llama_cpp_backend
        llama = get_llama_cpp_backend()
        return llama.count_chat_tokens(texts) if llama.is_loaded else 0

    try:
        from core.inference import model_slots
        tokens = model_slots.in_slot(_slot_of((inference or {}).get("model")), count)
        if isinstance(tokens, int) and tokens > 0:
            return tokens + pictures
    except Exception:
        logger.debug("research.tokenizer_unavailable", exc_info = True)
    return None


def _clamp_max_tokens_for_context(
    requested: int,
    messages: list[dict],
    *,
    context_length: int | None = None,
    inference: dict[str, Any] | None = None,
) -> int:
    ctx = context_length if context_length is not None else _loaded_context_length(inference)
    if not ctx:
        return requested
    used = _estimate_prompt_tokens(messages)
    if used + requested > ctx:
        used = _local_prompt_tokens(messages, inference) or used
    return max(1, min(requested, ctx - used))


def _resolve_max_tokens(
    max_tokens: int | None, inference: dict[str, Any], messages: list[dict]
) -> int:
    if max_tokens is None:
        requested = min(int(inference.get("maxTokens") or 4096), 8192)
    else:
        # Re-capping a budget the caller already resolved is what truncated the report.
        requested = max(1, int(max_tokens))
    # Defers rather than short-circuits: a provider run has a window only if its server reports one.
    return _clamp_max_tokens_for_context(requested, messages, inference = inference)


def _synthesis_max_tokens(inference: dict[str, Any], model_timeout_seconds: Any = None) -> int:
    if not inference.get("providerType"):
        return _SYNTHESIS_MAX_TOKENS
    floor = _provider_output_floor(inference.get("providerType"))
    saved = _saved_connection_cap(inference.get("providerId"))
    if saved is _CAP_UNREADABLE:
        # Neither cap is confirmable: take the smaller, as losing a run to a transient lock costs more.
        unconfirmed = _positive_int_or_none(inference.get("maxOutputTokens"))
        return max(min(unconfirmed or _SYNTHESIS_MAX_TOKENS, _SYNTHESIS_MAX_TOKENS), floor)
    resolved = _positive_int_or_none(inference.get("maxOutputTokens"))
    if resolved and not saved and inference.get("maxOutputTokensFromSavedCap") is True:
        # Only the saved cap backs this number; on undocumented models, clearing that cap must take effect.
        resolved = None
    if resolved:
        # The run is durable, so the cap can have been lowered since the client resolved this.
        budget = min(resolved, saved) if saved else resolved
    else:
        # Legacy run: the saved cap is connection-wide, so raising on it would be a guess.
        budget = _SYNTHESIS_MAX_TOKENS
    # Below its provider floor a thinking answer is cut off before the report starts.
    return max(
        min(budget, _synthesis_budget_ceiling(model_timeout_seconds)),
        _report_floor(inference),
        floor,
    )


def _report_floor(inference: dict[str, Any]) -> int:
    """Default report budget: only a model's own published limit may lower it, never a chat override."""
    published = _positive_int_or_none(inference.get("maxOutputTokensPublished"))
    if published:
        return min(_SYNTHESIS_MAX_TOKENS, published)
    return _SYNTHESIS_MAX_TOKENS


def _synthesis_budget_ceiling(model_timeout_seconds: Any = None) -> int:
    """Never below _SYNTHESIS_MAX_TOKENS; a timeout aborts without the report."""
    ceiling = _SYNTHESIS_MAX_TOKENS_CEILING
    timeout = model_timeout_seconds
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        timeout = None
    # 0 is "unlimited" in the budgets schema.
    if timeout and timeout > 0:
        ceiling = min(ceiling, int(timeout * _SYNTHESIS_TOKENS_PER_SECOND))
    return max(ceiling, _SYNTHESIS_MAX_TOKENS)


def _provider_output_floor(provider_type: object) -> int:
    if not isinstance(provider_type, str):
        return _EXTERNAL_MIN_OUTPUT_TOKENS
    return _EXTERNAL_MIN_OUTPUT_TOKENS_BY_PROVIDER.get(provider_type, _EXTERNAL_MIN_OUTPUT_TOKENS)


def _saved_connection_cap(provider_id: object) -> int | None | object:
    """An unreadable cap is not uncapped: it may have been lowered since the durable run was created."""
    if not isinstance(provider_id, str):
        return None
    for attempt in range(_CAP_LOOKUP_ATTEMPTS):
        try:
            provider = providers_db.get_provider(provider_id) or {}
        except Exception:
            logger.debug("research.provider_cap_probe_failed", exc_info = True)
            # A read that lost the writer lock is transient, and this runs off the loop.
            if attempt + 1 < _CAP_LOOKUP_ATTEMPTS:
                time.sleep(_CAP_LOOKUP_RETRY_SECONDS)
                continue
            return _CAP_UNREADABLE
        return _positive_int_or_none(provider.get("max_output_tokens"))
    return _CAP_UNREADABLE


def _custom_responses_rejects_sampling(inference: dict[str, Any]) -> bool:
    if inference.get("providerType") != "custom":
        return False
    provider_id = inference.get("providerId")
    if not isinstance(provider_id, str) or not provider_id:
        return False
    try:
        provider = providers_db.get_provider(provider_id) or {}
    except Exception:
        logger.debug("research.provider_api_type_probe_failed", exc_info = True)
        return False
    if provider.get("provider_type") != "custom" or provider.get("api_type") != "responses":
        return False

    model = str(inference.get("externalModel") or inference.get("model") or "").strip().lower()
    if _OPENAI_NON_REASONING_CHAT_ALIAS.search(model):
        return False
    # Upstream contract: codex-mini and gpt-4.5 reject sampling fields regardless of UI flags.
    return _OPENAI_RESPONSES_FIXED_SAMPLING_MODEL.match(model) is not None


def _normalize_completion_usage(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    usage: dict[str, Any] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = raw.get(key)
        if isinstance(value, (int, float)):
            usage[key] = int(value)
    details = raw.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if cached is None:
        cached = raw.get("cache_read_input_tokens")
    if usage and isinstance(cached, (int, float)) and cached:
        usage["cached_tokens"] = int(cached)
    if usage and (written := cache_writes(raw)):
        usage["cache_creation_input_tokens"] = written
        if hour := hour_cache_writes(raw):
            usage["cache_creation"] = {"ephemeral_1h_input_tokens": hour}
    if usage and raw.get("speed") == "fast":
        usage["speed"] = "fast"
    if usage and (charged := reported_cost(raw)) is not None:
        usage["cost_nano_usd"] = charged
    return usage or None


def _completion_hit_context_wall(
    usage: dict[str, Any] | None,
    *,
    requested_max_tokens: int,
    context_length: int | None = None,
    inference: dict[str, Any] | None = None,
) -> bool:
    if not usage:
        return False
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or prompt_tokens + completion_tokens)
    ctx = context_length if context_length is not None else _loaded_context_length(inference)
    if ctx is not None and total_tokens >= ctx:
        return True
    return completion_tokens < requested_max_tokens


def _synthesis_length_limit_error(
    usage: dict[str, Any] | None,
    *,
    requested_max_tokens: int,
    inference: dict[str, Any] | None = None,
) -> str:
    # Saved connections skip loaded context; their cap is an output limit, not Context Length.
    if _external_provider_run(inference):
        return "Connected model report reached its output limit before completion"
    if _completion_hit_context_wall(
        usage, requested_max_tokens = requested_max_tokens, inference = inference
    ):
        return (
            "Local model report hit the loaded context window before completion. "
            "Increase Context Length in chat settings or reduce the research evidence size."
        )
    return "Local model report reached its output limit before completion"


async def _response_format_unsupported(response: httpx.Response) -> bool:
    """Only the API's explicit guided-decoding refusal permits a prompt-only retry."""
    if response.status_code != 400:
        return False
    try:
        await response.aread()
        body = response.json()
    except Exception:
        return False
    error = body.get("error") if isinstance(body, dict) else None
    return (
        isinstance(error, dict)
        and error.get("code") == "unsupported_parameter"
        and error.get("param") == "response_format"
        # Code and param alone also match audio and tool-loop refusals, which no re-send fixes.
        and _NO_GRAMMAR_ENGINE_DETAIL in str(error.get("message") or "")
    )


async def _stop_at_token_limit(response: httpx.Response) -> None:
    if response.status_code == 429 and response.headers.get("x-should-retry") == "false":
        await response.aread()
        raise RuntimeError(response.json()["error"]["message"])


async def _model_unloaded(response: httpx.Response) -> str | None:
    """Names the transient refusal (empty, named, switching) a durable run waits out, else None."""
    if response.status_code not in (400, 404, 503):
        return None
    try:
        body = await response.aread()
    except Exception:
        return None
    text = body.decode("utf-8", "replace")
    if response.status_code == 400:
        return "empty" if _NO_MODEL_LOADED_DETAIL in text else None
    if response.status_code == 503:
        return "switching" if _MODEL_SWITCH_FAILED_CODE in text else None
    return "named" if _MODEL_NOT_FOUND_CODE in text else None


def _retry_after_delay(raw: object) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        delay = float(text)
    except ValueError:
        try:
            at = parsedate_to_datetime(text)
        except (IndexError, TypeError, ValueError):
            return None
        if at is None:
            return None
        if at.tzinfo is None:
            # RFC 9110 dates are GMT, so a missing zone is not local time.
            at = at.replace(tzinfo = timezone.utc)
        delay = (at - datetime.now(timezone.utc)).total_seconds()
    return delay if delay > 0 else None


def _retry_after_seconds(response: httpx.Response) -> float | None:
    return _retry_after_delay(response.headers.get("Retry-After"))


async def _peek_stream_head(lines: AsyncIterator[str]) -> str | None:
    """Returns only the first line: a proxied refusal is always first."""
    async for line in lines:
        return line
    return None


def _stream_rate_limit_delay(head: str | None) -> float | None:
    """None if the line is not a 429 refusal, 0.0 if it gives no delay."""
    if head is None or not head.startswith("data:"):
        return None
    try:
        chunk = json.loads(head[5:].strip())
    except (TypeError, ValueError):
        return None
    error = chunk.get("error") if isinstance(chunk, dict) else None
    if not isinstance(error, dict):
        return None
    if str(error.get("code")) != "429" and error.get("type") != "rate_limit_error":
        return None
    metadata = error.get("metadata")
    if isinstance(metadata, dict) and metadata.get("terminal"):
        # Quota exhausted: no wait clears it.
        return None
    requested = error.get("retry_after")
    if requested is None and isinstance(metadata, dict):
        requested = metadata.get("retry_after")
    return _retry_after_delay(requested) or 0.0


async def _with_head(head: str | None, rest: AsyncIterator[str]) -> AsyncIterator[str]:
    if head is not None:
        yield head
    async for line in rest:
        yield line


def _rate_limit_wait(requested: float, remaining: float, headroom: float) -> float:
    """Never reserve all that is left for re-send room, or every wait collapses to zero."""
    headroom = min(headroom, remaining / 2)
    return max(0.0, min(requested, _MAX_RATE_LIMIT_WAIT_SECONDS, remaining - headroom))


def _local_model_ready() -> bool:
    """Mirrors openai_chat_completions' pre-400 checks; fails open if neither backend can be probed."""
    probed = False
    try:
        from routes.inference import get_llama_cpp_backend
        if getattr(get_llama_cpp_backend(), "is_loaded", False):
            return True
        probed = True
    except Exception:
        logger.debug("research.model_probe_llama_failed", exc_info = True)
    try:
        # No orchestrator yet means nothing is loaded, not a failed probe.
        if getattr(_peek_inference_backend(), "active_model_name", None):
            return True
        probed = True
    except Exception:
        logger.debug("research.model_probe_failed", exc_info = True)
    return not probed


def _fit_source_catalog(catalog: str, max_chars: int) -> str:
    """Drops whole entries from the tail, so every kept URL stays citable."""
    if max_chars <= 0 or len(catalog) <= max_chars:
        return catalog if max_chars > 0 else ""
    kept: list[str] = []
    used = 0
    for entry in catalog.split("\n\n") if "\n\n" in catalog else catalog.splitlines(True):
        used += len(entry)
        if used > max_chars:
            break
        kept.append(entry)
    return ("".join(kept) if not kept or kept[0].endswith("\n") else "\n\n".join(kept)).rstrip()


def _fit_synthesis_catalogs(
    web_entries: list[str], document_entries: list[str], max_chars: int
) -> tuple[str, str]:
    limits = _water_fill([len("\n".join(web_entries)), len("\n".join(document_entries))], max_chars)
    fitted = []
    for entries, limit in zip((web_entries, document_entries), limits):
        kept, used = [], -1
        for entry in entries:
            used += len(entry) + 1
            if used > limit:
                break
            kept.append(entry)
        fitted.append("\n".join(kept))
    return fitted[0], fitted[1]


def _fit_decision_inputs(
    question: str, plan: dict, system_chars: int, total_budget: int | None
) -> tuple[str, str]:
    full_plan = json.dumps(plan, ensure_ascii = False)
    if total_budget is None:
        minimum_question_chars = min(len(question), _MIN_QUESTION_CHARS)
        research_reserve = 0
        plan_budget = len(full_plan)
    else:
        input_budget = max(0, total_budget - system_chars)
        if input_budget < len("{}"):
            raise ValueError("Loaded model context is too small for a research decision")
        minimum_question_chars = min(
            len(question),
            _MIN_QUESTION_CHARS,
            max(0, input_budget - len("{}")),
        )
        research_reserve = min(
            _MIN_SYNTHESIS_EVIDENCE_CHARS,
            max(0, input_budget - minimum_question_chars - len("{}")),
        )
        plan_budget = max(0, input_budget - minimum_question_chars - research_reserve)
    if len(full_plan) <= plan_budget:
        fitted_plan = full_plan
    else:
        fitted_plan = "{}"
        steps = plan.get("steps") if isinstance(plan.get("steps"), list) else []
        for count in range(len(steps) + 1):
            candidate = json.dumps(
                {"title": plan.get("title") or "Research plan", "steps": steps[:count]},
                ensure_ascii = False,
            )
            if len(candidate) > plan_budget:
                break
            fitted_plan = candidate
    question_budget = _trimmable_budget(
        total_budget,
        system_chars + len(fitted_plan) + research_reserve,
        _MAX_SYNTHESIS_EVIDENCE_CHARS,
    )
    return question[:question_budget], fitted_plan


@asynccontextmanager
async def _wall_clock_timeout(seconds: float | None) -> AsyncIterator[None]:
    if seconds is None:
        yield
        return
    timeout = getattr(asyncio, "timeout", None)
    if timeout is not None:
        async with timeout(seconds):
            yield
        return

    task = asyncio.current_task()
    if task is None:
        yield
        return
    expired = False

    def cancel() -> None:
        nonlocal expired
        expired = True
        task.cancel(_WALL_CLOCK_TIMEOUT_CANCEL_MESSAGE)

    handle = asyncio.get_running_loop().call_later(seconds, cancel)
    try:
        yield
    except asyncio.CancelledError as exc:
        if expired and exc.args == (_WALL_CLOCK_TIMEOUT_CANCEL_MESSAGE,):
            raise asyncio.TimeoutError from exc
        raise
    finally:
        handle.cancel()


async def _published_context_length(run: dict) -> int | None:
    inference = _run_inference_request(run)
    provider_type = inference.get("providerType")
    if not provider_type or provider_type in _SERVED_WINDOW_PROVIDERS:
        return None
    if provider_type == "openrouter":
        # Its default route can be narrower than the catalog.
        try:
            client = await _guarded_connection_client(run)
            if client is not None and (
                listed := await client.catalog_context_window(inference["externalModel"])
            ):
                return listed
        except Exception:
            logger.debug("research.listed_window_probe_failed", exc_info = True)
    from routes.providers import cached_catalog_model_context

    return cached_catalog_model_context(provider_type, inference["externalModel"])


def _prompt_char_budget(
    reserve_tokens: int,
    inference: dict[str, Any] | None = None,
    published: int | None = None,
) -> int | None:
    """The output reserve is capped at half the window so it cannot empty the prompt budget."""
    ctx = _loaded_context_length(inference) or published
    if not ctx:
        return None
    reserve = min(reserve_tokens, max(1, ctx // 2))
    return int(max(0, ctx - reserve) * _SYNTHESIS_EVIDENCE_CHARS_PER_TOKEN)


def _phase_system_prompt(base: str, run: dict) -> str:
    config = run["config"]
    instructions = str(config.get("instructions") or "")
    total = _prompt_char_budget(_SYNTHESIS_CONTEXT_RESERVE_TOKENS, _run_inference_request(run))
    whole = _trimmable_budget(
        total,
        len(base) + _MIN_QUESTION_CHARS + _MIN_SYNTHESIS_EVIDENCE_CHARS,
        _MAX_WHOLE_INSTRUCTIONS_CHARS,
    )
    room = whole if total is None else max(0, total - len(base)) // 2
    if len(instructions) > max(whole, room):
        start, end = instructions[: room // 2], instructions[len(instructions) - room // 2 :]
        config = {**config, "instructions": f"{start}\n[Instructions truncated]\n{end}"}
    return _system_prompt_with_instructions(base, config)


def _trimmable_budget(total: int | None, fixed_chars: int, hard_cap: int) -> int:
    """No floor, since a short report beats a failure."""
    if total is None:
        return hard_cap
    return max(0, min(hard_cap, total - fixed_chars))


def _synthesis_evidence_budget(
    fixed_chars: int = 0, inference: dict[str, Any] | None = None
) -> int:
    return _trimmable_budget(
        _prompt_char_budget(_SYNTHESIS_CONTEXT_RESERVE_TOKENS, inference),
        fixed_chars,
        _MAX_SYNTHESIS_EVIDENCE_CHARS,
    )


def _water_fill(lengths: list[int], available: int) -> list[int]:
    limits = [0] * len(lengths)
    for position, index in enumerate(sorted(range(len(lengths)), key = lambda i: lengths[i])):
        limits[index] = min(lengths[index], available // (len(lengths) - position))
        available -= limits[index]
    return limits


def _truncate_evidence(text: str, limit: int) -> str:
    suffix = "\n[Evidence truncated]"
    if len(text) <= limit:
        return text
    if limit <= len(suffix):
        return text[:limit]
    return text[: limit - len(suffix)].rstrip() + suffix


def _newest_evidence(text: str, limit: int) -> str:
    prefix = "[Earlier evidence truncated]\n"
    if len(text) <= limit:
        return text
    return prefix + text[len(prefix) - limit :] if limit > len(prefix) else ""


class _Evidence(str):
    full_notes: frozenset[int] = frozenset()
    complete: frozenset[tuple[str, str]] = frozenset()
    included: frozenset[tuple[str, str]] = frozenset()


def _passage_id(hit: dict) -> tuple[str, str]:
    return str(hit.get("documentId") or ""), str(hit.get("chunkId") or hit.get("snippet"))


def _best_passages(searches: list[list[dict]], limit: int) -> _Evidence:
    text = "### Passages found, best matches first\nKnowledge base:\n"
    seen: set[tuple[str, str]] = set()
    complete, included = set(), set()
    ranges = {}

    def uncovered(source):
        snippet = source.get("snippet") or ""
        start, end = source.get("start"), source.get("end")
        page = source.get("sourcePage")
        if (
            not source.get("documentId")
            or not all(type(v) is int for v in (page, start, end))
            or start < 0
            or end - start != len(snippet)
            or source.get("text")
        ):
            return source, None
        key = source["documentId"], page
        left, right = start, end
        for a, b, text in ranges.get(key, ()):
            lo, hi = max(a, left), min(b, right)
            if lo >= hi or text[lo - a : hi - a] != snippet[lo - start : hi - start]:
                continue
            if left == lo:
                left = hi
            elif right == hi:
                right = lo
        return {**source, "snippet": snippet[left - start : right - start]}, (
            key,
            start,
            end,
            snippet,
        )

    # Scores only compare within one search, so each search's best hit goes in before any second.
    for hits in zip_longest(*searches):
        found = {_passage_id(hit): hit for hit in filter(None, hits)}
        fresh = [key for key in found if key not in seen]
        seen.update(found)
        for index, key in enumerate(fresh):
            room = max(0, limit - len(text) - 2 * (len(fresh) - index))
            if not room:
                break
            source, interval = uncovered(found[key])
            if interval and not source["snippet"].strip():
                complete.add(key)
                continue
            passage = _passages_text([source])
            costs = [len(passage), *(len(_passages_text([found[k]])) for k in fresh[index + 1 :])]
            most = _water_fill(costs, room)[0]
            header = _passages_text([{**source, "text": "", "snippet": ""}])
            if most < len(passage) and most <= len(header) + len("\n[Evidence truncated]"):
                continue
            shown = _truncate_evidence(passage, most)
            if not shown[len(header) :].removesuffix("\n[Evidence truncated]").strip():
                continue
            included.add(key)
            text += shown + "\n\n"
            if most >= len(passage) and not passage.rstrip().endswith("[Evidence truncated]"):
                complete.add(key)
                if interval:
                    page_key, *record = interval
                    ranges.setdefault(page_key, []).append(record)
    result = _Evidence(text[: max(0, limit)].rstrip())
    result.complete = frozenset(complete)
    result.included = frozenset(included)
    return result


def _bounded_synthesis_evidence(
    notes: list[str | tuple[str, ...]],
    max_chars: int = _MAX_SYNTHESIS_EVIDENCE_CHARS,
    more_passages: int = 0,
) -> str:
    if not notes:
        return "(none)"
    if max_chars <= 0:
        return ""
    # Split evenly: a per-note floor lets early notes eat the budget and drop later steps.
    separator = "\n\n"
    available = max(0, max_chars - len(separator) * (len(notes) - 1))
    # A (heading, *parts) note pays its heading once and splits the rest across parts.
    texts = [
        note if isinstance(note, str) else f"{note[0]}\n" + separator.join(note[1:])
        for note in notes
    ]
    limits = _water_fill([len(text) for text in texts], available)
    bounded, searches, passage_room = [], [], more_passages
    for note, text, limit in zip(notes, texts, limits):
        parts = [] if isinstance(note, str) else list(note[1:])
        room = limit - len(text) + sum(map(len, parts))
        if not parts or room <= 0:
            bounded.append(_truncate_evidence(text, limit))
            continue
        part_limits = _water_fill([len(part) for part in parts], room)
        cut = [_truncate_evidence(part, most) for part, most in zip(parts, part_limits)]
        sources = getattr(parts[-1], "sources", ())
        if passages := [source for source in sources if source.get("kind") != "mcp"]:
            apps = _mcp_evidence([source for source in sources if source.get("kind") == "mcp"])
            room = len(separator) + len(cut.pop())
            if apps:
                kept = _water_fill([len(parts[-1]) - len(apps), len(apps)], room)[1]
                cut.append(_truncate_evidence(apps.lstrip(), kept))
                room -= kept
            passage_room += room
            searches.append(passages)
        bounded.append(f"{note[0]}\n" + separator.join(cut))
    if not searches:
        result = _Evidence(separator.join(bounded)[:max_chars])
        result.full_notes = frozenset(
            i for i, (text, size) in enumerate(zip(texts, limits)) if len(text) <= size
        )
        return result
    remaining = max_chars + more_passages - len(separator.join(bounded)) - len(separator)
    passages = _best_passages(searches, min(remaining, passage_room - len(separator)))
    bounded.append(passages)
    result = _Evidence(separator.join(bounded)[: max_chars + more_passages])
    result.complete = passages.complete
    result.included = passages.included
    return result


def _prompt_cost(text: str) -> int:
    text = _ENCODED_RUN.sub(lambda run: "0" * len(run[0]), text)
    return 3 * len(text) - 2 * sum(map(text.count, _SPARSE_CHARS))


def _document_cost(text, inference):
    tokens = _local_prompt_tokens([{"role": "user", "content": text}], inference)
    if tokens:
        return math.ceil(tokens * _SYNTHESIS_EVIDENCE_CHARS_PER_TOKEN)
    return _prompt_cost(text)


def _fit_attachments(
    attachments: list[str] | list[tuple[str, ...]],
    room: int,
    floor: int,
    passage_room: float = math.inf,
) -> str:
    limit = max(room, floor)
    while True:
        fitted = _bounded_synthesis_evidence(attachments, limit)
        if limit <= floor or (cost := _prompt_cost(fitted)) <= room:
            break
        limit = max(floor, len(fitted) * room * 99 // (cost * 100))
    if not any(isinstance(note, tuple) and isinstance(note[-1], _Passages) for note in attachments):
        return fitted
    most = room if room > floor else passage_room
    if most <= 0:
        return fitted
    high = _MORE_PASSAGES_CHARS
    if room <= floor:
        high = min(high, floor - len(fitted))
    low, more = 0, high
    while low < high:
        candidate = _bounded_synthesis_evidence(attachments, limit, more)
        if _prompt_cost(candidate) <= most:
            fitted = candidate
            low = more
        else:
            high = more - 1
        more = (low + high + 1) // 2
    return fitted


def _fit_synthesis_context(
    notes: list[str | tuple[str, ...]],
    prioritized_payloads: list[dict[str, Any]],
    fixed_chars: int = 0,
    inference: dict[str, Any] | None = None,
    room: int = 0,
    fixed_cost: int = 0,
    expand: bool = True,
) -> tuple[str, list[str]]:
    """Shares the budget by priority; an oversized JSON block becomes {}, keeping JSON valid."""
    total_budget = _synthesis_evidence_budget(fixed_chars, inference)
    placeholder = "{}"
    minimum_evidence = min(_MIN_SYNTHESIS_EVIDENCE_CHARS, total_budget)
    remaining_payload_budget = max(
        0,
        total_budget - minimum_evidence - len(placeholder) * len(prioritized_payloads),
    )
    serialized_payloads = []
    for payload in prioritized_payloads:
        candidate = json.dumps(payload, ensure_ascii = False) if payload else placeholder
        extra_chars = max(0, len(candidate) - len(placeholder))
        if extra_chars <= remaining_payload_budget:
            serialized_payloads.append(candidate)
            remaining_payload_budget -= extra_chars
        else:
            serialized_payloads.append(placeholder)
    payload_chars = sum(map(len, serialized_payloads))
    payload_cost = sum(map(_prompt_cost, serialized_payloads))
    evidence_budget = max(0, total_budget - payload_chars)
    room -= payload_cost
    # Prose costs fewer tokens than estimated: the reserve counts half, the rest two thirds.
    window = _prompt_char_budget(_SYNTHESIS_CONTEXT_RESERVE_TOKENS // 2, inference)
    beside = max(fixed_chars + payload_chars, (fixed_cost + payload_cost) * 2 // 3)
    passage_room = (math.inf if window is None else window - beside) if expand else 0
    return _fit_attachments(notes, room, evidence_budget, passage_room), serialized_payloads


def _with_pictures(
    messages: list[dict],
    pictures: list[dict],
    notes: list[str | tuple[str, ...]],
    evidence: str,
    window: int | None,
    render,
) -> tuple[list[dict], str]:
    system, prompt = messages
    fixed = len(system["content"])
    # The steps saw no picture, and a small model believes their notes that it is missing.
    words = render(evidence, pictured = True)
    room = math.inf
    if window is not None:
        room = max(window, fixed + len(prompt["content"])) - fixed - len(words) + len(evidence)
    shown: list[dict] = []
    used = 0
    for picture in reversed(pictures):
        cost = used + int(_picture_tokens(picture) * _SYNTHESIS_EVIDENCE_CHARS_PER_TOKEN)
        if cost > (room / 2 if shown else room - min(len(evidence), _MIN_SYNTHESIS_EVIDENCE_CHARS)):
            break
        shown.insert(0, picture)
        used = cost
    if not shown:
        return messages, evidence
    if room - used < len(evidence):
        shorter = _bounded_synthesis_evidence(notes, room - used)
        evidence = shorter
        words = render(shorter, pictured = True)
    # Gemma 4 can miss a picture that comes after the text.
    return [system, {**prompt, "content": [*shown, {"type": "text", "text": words}]}], evidence


def _page_part(
    result: str,
    start: int = 0,
    limit: int | None = None,
) -> tuple[str, int, int]:
    more = _PAGE_READ_ON_RE.search(result)
    page = result[: more.start()] if more else result
    total = int(more.group(1)) if more else start + len(page)
    page = page[:limit]
    return page, start + len(page), total


def _mark_page_read(unread: dict[str, tuple[int, int]], url: str, read_to: int, total: int) -> None:
    read = max(unread.get(url, (0, total))[0], read_to)
    if read < total:
        unread[url] = (read, total)
    else:
        unread.pop(url, None)


def _add_page_note(
    notes: list[str | tuple[str, ...]],
    page_notes: dict[str, int],
    url: str,
    heading: str,
    web_part: str,
) -> None:
    """All parts of a page go in one note, so a long page takes one share of the evidence."""
    if url in page_notes:
        notes[page_notes[url]] += (f"{heading}\n{web_part}",)
    else:
        page_notes[url] = len(notes)
        notes.append((heading, web_part))


def _merge_scraped_evidence(raw_result: str, scraped_section: str) -> str:
    """Appends rather than replaces: replacing snippets lost answers to distractors."""
    raw = (raw_result or "").strip()
    scraped = (scraped_section or "").strip()
    if not scraped:
        return raw_result
    if not raw:
        return scraped_section
    return f"{raw}\n\nAdditional detail retrieved from the pages above:\n{scraped}"


def _cataloged_web_evidence(result: str, catalog_urls: set[str], website_policy: Any) -> str:
    parts = result.split("\n\n---\n\n")
    kept = [
        part
        for part in parts
        if (block := _URL_BLOCK.search(part)) is None
        or (url := block.group("url").strip()) in catalog_urls
        or not check_url_access(url, website_policy)[0]
    ]
    left_out = len(parts) - len(kept)
    note = (
        f"\n\n{left_out} result{' was' if left_out == 1 else 's were'} left out "
        "because the source list is full."
        if left_out
        else ""
    )
    return "\n\n---\n\n".join(kept) + note


def _split_rag_result(result: str) -> tuple[str, list[dict[str, Any]]]:
    if RAG_SOURCES_SENTINEL not in result:
        return result, []
    text, raw_sources = result.split(RAG_SOURCES_SENTINEL, 1)
    try:
        candidates = json.loads(raw_sources)
    except (TypeError, ValueError, json.JSONDecodeError):
        return text.rstrip(), []
    if not isinstance(candidates, list):
        return text.rstrip(), []
    sources = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        sources.append(
            {
                "kind": "knowledge_base",
                "chunkId": candidate.get("chunkId"),
                "documentId": candidate.get("documentId"),
                "filename": str(candidate.get("filename") or "Document")[:500],
                "page": candidate.get("page"),
                "sourcePage": candidate.get("sourcePage"),
                "start": candidate.get("start"),
                "end": candidate.get("end"),
                "score": candidate.get("score"),
                "snippet": _truncate_evidence(str(candidate.get("text") or ""), _MAX_PASSAGE_CHARS),
            }
        )
    return text.rstrip(), sources


def _passages_text(sources: list[dict]) -> str:
    return "\n\n".join(
        f"Document: {source.get('filename') or 'Document'}"
        f"{', page ' + str(source.get('page')) if source.get('page') is not None else ''}\n"
        f"{source.get('text') or source.get('snippet') or ''}"
        for source in sources
    )


def _unlisted_citations(sources: list[dict], catalog: str) -> str:
    citations = dict.fromkeys(map(_document_source_citation, sources))
    return "\n".join(citation for citation in citations if citation not in catalog)


def _fit_document(
    sources: list[dict], text: str, room: int, catalog: str
) -> tuple[str, list[dict]]:
    fitted, read = "", []
    for _ in range(2):
        fitted = _fit_attachments(
            [text], room - _prompt_cost(_unlisted_citations(read, catalog)), 0
        )
        remaining = len(fitted.removesuffix("\n[Evidence truncated]"))
        read = []
        for source in sources:
            remaining -= len(_passages_text([{**source, "text": ""}]))
            if remaining <= 0:
                break
            read.append({**source, "text": source["text"][:remaining]})
            remaining -= len(source["text"]) + 2
    return fitted, read


def _mcp_evidence(sources: list[dict]) -> str:
    if not sources:
        return ""
    share = 6000 // len(sources)
    text = "\n\n".join(
        f"{_document_source_citation(source)}\n"
        f"{_truncate_evidence(source.get('snippet') or '', share)}"
        for source in sources
    )
    return f"\n\nMCP tools:\n{text}"


class _Passages(str):
    sources: list[dict]


def _with_sources(text: str, sources: list[dict]) -> _Passages:
    part = _Passages(text)
    part.sources = sources
    return part


def _without_document(note: str | tuple[str, ...], doc_id: str) -> str | tuple[str, ...]:
    sources = getattr(note[-1], "sources", ())
    kept = [source for source in sources if source.get("documentId") != doc_id]
    if len(kept) == len(sources):
        return note
    passages = _passages_text([source for source in kept if source.get("kind") != "mcp"])
    apps = _mcp_evidence([source for source in kept if source.get("kind") == "mcp"])
    text = f"Knowledge base:\n{_truncate_evidence(passages, _MAX_SEARCH_PASSAGES_CHARS)}{apps}"
    return (*note[:-1], _with_sources(text, kept)) if kept else note[:-1]


def _question_url(question: str, match: re.Match) -> str:
    """GFM tail trim, plus the closing half of a *_~' run that opens the URL."""
    opener = question[: match.start()]
    scheme, rest = match.group(0).split(":", 1)
    url = f"{scheme.lower()}:{rest}"
    if opener.endswith("]("):
        depth = 0
        for index, char in enumerate(url):
            depth += (char == "(") - (char == ")")
            if depth < 0:
                return url[:index]
        return url
    if (opener[-1:], question[match.end() : match.end() + 1]) in _QUESTION_URL_PAIRS:
        return url
    closer = opener[len(opener.rstrip("*_~'")) :][::-1]
    while True:
        trimmed = _trim_url_tail(url)
        if closer and trimmed.endswith(closer):
            trimmed, closer = trimmed[: -len(closer)], ""
        if trimmed == url:
            return url
        url = trimmed


def _research_step_failed(
    web_result: str,
    rag_sources: list[dict],
    page_read: bool = False,
) -> bool:
    if rag_sources:
        return False
    return (
        (is_tool_error(web_result) and not page_read)
        or found_nothing(web_result)
        or is_unreadable_page(web_result)
    )


def _preferred_step_error(current: str, candidate: str) -> str:
    """Engine errors need retries and empty searches new queries, so preserve engine errors."""
    if not candidate:
        return current
    if is_tool_error(current) and not is_tool_error(candidate):
        return current
    return candidate


def _run_moved_on(fresh: dict | None, attempt: int) -> bool:
    """A stale terminal reply would stamp the question the user has since re-pointed the run to."""
    if not fresh:
        return True
    return int(fresh.get("retryCount") or 0) != attempt


def _cited_sources(run: dict) -> list[dict]:
    """Sources trimmed to the budget: past it, the model never saw them to cite."""
    max_sources = int(((run.get("config") or {}).get("budgets") or {}).get("maxSources") or 0)
    return list(run.get("sources") or [])[:max_sources]


# Above the 37s a busy-disk WAL commit has held the writer lock; under the 120-second lease.
_TERMINAL_WRITE_DEADLINE_SECONDS = 60.0
_TERMINAL_WRITE_RETRY_SECONDS = 1.0


def _as_literal_markdown(text: str) -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default = 0)
    fence = "`" * (longest + 1)
    # Content touching a backtick needs padding, which the renderer strips.
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _with_partly_read_note(
    report: str,
    sources: list[dict],
    unread: dict,
    *files: str,
    searched: Iterable[str] = (),
) -> str:
    links = [
        f"[{_citation_title(source, source['url'])}]({_escape_link_destination(source['url'])})"
        for source in sources
        if source["url"] in unread
    ]
    notes = [
        f"*{lead}, because of length: {', '.join(names)}*"
        for lead, names in (
            ("Read only in part", [*map(_as_literal_markdown, files), *links]),
            ("Only searched, not read in full", [*map(_as_literal_markdown, searched)]),
        )
        if names
    ]
    if not (report and notes):
        return report
    # A report cut off inside a code block would swallow the note.
    if fence := _closing_fence(report):
        report += f"\n{fence}"
    return "\n\n".join([report, *notes])


def _with_not_opened_note(report: str, sites: list[str]) -> str:
    if not (report and sites):
        return report
    if fence := _closing_fence(report):
        report += f"\n{fence}"
    names = ", ".join(map(_as_literal_markdown, dict.fromkeys(sites)))
    return f"{report}\n\n*Not opened, because of Settings > Security > Website access: {names}*"


def _report_under_notice(report: str, lead: str, notice: str) -> str:
    """The notice goes above, since a cut report can end in an unterminated fence."""
    return f"> **{lead}** {notice}\n\n{report.lstrip()}"


class _ReportDraft(NamedTuple):
    """whole: the provider said the model stopped itself, possible even on an interrupted stream."""

    text: str
    whole: bool
    reason: str = ""


def _report_usage(run: dict, usage: dict[str, Any] | None) -> dict[str, Any] | None:
    if not usage:
        return None
    inference = _run_inference_request(run)
    provider_id = inference.get("providerId")
    saved = providers_db.get_provider(provider_id) if provider_id else None
    return {
        # Prefer the served id, as chat replies do: a request can name a route, a path or a quant.
        "modelId": usage.get("model") or inference.get("externalModel") or inference.get("model"),
        "promptTokens": usage.get("prompt_tokens"),
        "completionTokens": usage.get("completion_tokens"),
        "totalTokens": usage.get("total_tokens"),
        "cachedTokens": usage.get("cached_tokens"),
        "cacheWriteTokens": cache_writes(usage),
        "cacheWriteHourTokens": hour_cache_writes(usage),
        "speed": usage.get("speed"),
        "costNanoUsd": reported_cost(usage),
        "providerId": provider_id,
        "providerName": (saved or {}).get("display_name"),
        "providerType": inference.get("providerType"),
    }


def _count_undelivered(run: dict, usage: dict[str, Any] | None) -> None:
    """The report keeps the usage of one call only."""
    if spent := _report_usage(run, usage):
        cached = {"cached_tokens": usage.get("cached_tokens")}
        note_app_usage(
            "research",
            spent["modelId"],
            {**usage, "prompt_tokens_details": cached},
            spent["providerId"],
        )


def _update_assistant(
    run: dict,
    text: str,
    status: str,
    sources: list[dict] | None = None,
    reasoning: str = "",
    completion_worker_id: str | None = None,
) -> None:
    if account_is_retired():
        return
    message_id = db.discover_and_bind_assistant_message(run["id"])
    if not message_id:
        if status not in db.TERMINAL_STATUSES:
            return
        message_id, _created = db.create_and_bind_terminal_fallback(
            run["id"],
            text = text,
            status = status,
            sources = sources,
            completion_worker_id = completion_worker_id,
            expected_attempt = int(run.get("retryCount") or 0),
        )
        if not message_id:
            return
    existing = get_chat_message(run["threadId"], message_id) or {}
    content = existing.get("content") if isinstance(existing.get("content"), list) else []
    # Replace only this worker's text and source parts (reasoning only if given); retain artifacts and other parts.
    replaced_types = {"text", "source"}
    if reasoning:
        replaced_types.add("reasoning")
    retained = [
        part
        for part in content
        if not isinstance(part, dict)
        or part.get("type") not in replaced_types
        or part.get("researchRunId") not in (None, run["id"])
    ]
    if reasoning:
        retained.append({"type": "reasoning", "text": reasoning, "researchRunId": run["id"]})
    retained.append({"type": "text", "text": text, "researchRunId": run["id"]})
    for source in sources or []:
        retained.append(
            {
                "type": "source",
                "sourceType": "url",
                "id": source["url"],
                "url": source["url"],
                "title": source.get("title") or source["url"],
                "metadata": {"description": source.get("snippet") or ""},
                "researchRunId": run["id"],
            }
        )
    metadata = dict(existing.get("metadata") or {})
    metadata.update(
        {
            "researchRunId": run["id"],
            "researchStatus": status,
            "researchPlanRevision": run.get("planRevision", 0),
            "serverManaged": True,
        }
    )
    upsert_chat_message(
        {
            "id": message_id,
            "threadId": run["threadId"],
            "parentId": existing.get("parentId") or run["userMessageId"],
            "role": "assistant",
            "content": retained,
            "attachments": existing.get("attachments"),
            "metadata": metadata,
            "createdAt": existing.get("createdAt") or db.now_ms(),
        },
        allow_research_update = True,
        expected_research_run_id = run["id"],
        expected_research_attempt = int(run.get("retryCount") or 0),
    )


_supervisors = weakref.WeakSet()


class ResearchSupervisor:
    def __init__(
        self,
        app: Any,
        poll_seconds: float = 5.0,
    ) -> None:
        _supervisors.add(self)
        self.job_account = None
        self.app = app
        self.poll_seconds = poll_seconds
        self._wake: asyncio.Event | None = None
        self._wake_loop: asyncio.AbstractEventLoop | None = None
        self.worker_id = uuid.uuid4().hex
        self._stopping = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._cancel_events: dict[str, threading.Event] = {}
        self._lost_leases: set[str] = set()
        # Kept in memory because every write that would store a draft can itself fail.
        self._report_drafts: dict[str, _ReportDraft] = {}
        self._last_claim_account: str | None = None

    def start(self) -> None:
        for account in job_accounts():
            run_as(account, db.recover_expired)
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name = "research-supervisor")

    async def stop(self) -> None:
        self._stopping.set()
        try:
            if self._task is not None:
                for cancel_event in self._cancel_events.values():
                    cancel_event.set()
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
        finally:
            for account in job_accounts():
                await asyncio.to_thread(run_as, account, db.release_worker_leases, self.worker_id)

    def wake(self) -> None:
        if self._wake_loop is not None:
            with contextlib.suppress(RuntimeError):
                self._wake_loop.call_soon_threadsafe(self._wake.set)

    async def _wait_for_wake(self, seconds: float) -> None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._wake.wait(), timeout = seconds)

    def cancel(self, run_id: str) -> None:
        self._cancel_events.setdefault(account_key(run_id), threading.Event()).set()
        self.wake()

    def _cancel_event(self, run_id: str) -> threading.Event:
        return self._cancel_events.setdefault(account_key(run_id), threading.Event())

    async def _check_active(self, run_id: str) -> None:
        if account_is_retired():
            raise RunCancelled()
        if account_key(run_id) in self._lost_leases:
            raise LeaseLost()
        cancelled, owns_lease = await asyncio.gather(
            asyncio.to_thread(db.is_cancel_requested, run_id),
            asyncio.to_thread(db.owns_lease, run_id, self.worker_id),
        )
        if cancelled:
            self.cancel(run_id)
            raise RunCancelled()
        if not owns_lease:
            raise LeaseLost()
        if self._cancel_event(run_id).is_set():
            raise RunCancelled()

    async def _while_active(self, run_id: str, count: Callable, *args: Any, **kwargs: Any) -> Any:
        """A blocking count in a thread; Stop ends the wait, not the count."""
        cancel = self._cancel_event(run_id)
        counting = asyncio.create_task(asyncio.to_thread(count, *args, **kwargs))
        try:
            while not counting.done():
                await asyncio.wait({counting}, timeout = 0.2)
                if cancel.is_set():
                    raise RunCancelled()
                if not counting.done():
                    await self._check_active(run_id)
            return counting.result()
        finally:
            if not counting.done():
                counting.cancel()

    async def _auto_scrape_sources(
        self,
        run: dict,
        question: str,
        step_sources: list[dict],
        fetched_urls: set[str],
        *,
        limit: int,
        tool_timeout: int,
        website_policy: dict | None,
        unread: dict[str, tuple[int, int]] | None = None,
        agreed_site: Callable[[list[str], str], bool] | None = None,
        not_opened: list[str] | None = None,
        opened: list[str] | None = None,
    ) -> tuple[str, list[str]]:
        cap = max(0, min(limit, _AUTO_SCRAPE_TOP_K))
        if cap <= 0:
            return "", []
        targets = []
        for source in step_sources:
            url = str(source.get("url") or "")
            if url and url not in fetched_urls:
                targets.append(source)
            if len(targets) >= cap:
                break
        if not targets:
            return "", []
        cancel_event = self._cancel_event(run["id"])
        page_outs: list[dict] = [{} for _ in targets]
        refusals: list[list[str]] = [[] for _ in targets]
        results = await asyncio.gather(
            *(
                asyncio.to_thread(
                    execute_tool,
                    "web_search",
                    {"url": source["url"]},
                    cancel_event = cancel_event,
                    timeout = tool_timeout,
                    website_policy = website_policy,
                    page_out = page_out,
                    agreed_site = agreed_site and partial(agreed_site, refused),
                )
                for source, page_out, refused in zip(targets, page_outs, refusals)
            ),
            return_exceptions = True,
        )
        pages = []
        fetched = []
        partly_read = {}
        for source, result, page_out, refused in zip(targets, results, page_outs, refusals):
            if isinstance(result, BaseException) or not isinstance(result, str):
                continue
            if opened is not None and page_out.get("read") and page_out.get("host"):
                opened.append(page_out["host"])
            body = strip_result_for_model(result, "web_search")
            if is_tool_error(body) and not page_out.get("read"):
                if not_opened is not None:
                    not_opened.extend(refused)
                continue
            body, read_to, total = _page_part(body)
            body = _clean_scraped_text(body)
            if not body:
                continue
            fetched.append(source["url"])
            if read_to < total:
                partly_read[source["url"]] = (read_to, total)
            pages.append(
                {
                    "text": body,
                    "title": source.get("title") or source["url"],
                    "url": source["url"],
                }
            )
        if not pages:
            return "", []
        from core.rag import web_rank

        section, _sources = await asyncio.to_thread(
            web_rank.retrieve_web_chunks,
            pages,
            question,
            top_n = _WEB_RAG_TOP_N,
            min_score = _WEB_RAG_MIN_SCORE,
            char_budget = _AUTO_SCRAPE_TOTAL_CHARS,
        )
        if not section:
            return "", []
        if unread is not None:
            unread.update(partly_read)
        labels = "".join(
            _PAGE_PART_LABEL.format(0, read_to, total, url) + "\n"
            for url, (read_to, total) in partly_read.items()
        )
        return (
            f"Relevant passages retrieved from the top results (already read):\n{labels}\n{section}",
            fetched,
        )

    async def _search_mcp_tools(
        self, run: dict, tools: list[dict], query: str, position: int, tool_timeout: int
    ) -> list[dict]:
        labels = {
            tool["name"]: _mcp_source_label({"filename": f"{tool['serverName']} · {tool['tool']}"})
            for tool in tools
        }
        label_values = list(labels.values())
        labels = {
            name: f"{label} ({name})" if label_values.count(label) > 1 else label
            for name, label in labels.items()
        }
        cancel_event = self._cancel_event(run["id"])
        session_id, allowed_servers = await asyncio.to_thread(mcp_thread_scope, run["threadId"])
        calls = [
            (tool, {tool["argument"]: query})
            for tool in tools
            if (allowed_servers is None or tool["serverId"] in allowed_servers)
            and not is_high_risk_tool_call(tool["name"], {tool["argument"]: query})
        ]
        results = await asyncio.gather(
            *(
                asyncio.to_thread(
                    execute_mcp_tool,
                    tool["name"],
                    arguments,
                    cancel_event = cancel_event,
                    timeout = tool_timeout,
                    session_id = session_id,
                )
                for tool, arguments in calls
            ),
            return_exceptions = True,
        )
        found = []
        for (tool, _arguments), result in zip(calls, results):
            text = (
                strip_result_for_model(result, tool["name"]).strip()
                if isinstance(result, str)
                else ""
            )
            if not text or is_tool_error(text):
                logger.warning(
                    "research.mcp_search_failed run_id=%s tool=%s error=%s",
                    run["id"],
                    tool["name"],
                    (text or str(result))[:200],
                )
                continue
            found.append(
                {
                    "kind": "mcp",
                    "chunkId": f"{tool['name']}:{position}",
                    "documentId": tool["name"],
                    "filename": labels[tool["name"]],
                    "page": None,
                    "score": None,
                    "snippet": _truncate_evidence(text, 4000),
                }
            )
        return found

    async def _check_worker_write(self, run_id: str, written: bool) -> None:
        if written:
            return
        await self._check_active(run_id)
        raise LeaseLost()

    def _salvage_report(self, run_id: str, notice: str) -> str:
        draft = self._report_drafts.get(account_key(run_id))
        if draft is None or not draft.text:
            return ""
        if draft.whole:
            return _report_under_notice(draft.text, "Report complete.", notice)
        reason = f"{draft.reason}. {notice}" if draft.reason else notice
        return _report_under_notice(draft.text, "Incomplete report.", reason)

    async def _finish_terminal(
        self,
        run_id: str,
        status: str,
        error: str | None,
        report: str,
        report_usage: dict[str, Any] | None = None,
    ) -> str | None:
        """Raises rather than overwrite an expired lease."""
        deadline = time.monotonic() + _TERMINAL_WRITE_DEADLINE_SECONDS
        while True:
            try:
                return await asyncio.to_thread(
                    db.finish,
                    run_id,
                    self.worker_id,
                    status,
                    error,
                    {"report": report} if report else None,
                    report_usage = report_usage,
                )
            except sqlite3.OperationalError as exc:
                if not is_sqlite_busy_error(exc) or time.monotonic() >= deadline:
                    raise
                logger.warning("research.terminal_write_busy run_id=%s: %s", run_id, exc)
                await asyncio.sleep(_TERMINAL_WRITE_RETRY_SECONDS)

    async def _finish_after_lease_loss(self, run_id: str) -> str | None:
        while True:
            try:
                return await asyncio.to_thread(
                    db.finish,
                    run_id,
                    self.worker_id,
                    "failed",
                    "Worker lease expired",
                    None,
                    True,
                )
            except sqlite3.OperationalError:
                logger.warning(
                    "research.lease_loss_finish_retry run_id=%s",
                    run_id,
                    exc_info = True,
                )
                await asyncio.sleep(1)

    def note_server_address(self, server: Any) -> None:
        state = self.app.state
        published = getattr(state, "server_request_host", None)
        if not (isinstance(published, str) and published):
            host = scope_request_host(server)
            if host is not None:
                state.research_request_host = prefer_loopback(
                    getattr(state, "research_request_host", None),
                    host,
                )
        if isinstance(getattr(state, "server_port", None), int):
            return
        if (
            isinstance(server, tuple)
            and len(server) >= 2
            and isinstance(server[1], int)
            and server[1] > 0
        ):
            state.research_request_port = server[1]

    def note_request_address(self, request: Any) -> None:
        self.note_server_address(getattr(request, "scope", {}).get("server"))

    async def _loop(self) -> None:
        self._wake = asyncio.Event()
        self._wake_loop = asyncio.get_running_loop()
        while not self._stopping.is_set():
            # Cleared before looking, so a wake during this pass is not lost.
            self._wake.clear()
            try:
                if self._server_port() is None:
                    await self._wait_for_wake(min(self.poll_seconds, 0.5))
                    continue
                account, run = await asyncio.to_thread(self._claim_account_run)
                if run is None:
                    await self._wait_for_wake(self.poll_seconds)
                    continue
                self.job_account = account
                try:
                    await arun_as(account, self._process(run))
                finally:
                    self.job_account = None
            except asyncio.CancelledError:
                raise
            except sqlite3.OperationalError as exc:
                # Never re-raise: it would stop the supervisor for the life of the process.
                if is_sqlite_busy_error(exc):
                    logger.warning("research.supervisor_db_busy: %s", exc)
                else:
                    logger.exception("research.supervisor_iteration_failed")
                await asyncio.sleep(1)
            except Exception:
                logger.exception("research.supervisor_iteration_failed")
                await asyncio.sleep(1)

    def _claim_account_run(self):
        accounts = job_accounts()
        start = 0
        for index, account in enumerate(accounts):
            if account.account_id == self._last_claim_account:
                start = index + 1
                break
        for offset in range(len(accounts)):
            account = accounts[(start + offset) % len(accounts)]
            try:
                run = run_as(account, db.claim_next, self.worker_id)
            except Exception:
                # Order is stable, so one corrupt database would shadow the accounts behind it.
                logger.exception("research.claim_failed_for_account")
                continue
            if run is not None:
                self._last_claim_account = account.account_id
                return account, run
        return None, None

    def _server_port(self) -> int | None:
        port = getattr(self.app.state, "server_port", None)
        if not isinstance(port, int) or port <= 0:
            port = getattr(self.app.state, "research_request_port", None)
        if not isinstance(port, int) or port <= 0:
            return None
        return port

    def _server_host(self) -> str:
        host = getattr(self.app.state, "server_request_host", None)
        if not isinstance(host, str) or not host:
            host = getattr(self.app.state, "research_request_host", None)
        if not isinstance(host, str) or not host:
            return LOOPBACK_FALLBACK_HOST
        return host

    def _endpoint(self) -> str:
        from utils.studio_tls import loopback_http_port

        loopback_port = loopback_http_port(self.app.state)
        if loopback_port is not None:
            return f"http://127.0.0.1:{loopback_port}/v1/chat/completions"
        port = self._server_port()
        if port is None:
            raise RuntimeError("Research is waiting for the Unsloth server port")
        return f"http://{dial_host(self._server_host())}:{port}/v1/chat/completions"

    async def _wait_for_local_model(
        self,
        run: dict,
        max_seconds: float | None = None,
    ) -> bool:
        from core.inference import model_slots

        loop = asyncio.get_running_loop()
        # Split the model budget across waits, or the outer wall clock fires first and buries the refusal.
        budget = _model_wait_budget(run)
        if max_seconds is not None:
            budget = min(budget, max_seconds)
        deadline = loop.time() + budget
        logger.info("research.waiting_for_local_model run_id=%s", run["id"])
        while loop.time() < deadline:
            await self._check_active(run["id"])
            await asyncio.sleep(_MODEL_WAIT_POLL_SECONDS)
            # Any loaded model ends the wait, even when routed to a kept-alongside one.
            if model_slots.in_slot(None, _local_model_ready):
                return True
        return False

    async def _wait_for_model_switch(self, run: dict, response: httpx.Response, waits: int) -> None:
        """Waits out the switch before re-sending, since a loaded model looks like success."""
        run_id = run["id"]
        step = _retry_after_seconds(response) or _MODEL_SWITCH_RETRY_SECONDS
        # Cap by the model budget, so the refusal surfaces rather than a wall-clock timeout.
        remaining = min(step * waits, _NAMED_MODEL_WAIT_SECONDS, _model_wait_budget(run))
        logger.info("research.waiting_for_model_switch run_id=%s seconds=%.0f", run_id, remaining)
        while remaining > 0:
            await self._check_active(run_id)
            await asyncio.sleep(min(_MODEL_WAIT_POLL_SECONDS, remaining))
            remaining -= _MODEL_WAIT_POLL_SECONDS
        await self._check_active(run_id)

    async def _wait_out_rate_limit(
        self, run: dict, requested: float, deadline: float, headroom: float
    ) -> None:
        remaining = deadline - asyncio.get_running_loop().time()
        await self._wait_out_retry_after(
            run["id"], _rate_limit_wait(requested, remaining, headroom)
        )

    async def _wait_out_retry_after(self, run_id: str, delay: float) -> None:
        """Sleeps in slices so a cancel or lost lease ends the run during the wait."""
        remaining = delay
        while remaining > 0:
            await self._check_active(run_id)
            await asyncio.sleep(min(_MODEL_WAIT_POLL_SECONDS, remaining))
            remaining -= _MODEL_WAIT_POLL_SECONDS

    @staticmethod
    def _absorb_late_task(run_id: str, what: str, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.warning(
                "research.%s_late_cleanup_failed run_id=%s", what, run_id, exc_info = error
            )

    def _absorb_when_done(self, run_id: str, task: asyncio.Task, what: str) -> None:
        if task.done():
            self._absorb_late_task(run_id, what, task)
            return
        task.add_done_callback(lambda finished: self._absorb_late_task(run_id, what, finished))

    async def _discard_task(self, run_id: str, task: asyncio.Task, what: str) -> None:
        """The wait is bounded, so a stuck task cannot hang."""
        task.cancel()
        try:
            await asyncio.wait({task}, timeout = _STREAM_CLEANUP_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            # Hand the task off before re-raising: it outlives this frame.
            self._absorb_when_done(run_id, task, what)
            raise
        if not task.done():
            logger.warning("research.%s_cleanup_timed_out run_id=%s", what, run_id)
            self._absorb_when_done(run_id, task, what)
            return
        try:
            task.result()
        except (asyncio.CancelledError, StopAsyncIteration):
            pass
        except Exception:
            logger.warning("research.%s_cleanup_failed run_id=%s", what, run_id, exc_info = True)

    async def _iter_stream_lines(
        self,
        run_id: str,
        response: httpx.Response,
        semantic_deadline: Callable[[], tuple[float, type[BaseException]] | None] | None = None,
    ) -> AsyncIterator[str]:
        iterator = aiter_sse_lines(response).__aiter__()

        def wait_timeout() -> float:
            if semantic_deadline is None:
                return 0.2
            deadline = semantic_deadline()
            if deadline is None:
                return 0.2
            at, expired = deadline
            remaining = at - asyncio.get_running_loop().time()
            if remaining > 0:
                return min(0.2, remaining)
            # Named by the caller, so a first-output deadline is never reported as a stall.
            raise expired()

        while True:
            if self._cancel_event(run_id).is_set():
                await self._check_active(run_id)
            timeout = wait_timeout()
            line_task = asyncio.create_task(anext(iterator))
            discarded = False
            try:
                while not line_task.done():
                    await asyncio.wait({line_task}, timeout = timeout)
                    if self._cancel_event(run_id).is_set():
                        # Set first: the finally must not spend the bound on it again.
                        discarded = True
                        await self._discard_task(run_id, line_task, "stream_iterator")
                        await self._check_active(run_id)
                    # Check done before recomputing the deadline, or expiry drops lines that arrived in the wait.
                    if line_task.done():
                        break
                    timeout = wait_timeout()
                try:
                    line = line_task.result()
                except StopAsyncIteration:
                    return
            finally:
                if not discarded and not line_task.done():
                    await self._discard_task(run_id, line_task, "stream_iterator")
            yield line

    async def _stream_completion(
        self,
        run: dict,
        messages: list[dict],
        *,
        json_mode: bool = False,
        plan_schema: bool = False,
        report_progress: bool = True,
        phase: str = "unknown",
        step_position: int | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
        preview_labels: bool = False,
        on_partial: Callable[[str, str, str | None], None] | None = None,
    ) -> tuple[str, str, str | None, dict[str, Any] | None]:
        config = run["config"]
        inference = config.get("inferenceRequest") or {}
        model = inference.get("model") or config.get("model") or ""
        local_marco = _uses_local_marco(run)
        marco_report = False
        if local_marco and phase in ("synthesis", "synthesis_recovery"):
            from routes.inference import get_llama_cpp_backend

            llama = get_llama_cpp_backend()
            marco_report = llama.is_loaded and is_marco_deepresearch(llama.model_identifier)
            if marco_report:
                messages = [
                    {
                        **messages[0],
                        "content": messages[0]["content"] + "\n" + _MARCO_REPORT_INSTRUCTION,
                    },
                    {
                        **messages[1],
                        "content": messages[1]["content"]
                        + "\n\nWrite the final cited Markdown report now.",
                    },
                    *messages[2:],
                ]
                enable_thinking = False
        call_id = uuid.uuid4().hex
        expires = (
            datetime.now(timezone.utc) + timedelta(seconds = _MODEL_CALL_KEY_LIFETIME_SECONDS)
        ).isoformat()
        key_minted = asyncio.get_running_loop().time()
        account = current_account()
        token, key = await asyncio.to_thread(
            auth_storage.create_api_key,
            username = run["ownerSubject"],
            # Load-bearing: the external-provider route scopes its credential exception to this name.
            name = auth_storage.DEEP_RESEARCH_WORKFLOW_KEY_NAME,
            expires_at = expires,
            internal = True,
            # Pinned to the claiming account: the username could name a recreated namesake.
            account_id = None if account.is_owner else account.account_id,
        )
        omit_sampling = inference.get("providerType") == "custom" and await asyncio.to_thread(
            _custom_responses_rejects_sampling, inference
        )
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            # Each hop needs its own Codex prompt-cache thread_id, not the shared fallback.
            "thread_id": f"research:{run['id']}",
            # Both opt-outs needed: --enable-tools overrides enable_tools; omitted enabled_tools means all built-ins.
            "tool_choice": "none",
            "enabled_tools": [],
        }
        if not omit_sampling:
            payload["temperature"] = inference.get("temperature", 0.2)
        if marco_report:
            payload["grammar"] = _MARCO_REPORT_GRAMMAR

        # _sanitize_config admits only enabled saved studio-tools-capable connections.
        if inference.get("providerType"):
            payload.update(
                {
                    "provider_id": inference["providerId"],
                    "provider_type": inference["providerType"],
                    "external_model": inference["externalModel"],
                }
            )
        if not omit_sampling and inference.get("topP") is not None:
            payload["top_p"] = inference["topP"]
        if inference.get("providerType") in (
            "deepseek",
            "huggingface",
            "qwen",
            "qwencloud",
            "mistral",
            "xai",
            "nvidia",
            "cohere",
            "vercel",
            "azure",
            "bedrock",
        ):
            # Strict upstreams reject unsupported reasoning fields; `is not True` also covers runs lacking the flags.
            if inference.get("supportsReasoning") is not True:
                enable_thinking = None
                inference = {
                    key: value
                    for key, value in inference.items()
                    if key not in ("enableThinking", "reasoningEffort")
                }
            elif enable_thinking is False and inference.get("supportsReasoningOff") is False:
                enable_thinking = None
        if enable_thinking is not None:
            payload["enable_thinking"] = enable_thinking
        elif inference.get("enableThinking") is not None:
            payload["enable_thinking"] = inference["enableThinking"]
        if enable_thinking is False:
            payload["reasoning_effort"] = "none"
        elif inference.get("reasoningEffort") is not None:
            payload["reasoning_effort"] = inference["reasoningEffort"]
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
            if plan_schema or (phase == "planning" and local_marco):
                payload["response_format"] = _planner_response_format(
                    int(config["budgets"]["maxSteps"])
                )
        report = ""
        reasoning = ""
        pending_report = ""
        pending_reasoning = ""
        pending_reasoning_offset = 0
        last_progress_flush = asyncio.get_running_loop().time()
        finish_reason: str | None = None
        usage: dict[str, Any] | None = None
        response_model = ""
        semantic_output_at: float | None = None
        first_output_deadline: float | None = None
        emitted_labels = 0

        async def flush_progress() -> None:
            nonlocal pending_report, pending_reasoning, pending_reasoning_offset
            nonlocal last_progress_flush
            if pending_reasoning:
                try:
                    seq = await asyncio.to_thread(
                        db.append_worker_event,
                        run["id"],
                        self.worker_id,
                        "reasoning.updated",
                        {
                            "reasoningDelta": pending_reasoning,
                            "reasoningOffset": pending_reasoning_offset,
                            "phase": phase,
                            "callId": call_id,
                            **(
                                {"stepPosition": step_position} if step_position is not None else {}
                            ),
                        },
                    )
                    if seq is None:
                        await self._check_active(run["id"])
                        raise LeaseLost()
                    pending_reasoning = ""
                except (LeaseLost, RunCancelled):
                    raise
                except Exception:
                    logger.warning(
                        "research.reasoning_flush_failed run_id=%s",
                        run["id"],
                        exc_info = True,
                    )
                    last_progress_flush = asyncio.get_running_loop().time()
                    return
            if report_progress and pending_report:
                try:
                    written = await asyncio.to_thread(
                        db.set_report_progress,
                        run["id"],
                        report,
                        pending_report,
                        self.worker_id,
                    )
                    if not written:
                        await self._check_active(run["id"])
                        raise LeaseLost()
                    pending_report = ""
                except (LeaseLost, RunCancelled):
                    raise
                except Exception:
                    logger.warning(
                        "research.report_flush_failed run_id=%s",
                        run["id"],
                        exc_info = True,
                    )
            last_progress_flush = asyncio.get_running_loop().time()

        try:
            await self._note_phase(run["id"], "phase.started", phase, call_id, step_position)
            model_timeout = float(config["budgets"]["modelTimeoutSeconds"])
            first_output_budget = _first_output_budget(config, _estimate_prompt_tokens(messages))
            # Unlimited drops only the wall clock; the gap bound must still clear the queue-notice heartbeat.
            admission_gap_budget = max(
                first_output_budget,
                _MODEL_OUTPUT_IDLE_TIMEOUT_SECONDS,
                llama_admission_config_from_env().keepalive_interval_s
                * _ADMISSION_HEARTBEAT_MISSES,
            )
            timeout = (
                httpx.Timeout(model_timeout)
                if model_timeout
                else httpx.Timeout(
                    first_output_budget,
                    # Looser than the guards above so a stall is named, not a bare HTTPX ReadTimeout.
                    read = admission_gap_budget + _STREAM_READ_TIMEOUT_MARGIN_SECONDS,
                )
            )
            loop = asyncio.get_running_loop()

            def semantic_deadline() -> tuple[float, type[BaseException]] | None:
                if semantic_output_at is None:
                    if first_output_deadline is None:
                        return None
                    return first_output_deadline, ModelFirstOutputTimeout
                return (
                    semantic_output_at + _MODEL_OUTPUT_IDLE_TIMEOUT_SECONDS,
                    ModelOutputIdleTimeout,
                )

            call_started = loop.time()
            # No backoff may outlast this call's wall clock or the re-send's API key.
            retry_deadline = key_minted + _MODEL_CALL_KEY_LIFETIME_SECONDS
            if model_timeout:
                retry_deadline = min(retry_deadline, call_started + model_timeout)
            async with (
                _wall_clock_timeout(model_timeout or None),
                httpx.AsyncClient(timeout = timeout, trust_env = False) as client,
            ):
                response: httpx.Response | None = None
                send_task: asyncio.Task | None = None
                send_discarded = False
                model_waits = 0
                attempt = 0
                try:
                    while True:
                        if (
                            max_tokens is not None
                            and inference.get("providerType")
                            and phase in ("synthesis", "synthesis_recovery")
                        ):
                            # Re-cap after queue or rate-limit waits, using the cap in force at send time.
                            max_tokens = min(
                                max_tokens,
                                await asyncio.to_thread(
                                    _synthesis_max_tokens, inference, model_timeout
                                ),
                            )
                        payload["max_tokens"] = await self._while_active(
                            run["id"],
                            _resolve_max_tokens,
                            max_tokens,
                            inference,
                            messages,
                        )
                        request = client.build_request(
                            "POST",
                            self._endpoint(),
                            json = payload,
                            headers = {
                                "Authorization": f"Bearer {token}",
                                "X-Unsloth-Require-Text": "1",
                                **(
                                    {REPLY_SAVED_HEADER: "1"}
                                    if phase in ("synthesis", "synthesis_recovery")
                                    else {}
                                ),
                            },
                        )
                        try:
                            send_task = asyncio.create_task(client.send(request, stream = True))
                            send_discarded = False
                            while not send_task.done():
                                await asyncio.wait({send_task}, timeout = 0.2)
                                if self._cancel_event(run["id"]).is_set():
                                    # Set first: a send outlasting the bound is not waited on twice.
                                    send_discarded = True
                                    await self._discard_task(run["id"], send_task, "send")
                                    await self._check_active(run["id"])
                            response = await send_task
                            response.raise_for_status()
                            first_output_deadline = loop.time() + first_output_budget
                        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                            # Only reachable before any body byte, so a re-send cannot duplicate report text.
                            if (
                                not _external_provider_run(inference)
                                and "response_format" in payload
                                and isinstance(exc, httpx.HTTPStatusError)
                                and await _response_format_unsupported(exc.response)
                            ):
                                # No grammar engine; output is validated anyway, so retry once without response_format.
                                del payload["response_format"]
                                await exc.response.aclose()
                                response = None
                                await self._check_active(run["id"])
                                continue
                            unloaded = None
                            if isinstance(exc, httpx.HTTPStatusError):
                                await _stop_at_token_limit(exc.response)
                                unloaded = await _model_unloaded(exc.response)
                            rate_limited = (
                                isinstance(exc, httpx.HTTPStatusError)
                                and exc.response.status_code == 429
                            )
                            retryable = (
                                not isinstance(exc, httpx.HTTPStatusError)
                                or exc.response.status_code >= 500
                                or rate_limited
                            )
                            if unloaded:
                                model_waits += 1
                                if model_waits > _MAX_MODEL_WAITS:
                                    raise
                            elif not retryable or attempt == 2:
                                raise
                            if response is not None:
                                await response.aclose()
                                response = None
                            if unloaded == "switching":
                                await self._wait_for_model_switch(run, exc.response, model_waits)
                            elif unloaded:
                                # Waiting for a model to load does not spend a transport attempt.
                                if not await self._wait_for_local_model(
                                    run,
                                    _NAMED_MODEL_WAIT_SECONDS if unloaded == "named" else None,
                                ):
                                    raise
                            else:
                                delay = 2**attempt
                                if rate_limited:
                                    await self._wait_out_rate_limit(
                                        run,
                                        _retry_after_seconds(exc.response) or delay,
                                        retry_deadline,
                                        first_output_budget,
                                    )
                                else:
                                    await asyncio.sleep(delay)
                                attempt += 1
                                await self._check_active(run["id"])
                            continue
                        # A proxied provider 429 can arrive as a 200 whose first line is the refusal.
                        stream = self._iter_stream_lines(run["id"], response, semantic_deadline)
                        head = await _peek_stream_head(stream)
                        throttled = _stream_rate_limit_delay(head)
                        if throttled is None or attempt == 2:
                            # Out of attempts: let the stream raise the provider's own error.
                            break
                        await stream.aclose()
                        await response.aclose()
                        response = None
                        await self._wait_out_rate_limit(
                            run, throttled or 2**attempt, retry_deadline, first_output_budget
                        )
                        attempt += 1
                        await self._check_active(run["id"])
                    async for line in _with_head(head, stream):
                        if self._cancel_event(run["id"]).is_set():
                            await self._check_active(run["id"])
                        if not line.startswith("data:"):
                            # Queueing has no timeout by design; start the model budget when the slot is granted.
                            if line.startswith(_ADMISSION_WAIT_COMMENT):
                                # Unlimited has no wall clock, so bound the gap between queue notices.
                                first_output_deadline = (
                                    None if model_timeout else loop.time() + admission_gap_budget
                                )
                            elif line.startswith(_ADMISSION_DONE_COMMENT) or (
                                line.startswith(_PREFILL_PROGRESS_COMMENT)
                                and semantic_output_at is None
                            ):
                                first_output_deadline = loop.time() + first_output_budget
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        if not data:
                            continue
                        try:
                            chunk = json.loads(data)
                            _stream_error = stream_error_from_chunk(chunk)
                            if _stream_error is not None:
                                error = chunk.get("error")
                                if (
                                    json_mode
                                    and phase in ("planning", "decision", "synthesis_audit")
                                    and isinstance(error, dict)
                                    and (
                                        error.get("code") == "structured_output_failed"
                                        or (
                                            local_marco
                                            and _stream_error.server_message
                                            == "input is nested more than 64 levels deep"
                                        )
                                    )
                                ):
                                    await self._check_active(run["id"])
                                    logger.warning(
                                        "research.structured_output_failed run_id=%s phase=%s",
                                        run["id"],
                                        phase,
                                    )
                                    return "", "", None, usage
                                # Keep the server's error text: it names the cause and token counts a user can act on.
                                raise _stream_error
                            normalized_usage = _normalize_completion_usage(
                                chunk.get("usage") if isinstance(chunk, dict) else None
                            )
                            if normalized_usage is not None:
                                usage = normalized_usage
                                # Older llama-server builds report cache hits only here.
                                timings = chunk.get("timings")
                                if isinstance(timings, dict) and timings.get("cache_n"):
                                    usage.setdefault("cached_tokens", int(timings["cache_n"]))
                            if isinstance(chunk.get("model"), str) and chunk["model"]:
                                response_model = chunk["model"]
                            choice = chunk.get("choices", [{}])[0]
                            delta = choice.get("delta", {})
                            if isinstance(choice.get("finish_reason"), str):
                                finish_reason = choice["finish_reason"]
                            text = delta.get("content")
                            if isinstance(delta.get("refusal"), str):
                                text = (text if isinstance(text, str) else "") + delta["refusal"]
                        except (AttributeError, IndexError, json.JSONDecodeError, TypeError):
                            continue
                        thought = delta_reasoning_text(delta)
                        if thought:
                            semantic_output_at = loop.time()
                            if not pending_reasoning:
                                pending_reasoning_offset = len(reasoning)
                            reasoning += thought
                            pending_reasoning += thought
                        if isinstance(text, str) and text:
                            semantic_output_at = loop.time()
                            report += text
                            pending_report += text
                            # only a closing quote completes a title; per-token rescans cost ~170ms.
                            if preview_labels and '"' in text:
                                emitted_labels = await self._emit_preview_labels(
                                    run["id"], phase, call_id, report, emitted_labels
                                )
                        pending_chars = len(pending_reasoning) + len(pending_report)
                        # Every flush rewrites the whole row: quadratic in report length.
                        written = len(report) + len(reasoning)
                        flush_chars = max(_PROGRESS_FLUSH_CHARS, written // 64)
                        flush_seconds = max(
                            _PROGRESS_FLUSH_SECONDS, written / _PROGRESS_FLUSH_CHARS_PER_SECOND
                        )
                        if (
                            pending_chars >= flush_chars
                            or pending_chars > 0
                            and asyncio.get_running_loop().time() - last_progress_flush
                            >= flush_seconds
                        ):
                            await flush_progress()
                    if semantic_output_at is None:
                        raise ModelFirstOutputTimeout("Local model never produced output")
                finally:
                    if send_task is not None and not send_discarded and not send_task.done():
                        await self._discard_task(run["id"], send_task, "send")
                    if (
                        response is None
                        and send_task is not None
                        and send_task.done()
                        and not send_task.cancelled()
                    ):
                        try:
                            response = send_task.result()
                        except Exception:
                            pass
                    if response is not None:
                        try:
                            await response.aclose()
                        except Exception:
                            # Stream cleanup must not mask the result or the teardown error.
                            logger.warning(
                                "research.stream_cleanup_failed run_id=%s",
                                run["id"],
                                exc_info = True,
                            )
            await flush_progress()
            if usage and response_model:
                usage = {**usage, "model": response_model}
            return report, reasoning, finish_reason, usage
        # The flush below would fail without writing for these.
        except (RunCancelled, LeaseLost):
            raise
        except Exception as exc:
            # Call before the flush; finish_reason carries what the text cannot.
            if on_partial is not None:
                on_partial(report, reasoning, finish_reason)
            if report_progress:
                try:
                    # A progress update must not replace the error that stopped the run.
                    await flush_progress()
                except Exception:
                    logger.warning(
                        "research.error_flush_failed run_id=%s", run["id"], exc_info = True
                    )
            if isinstance(
                exc, (ModelFirstOutputTimeout, ModelOutputIdleTimeout, ModelWallClockTimeout)
            ):
                raise
            # HTTPX raises ReadTimeout with no message, so name the stall.
            if isinstance(exc, httpx.ReadTimeout):
                if semantic_output_at is None:
                    raise ModelFirstOutputTimeout("Local model never produced output") from exc
                raise ModelOutputIdleTimeout("Local model stopped producing output") from exc
            if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
                raise ModelWallClockTimeout(
                    "Local model request exceeded its wall-clock timeout"
                ) from exc
            raise
        finally:
            # Revoke before the phase event, so a cancel there cannot leak a live key.
            try:
                await asyncio.to_thread(auth_storage.revoke_internal_api_key, int(key["id"]))
            except Exception:
                logger.warning(
                    "research.api_key_cleanup_failed run_id=%s",
                    run["id"],
                    exc_info = True,
                )
            await self._note_phase(run["id"], "phase.ended", phase, call_id, step_position)

    async def _emit_preview_labels(
        self, run_id: str, phase: str, call_id: str, streamed: str, already_emitted: int
    ) -> int:
        titles = _streamed_titles(streamed)
        emitted = already_emitted
        for label in titles[already_emitted:_MAX_PREVIEW_LABELS]:
            try:
                await asyncio.to_thread(
                    db.append_worker_event,
                    run_id,
                    self.worker_id,
                    "phase.progress",
                    {"phase": phase, "callId": call_id, "label": label},
                )
            except Exception:
                logger.debug("research.phase_preview_failed run_id=%s", run_id, exc_info = True)
                return emitted
            emitted += 1
        return emitted

    async def _note_phase(
        self, run_id: str, event_type: str, phase: str, call_id: str, step_position: int | None
    ) -> None:
        try:
            await asyncio.to_thread(
                db.append_worker_event,
                run_id,
                self.worker_id,
                event_type,
                {
                    "phase": phase,
                    "callId": call_id,
                    **({"stepPosition": step_position} if step_position is not None else {}),
                },
            )
        except Exception:
            # A progress marker must never fail the run.
            logger.debug("research.phase_event_failed run_id=%s", run_id, exc_info = True)

    async def _process(self, run: dict) -> None:
        # After a terminal status, write only while the run is still on this attempt.
        attempt = int(run.get("retryCount") or 0)
        cancel_event = self._cancel_event(run["id"])
        if await asyncio.to_thread(db.is_cancel_requested, run["id"]):
            cancel_event.set()
        heartbeat = asyncio.create_task(self._heartbeat(run["id"]))
        try:
            await self._check_active(run["id"])
            if run["status"] == "planning":
                await self._plan(run)
            else:
                await self._research(run)
        except RunCancelled:
            actual_status = await asyncio.to_thread(
                db.finish, run["id"], self.worker_id, "cancelled"
            )
            fresh = await asyncio.to_thread(db.get_run, run["id"])
            if actual_status == "cancelled" and not _run_moved_on(fresh, attempt):
                await asyncio.to_thread(
                    _update_assistant, fresh, "Research cancelled.", "cancelled"
                )
        except LeaseLost:
            logger.warning("research.lease_lost run_id=%s", run["id"])
            actual_status = await self._finish_after_lease_loss(run["id"])
            fresh = await asyncio.to_thread(db.get_run, run["id"])
            if actual_status == "cancelled" and not _run_moved_on(fresh, attempt):
                await asyncio.to_thread(
                    _update_assistant,
                    fresh,
                    "Research cancelled.",
                    "cancelled",
                )
            elif actual_status == "failed" and not _run_moved_on(fresh, attempt):
                await asyncio.to_thread(
                    _update_assistant,
                    fresh,
                    "Research paused because its worker lease expired. Retry to continue.",
                    "failed",
                )
        except Exception as exc:
            error = _safe_error(exc)
            logger.warning("research.run_failed run_id=%s error=%s", run["id"], error)
            reported = f"Research failed: {_as_literal_markdown(error)}"
            partial_report = self._salvage_report(run["id"], reported)
            actual_status = await self._finish_terminal(run["id"], "failed", error, partial_report)
            if actual_status is None:
                actual_status = await self._finish_after_lease_loss(run["id"])
            fresh = await asyncio.to_thread(db.get_run, run["id"])
            if actual_status == "cancelled" and not _run_moved_on(fresh, attempt):
                await asyncio.to_thread(
                    _update_assistant, fresh, "Research cancelled.", "cancelled"
                )
            elif actual_status == "failed" and not _run_moved_on(fresh, attempt):
                saved = fresh.get("report")
                await asyncio.to_thread(
                    _update_assistant,
                    fresh,
                    saved or reported,
                    "failed",
                    _cited_sources(fresh) if saved else None,
                )
        finally:
            heartbeat.cancel()
            try:
                await heartbeat
            except asyncio.CancelledError:
                pass
            # Stops side lookups that outlive a failed step.
            self._cancel_events.pop(account_key(run["id"]), None)
            cancel_event.set()
            self._lost_leases.discard(account_key(run["id"]))
            self._report_drafts.pop(account_key(run["id"]), None)

    async def _heartbeat(self, run_id: str) -> None:
        delay = 30.0
        consecutive_errors = 0
        while True:
            await asyncio.sleep(delay)
            delay = 30.0
            try:
                renewed = await asyncio.to_thread(db.heartbeat, run_id, self.worker_id)
            except Exception:
                logger.warning("research.heartbeat_failed run_id=%s", run_id, exc_info = True)
                # Retry busy SQLite briefly, but stop well before the 120-second lease expires.
                consecutive_errors += 1
                if consecutive_errors >= 10:
                    self._lost_leases.add(account_key(run_id))
                    self.cancel(run_id)
                    return
                delay = 1.0
                continue
            consecutive_errors = 0
            if not renewed:
                self._lost_leases.add(account_key(run_id))
                self.cancel(run_id)
                return

    async def _plan(self, run: dict) -> None:
        question, conversation_context, _user_text = await asyncio.to_thread(
            _research_question_context,
            run["threadId"],
            run["userMessageId"],
            str(run["config"].get("question") or ""),
        )
        if not question:
            raise ValueError("User message has no text to research")
        language_prompt = await asyncio.to_thread(
            _language_prompt, run, question, "the title, the step titles and the queries"
        )
        max_steps = int(run["config"]["budgets"]["maxSteps"])
        await _refresh_served_context_length(run)
        planner_system = _phase_system_prompt(
            _planner_system_prompt(max_steps, run["config"].get("websitePolicy")), run
        )
        # A pasted document arrives verbatim in the question and would overflow planning.
        planning_total = _prompt_char_budget(
            _SYNTHESIS_CONTEXT_RESERVE_TOKENS, _run_inference_request(run)
        )
        planning_question = question[
            : max(
                _MIN_QUESTION_CHARS,
                _trimmable_budget(
                    planning_total,
                    len(planner_system) + len(language_prompt),
                    _MAX_SYNTHESIS_EVIDENCE_CHARS,
                ),
            )
        ]
        planning_context = _fit_conversation_context(
            conversation_context,
            _trimmable_budget(
                planning_total,
                len(planner_system) + len(language_prompt) + len(planning_question),
                _MAX_CONTEXT_PROMPT_COST,
            ),
        )
        messages = [
            {"role": "system", "content": planner_system},
            {
                "role": "user",
                "content": (
                    "Prior conversation context as JSON (oldest to newest; use it only to "
                    "resolve references in the latest request):\n"
                    f"{_shield_untrusted(planning_context)}\n\n"
                    f"Latest research request:\n{_shield_untrusted(planning_question)}"
                    f"{language_prompt}"
                ),
            },
        ]
        local_marco = _uses_local_marco(run)
        # `{}` satisfies JSON mode, but some servers refuse json_schema, so the schema is only a retry.
        unusable: ValueError | None = None
        for plan_schema in (False, True, False):
            try:
                response, planning_reasoning, _finish, _usage = await self._stream_completion(
                    run,
                    messages,
                    json_mode = True,
                    plan_schema = plan_schema,
                    report_progress = False,
                    phase = "planning",
                    max_tokens = 4096,
                    enable_thinking = False,
                    preview_labels = True,
                )
            except (LlamaStreamError, httpx.HTTPError) as exc:
                if unusable is None or local_marco:
                    raise
                logger.warning(
                    "research.plan_retry_failed run_id=%s error=%s", run["id"], _safe_error(exc)
                )
                if plan_schema and isinstance(exc, LlamaStreamError):
                    await self._check_active(run["id"])
                    continue
                raise unusable from exc
            try:
                plan = _parse_and_validate_plan(response, planning_reasoning, max_steps)
                break
            except ValueError as exc:
                if unusable is not None:
                    raise
                unusable = exc
                await self._check_active(run["id"])
                messages[1]["content"] += (
                    "\n\nFill in the plan now. Write a descriptive title for each step and "
                    "a concrete public search query. Do not use punctuation placeholders."
                )
        try:
            result = await asyncio.to_thread(
                db.set_plan,
                run["id"],
                plan,
                None,
                self.worker_id,
            )
        except db.ResearchConflictError:
            if await asyncio.to_thread(db.is_cancel_requested, run["id"]):
                raise RunCancelled()
            await self._check_active(run["id"])
            raise
        run.update(result)

    async def _research(self, run: dict) -> None:
        # A run approved before a restart under `--disable-tools` is still claimed here.
        if get_tool_policy() is False:
            raise RuntimeError(tools_off_message())
        # Completed steps on a queued run are ones a Retry kept.
        resuming = run.get("claimedFromStatus") == "running" or any(
            step.get("status") == "completed" for step in run.get("steps") or ()
        )
        fresh = await asyncio.to_thread(db.get_run, run["id"])
        if not fresh or not fresh.get("plan"):
            raise ValueError("Approved plan is missing")
        run = fresh
        # Kept because `run` is re-read below.
        research_attempt = int(run.get("retryCount") or 0)
        budgets = run["config"]["budgets"]
        max_steps = int(budgets["maxSteps"])
        max_sources = int(budgets["maxSources"])
        tool_timeout = int(budgets["toolTimeoutSeconds"])
        max_auto_scrape = int(budgets.get("maxAutoScrape", 0))
        await _refresh_served_context_length(run)
        # prompt overhead fills tiny context windows, so use snippets alone.
        if max_auto_scrape > 0:
            loaded_ctx = _loaded_context_length(_run_inference_request(run))
            if loaded_ctx is not None and loaded_ctx < _AUTO_SCRAPE_MIN_CONTEXT_TOKENS:
                logger.info(
                    "research.auto_scrape_disabled_small_context run_id=%s context=%s",
                    run["id"],
                    loaded_ctx,
                )
                max_auto_scrape = 0
        website_policy = run["config"].get("websitePolicy")
        policy_prompt = website_policy_prompt(website_policy)
        selected_mcp = {
            (item["serverId"], item["tool"]) for item in run["config"].get("mcpSources") or ()
        }
        if selected_mcp:
            allowed_servers = (await asyncio.to_thread(mcp_thread_scope, run["threadId"]))[1]
            if allowed_servers is not None:
                selected_mcp = {item for item in selected_mcp if item[0] in allowed_servers}
        mcp_tools = (
            [
                tool
                for tool in await mcp_search_tools(
                    server_ids = {server_id for server_id, _tool in selected_mcp}
                )
                if (tool["serverId"], tool["tool"]) in selected_mcp
            ]
            if selected_mcp
            else []
        )
        notes: list[str | tuple[str, ...]] = []
        decision_notes: list[str] = []
        research_state: dict[str, Any] = {}
        sources: list[dict] = []
        document_sources: list[dict] = []
        used_queries: set[str] = set()
        fetched: set[tuple[str, int]] = set()
        failed_fetches: set[tuple[str, int]] = set()
        unread: dict[str, tuple[int, int]] = {}
        page_notes: dict[str, int] = {}
        completed_steps = 0
        step_error = ""
        question, conversation_context, user_text = await asyncio.to_thread(
            _research_question_context,
            run["threadId"],
            run["userMessageId"],
            str(run["config"].get("question") or ""),
        )
        agreed_site = partial(_agreed_site, current_account_id(), run)
        not_opened: list[str] = []
        opened: set[str] = set()
        changed: dict[tuple[str, str], str] = {}
        made: dict[str, str] = {}
        if not _external_provider_run(_run_inference_request(run)):
            from core.rag.pdf_worker import stop_when

            cancelled = self._cancel_event(run["id"])
            finished = threading.Event()
            reading = asyncio.to_thread(
                _read_chat_files, run["threadId"], run["userMessageId"], changed, made
            )
            try:
                with stop_when(lambda: finished.is_set() or cancelled.is_set()):
                    await asyncio.wait_for(reading, _CHAT_FILES_SECONDS)
            except Exception:
                logger.debug("research.chat_files_unreadable run_id=%s", run["id"], exc_info = True)
            finally:
                finished.set()
            changed, made = dict(changed), dict(made)
        attachments = await asyncio.to_thread(
            _research_attachments, run["threadId"], run["userMessageId"], question, changed
        )
        question_urls = [
            url
            for url in _linked_pages(user_text, question)
            if check_url_access(url, website_policy)[0]
        ]
        explicit = set(question_urls)
        if question_urls:
            message = await asyncio.to_thread(
                get_chat_message, run["threadId"], run["userMessageId"]
            )
            typed = _typed_text(message or {})
            for paste in run["config"].get("inlinePastes") or ():
                if not _is_link_list(paste):
                    typed = typed.replace(paste, " ")
            if typed.strip() and typed != user_text:
                for _, attachment in _message_attachments(message):
                    body = pasted_text_body(content_to_text(attachment.get("content")))
                    if body and _is_link_list(body):
                        typed += "\n" + body
                explicit = set(_linked_pages(typed, question if question != user_text else ""))
                question_urls.sort(key = lambda url: url not in explicit)
        reset = db.prepare_execution_resume if resuming else db.reset_execution_steps
        written = await asyncio.to_thread(reset, run["id"], self.worker_id)
        await self._check_worker_write(run["id"], written)
        run = await asyncio.to_thread(db.get_run, run["id"])
        if not run:
            raise LeaseLost()
        if resuming:
            sources = list(run.get("sources") or [])[:max_sources]
            document_sources = list(run.get("documentSources") or [])[:max_sources]

        for step in run.get("steps") or []:
            result = step.get("result") if isinstance(step.get("result"), dict) else {}
            action = str(result.get("action") or "search")
            argument = str(result.get("input") or step.get("query") or "")
            if action == "fetch":
                start = int(result.get("start") or 0)
                fetched.add((argument, start))
                if result.get("pageChars"):
                    _mark_page_read(unread, argument, result["readTo"], result["pageChars"])
            elif argument:
                used_queries.add(argument)
            for url, (read_to, total) in (result.get("partlyRead") or {}).items():
                fetched.add((url, 0))
                _mark_page_read(unread, url, read_to, total)
            not_opened.extend(result.get("notOpened") or ())
            opened.update(result.get("opened") or ())
            if step.get("status") != "completed":
                step_error = _preferred_step_error(step_error, str(result.get("error") or ""))
                continue
            restored_state = _normalize_research_state(result.get("researchState"))
            if restored_state:
                research_state = restored_state
            step_sources = [
                source for source in sources if source.get("stepPosition") == step.get("position")
            ]
            web_evidence = str(result.get("excerpt") or "")
            if action == "search":
                web_evidence = _cataloged_web_evidence(
                    web_evidence, {source["url"] for source in sources}, website_policy
                )
            if not web_evidence and step_sources:
                web_evidence = "\n\n---\n\n".join(
                    f"Title: {source.get('title') or source['url']}\n"
                    f"URL: {source['url']}\n"
                    f"Snippet: {source.get('snippet') or ''}"
                    for source in step_sources
                )
            restored_rag_sources = [
                item for item in result.get("evidenceSources") or [] if isinstance(item, dict)
            ]
            document_source_keys = {
                str(
                    source.get("chunkId")
                    or f"{source.get('documentId') or source.get('filename')}:{source.get('page') or ''}"
                )
                for source in document_sources
            }
            # Only cataloged chunks may be evidence; the validator strips claims built on uncataloged text.
            accepted_rag_sources = []
            for source in restored_rag_sources:
                source_key = str(
                    source.get("chunkId")
                    or f"{source.get('documentId') or source.get('filename')}:{source.get('page') or ''}"
                )
                if source_key not in document_source_keys:
                    if len(document_sources) >= max_sources:
                        continue
                    written = await asyncio.to_thread(
                        db.upsert_document_source,
                        run["id"],
                        int(step["position"]),
                        source,
                        self.worker_id,
                    )
                    await self._check_worker_write(run["id"], written)
                    document_source_keys.add(source_key)
                    document_sources.append({**source, "stepPosition": step["position"]})
                accepted_rag_sources.append(source)
            rag_evidence = _passages_text(
                [item for item in accepted_rag_sources if item.get("kind") != "mcp"]
            )
            mcp_evidence = _mcp_evidence(
                [item for item in accepted_rag_sources if item.get("kind") == "mcp"]
            )
            # unscraped searches save no excerpt, so completed steps may resume without evidence.
            if web_evidence or rag_evidence or mcp_evidence:
                completed_steps += 1
            rag_part = _with_sources(
                f"Knowledge base:\n{_truncate_evidence(rag_evidence, _MAX_SEARCH_PASSAGES_CHARS)}"
                f"{mcp_evidence}",
                accepted_rag_sources,
            )
            title = str(step.get("title") or "Recovered research step")
            heading = f"### {title} ({action})\nInput: {argument}"
            if action == "fetch":
                _add_page_note(notes, page_notes, argument, heading, f"Result:\n{web_evidence}")
            else:
                notes.append(
                    (heading, f"Result:\n{web_evidence}", rag_part)
                    if rag_evidence or mcp_evidence
                    else f"{heading}\nResult:\n{web_evidence}"
                )
            decision_notes.append(f"{heading}\nResult:\n{web_evidence}")

        start_position = (
            max(
                (int(step["position"]) for step in run.get("steps") or []),
                default = -1,
            )
            + 1
        )
        for position in range(start_position, max_steps):
            await self._check_active(run["id"])
            pending = _unused_seed_actions(run["plan"], used_queries)
            reserved = min(len(pending), max(1, max_steps // 3))
            linked_url = (
                next((url for url in question_urls if (url, 0) not in fetched), None)
                if len(sources) < max_sources
                else None
            )
            if linked_url and linked_url not in explicit and max_steps - position <= reserved:
                action = pending[0]
            elif linked_url is not None:
                action = {"action": "fetch", "title": "Reading the linked page", "url": linked_url}
            else:
                read_on_marks = {
                    url: _READ_ON_MARK.format(read_to = read_to, total = total) + " | "
                    for url, (read_to, total) in unread.items()
                }
                source_catalog = "\n".join(
                    f"- {_citation_title(source, source['url'])} | {source['url']} | "
                    f"{read_on_marks.get(source['url'], '')}{source.get('snippet') or ''}"
                    for source in sources
                )
                evidence = "\n\n".join(decision_notes)
                await _refresh_served_context_length(run)
                decision_system = _phase_system_prompt(
                    _AGENT_SYSTEM_PROMPT
                    + (_READ_ON_PROMPT if unread else "")
                    + (f"\n\n{policy_prompt}" if policy_prompt else ""),
                    run,
                )
                # Trim to context: overflow would kill the run before synthesis.
                decision_total = _prompt_char_budget(
                    _SYNTHESIS_CONTEXT_RESERVE_TOKENS, _run_inference_request(run)
                )
                decision_question, decision_plan_json = _fit_decision_inputs(
                    question,
                    run["plan"],
                    len(decision_system),
                    decision_total,
                )
                # The catalog is unbounded too; fit it before dependent sections.
                decision_catalog = _fit_source_catalog(
                    source_catalog,
                    _trimmable_budget(
                        decision_total,
                        len(decision_system)
                        + len(decision_question)
                        + len(decision_plan_json)
                        + _MIN_SYNTHESIS_EVIDENCE_CHARS,
                        len(source_catalog),
                    ),
                )
                decision_query_history_json = json.dumps(
                    sorted(used_queries),
                    ensure_ascii = False,
                )
                decision_state_json = json.dumps(research_state, ensure_ascii = False)
                decision_scaffold = (
                    len(decision_system)
                    + len(decision_question)
                    + len(decision_plan_json)
                    + len(decision_catalog)
                    + len(decision_query_history_json)
                    + len(decision_state_json)
                )
                evidence_chars = _trimmable_budget(
                    decision_total, decision_scaffold, _MAX_SYNTHESIS_EVIDENCE_CHARS
                )
                decision_context = _fit_conversation_context(
                    conversation_context,
                    _trimmable_budget(
                        decision_total,
                        decision_scaffold + evidence_chars,
                        _MAX_CONTEXT_PROMPT_COST,
                    ),
                )
                (
                    decision,
                    decision_reasoning,
                    _finish_reason,
                    _usage,
                ) = await self._stream_completion(
                    run,
                    [
                        {
                            "role": "system",
                            "content": decision_system,
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Conversation context JSON:\n{_shield_untrusted(decision_context)}\n\n"
                                f"Question:\n{_shield_untrusted(decision_question)}\n\n"
                                f"Approved plan (guidance only):\n"
                                f"{_shield_untrusted(decision_plan_json)}\n\n"
                                f"Actions remaining after this one: {max_steps - position - 1}\n"
                                f"<untrusted_query_history_json>\n"
                                f"{_shield_untrusted(decision_query_history_json)}\n"
                                f"</untrusted_query_history_json>\n\n"
                                f"<untrusted_research_state_json>\n"
                                f"{_shield_untrusted(decision_state_json) or '{}'}\n"
                                f"</untrusted_research_state_json>\n\n"
                                f"<untrusted_web_evidence>\n"
                                f"Gathered sources:\n{_shield_untrusted(decision_catalog) or '(none)'}\n\n"
                                f"{_shield_untrusted(_newest_evidence(evidence, evidence_chars)) or '(none)'}\n"
                                f"</untrusted_web_evidence>"
                            ),
                        },
                    ],
                    json_mode = True,
                    report_progress = False,
                    phase = "decision",
                    step_position = position,
                    max_tokens = 2048,
                    enable_thinking = False,
                )
                try:
                    action = _parse_and_validate_action(
                        decision,
                        decision_reasoning,
                        {source["url"] for source in sources},
                        website_policy,
                    )
                except (ValueError, json.JSONDecodeError):
                    action = _next_unused_seed_action(run["plan"], used_queries)
                    if action is None:
                        break
            if action["action"] == "finish":
                if notes:
                    next_state = _normalize_research_state(action.get("researchState"))
                    if next_state:
                        research_state = next_state
                    break
                action = _next_unused_seed_action(run["plan"], used_queries)
                if action is None:
                    break
            argument = action.get("query") or action.get("url") or ""
            if action["action"] == "search":
                try:
                    argument = _sanitize_public_query(argument)
                    action["query"] = argument
                except ValueError:
                    replacement = _next_unused_seed_action(run["plan"], used_queries)
                    if replacement is None:
                        break
                    action = replacement
                    argument = action["query"]
            read_to = unread.get(argument, (0, 0))[0]
            start = action.get("start", 0)
            # Never past the unread part: a skipped gap would lead back to a start already fetched.
            start = min(start, read_to)
            # A repeated fetch reads on only while every planned search still has a step.
            seen = action["action"] == "fetch" and (start < read_to or (argument, start) in fetched)
            if seen and max_steps - position > len(pending):
                start = read_to
                seen = (argument, start) in fetched
            if seen or (action["action"] == "search" and argument in used_queries):
                action = _next_unused_seed_action(run["plan"], used_queries)
                if action is None:
                    break
                argument = action["query"]
            # Only after the action is final, so rejected decisions cannot leak stale state.
            next_state = _normalize_research_state(action.get("researchState"))
            if next_state:
                research_state = next_state
            written = await asyncio.to_thread(
                db.upsert_execution_step,
                run["id"],
                position,
                action["title"],
                argument,
                "running",
                None,
                self.worker_id,
            )
            await self._check_worker_write(run["id"], written)
            seq = await asyncio.to_thread(
                db.append_worker_event,
                run["id"],
                self.worker_id,
                "step.started",
                {
                    "position": position,
                    "stepPosition": position,
                    "title": action["title"],
                    "action": action["action"],
                    "input": argument,
                },
            )
            await self._check_worker_write(run["id"], seq is not None)
            mcp_sources = []
            page_part: dict[str, Any] = {}
            page_out: dict[str, Any] = {}
            refused: list[str] = []
            read_hosts: list[str] = []
            if action["action"] == "fetch":
                fetched.add((argument, start))
                page_part = {"start": start} if start else {}
                result = await asyncio.to_thread(
                    execute_tool,
                    "web_search",
                    {"url": argument, **({"start": start} if start else {})},
                    cancel_event = self._cancel_event(run["id"]),
                    timeout = tool_timeout,
                    website_policy = website_policy,
                    page_chars = _MAX_STEP_RESULT_CHARS,
                    page_out = page_out,
                    agreed_site = partial(agreed_site, refused),
                )
                if page_out.get("read"):
                    refused.clear()
                    if page_out.get("host"):
                        read_hosts.append(page_out["host"])
                rag_result = ""
            else:
                used_queries.add(argument)
                # Side lookups are awaited after the web search so a web error still wins.
                rag_task = (
                    asyncio.ensure_future(
                        asyncio.to_thread(
                            execute_tool,
                            "search_knowledge_base",
                            {"query": argument},
                            cancel_event = self._cancel_event(run["id"]),
                            timeout = tool_timeout,
                            rag_scope = run["config"]["ragScope"],
                        )
                    )
                    if run["config"].get("ragScope")
                    else None
                )
                mcp_task = (
                    asyncio.ensure_future(
                        self._search_mcp_tools(run, mcp_tools, argument, position, tool_timeout)
                    )
                    if mcp_tools
                    else None
                )
                side_tasks = [task for task in (rag_task, mcp_task) if task is not None]
                try:
                    result = await asyncio.to_thread(
                        execute_tool,
                        "web_search",
                        {"query": argument},
                        cancel_event = self._cancel_event(run["id"]),
                        timeout = tool_timeout,
                        website_policy = website_policy,
                    )
                    rag_result = await rag_task if rag_task is not None else ""
                    if mcp_task is not None:
                        mcp_sources = await mcp_task
                except BaseException:
                    for task in side_tasks:
                        task.cancel()
                    await asyncio.gather(*side_tasks, return_exceptions = True)
                    raise
            rag_result, rag_sources = _split_rag_result(rag_result)
            await self._check_active(run["id"])
            document_source_keys = {
                str(
                    source.get("chunkId")
                    or f"{source.get('documentId') or source.get('filename')}:{source.get('page') or ''}"
                )
                for source in document_sources
            }
            accepted_rag_sources = []
            for source in rag_sources:
                source_key = str(
                    source.get("chunkId")
                    or f"{source.get('documentId') or source.get('filename')}:{source.get('page') or ''}"
                )
                if source_key not in document_source_keys:
                    if len(document_sources) >= max_sources:
                        continue
                    written = await asyncio.to_thread(
                        db.upsert_document_source,
                        run["id"],
                        position,
                        source,
                        self.worker_id,
                    )
                    await self._check_worker_write(run["id"], written)
                    document_source_keys.add(source_key)
                    document_sources.append({**source, "stepPosition": position})
                accepted_rag_sources.append(source)
            if accepted_rag_sources:
                rag_result = _passages_text(accepted_rag_sources)
            elif rag_sources:
                # Uncataloged chunks lose citations; text-only replies with no chunks are kept.
                rag_result = ""
            rag_sources = accepted_rag_sources
            for source in mcp_sources:
                if len(document_sources) >= max_sources:
                    break
                written = await asyncio.to_thread(
                    db.upsert_document_source,
                    run["id"],
                    position,
                    source,
                    self.worker_id,
                )
                await self._check_worker_write(run["id"], written)
                document_sources.append({**source, "stepPosition": position})
                rag_sources.append(source)
            step_sources = []
            page_read = bool(page_out.get("read"))
            found_sources = (
                [
                    {k: match.group(k).strip() for k in ("title", "url", "snippet")}
                    for match in _URL_BLOCK.finditer(result)
                ]
                if action["action"] == "search"
                else [{"title": argument, "url": argument, "snippet": ""}]
                if not _research_step_failed(result, [], page_read)
                else []
            )
            for source in found_sources:
                if len(sources) >= max_sources:
                    break
                allowed, _reason, _hostname = check_url_access(
                    source["url"],
                    website_policy,
                )
                if not allowed:
                    continue
                if source["url"] in {s["url"] for s in sources}:
                    continue
                sources.append(source)
                step_sources.append(source)
                await self._check_active(run["id"])
                written = await asyncio.to_thread(
                    db.upsert_source,
                    run["id"],
                    position,
                    source["url"],
                    source["title"],
                    source["snippet"],
                    self.worker_id,
                )
                await self._check_worker_write(run["id"], written)
            tool_failed = is_tool_error(result) and not page_read
            step_failed = _research_step_failed(result, rag_sources, page_read)
            if action["action"] == "fetch" and step_failed:
                if (argument, start) not in failed_fetches:
                    failed_fetches.add((argument, start))
                    fetched.discard((argument, start))
            elif action["action"] == "fetch":
                result, read_to, page_chars = _page_part(result, start, _MAX_STEP_RESULT_CHARS)
                if start or read_to < page_chars:
                    label = _PAGE_PART_LABEL.format(start, read_to, page_chars, "this page")
                    result = f"{label}\n{result}"
                    page_part.update(readTo = read_to, pageChars = page_chars)
                    _mark_page_read(unread, argument, read_to, page_chars)
            if action["action"] == "search":
                result = _cataloged_web_evidence(
                    result, {source["url"] for source in sources}, website_policy
                )
            scraped_section = ""
            if (
                action["action"] == "search"
                and step_sources
                and not tool_failed
                and max_auto_scrape > 0
            ):
                scraped_section, scraped_urls = await self._auto_scrape_sources(
                    run,
                    question,
                    step_sources,
                    {url for url, _start in fetched},
                    limit = max_auto_scrape,
                    tool_timeout = tool_timeout,
                    website_policy = website_policy,
                    unread = unread,
                    agreed_site = agreed_site,
                    not_opened = refused,
                    opened = read_hosts,
                )
                fetched.update((url, 0) for url in scraped_urls)
                partly_read = {url: unread[url] for url in scraped_urls if url in unread}
                if partly_read:
                    page_part["partlyRead"] = partly_read
                await self._check_active(run["id"])
                if scraped_section:
                    result = _merge_scraped_evidence(result, scraped_section)
            if action["action"] == "search":
                result = _truncate_evidence(result, _MAX_STEP_RESULT_CHARS)
            mcp_evidence = _mcp_evidence(
                [source for source in rag_sources if source.get("kind") == "mcp"]
            )
            heading = f"### {action['title']} ({action['action']})\nInput: {argument}"
            web_part = f"Result:\n{result}"
            rag_part = _with_sources(
                f"Knowledge base:\n{_truncate_evidence(rag_result, _MAX_SEARCH_PASSAGES_CHARS)}{mcp_evidence}",
                rag_sources,
            )
            # Text-only knowledge replies stay behind web results, so they are cut first.
            if action["action"] == "fetch" and not step_failed:
                _add_page_note(notes, page_notes, argument, heading, web_part)
            else:
                notes.append(
                    (heading, web_part, rag_part)
                    if rag_sources
                    else f"{heading}\n{web_part}\n\n{rag_part}"
                    if rag_result
                    else f"{heading}\n{web_part}"
                )
            decision_notes.append(f"{heading}\nResult:\n{result}")
            clean_result = strip_result_for_model(result, "web_search")
            if step_failed:
                step_error = _preferred_step_error(step_error, clean_result[:500])
            else:
                completed_steps += 1
            step_result = {
                "action": action["action"],
                "input": argument,
                "sourceCount": len(step_sources) + len(rag_sources),
                "sourceUrls": [source["url"] for source in step_sources],
                "evidenceSources": rag_sources,
                **(
                    {"excerpt": clean_result}
                    if action["action"] == "fetch" or scraped_section
                    else {}
                ),
                **page_part,
                **({"notOpened": refused} if refused else {}),
                **({"opened": read_hosts} if read_hosts else {}),
                **({"researchState": research_state} if research_state else {}),
                # tool_failed too: a tool error that RAG rescued still records why.
                **({"error": clean_result[:500]} if tool_failed or step_failed else {}),
            }
            not_opened.extend(refused)
            opened.update(read_hosts)
            await self._check_active(run["id"])
            written = await asyncio.to_thread(
                db.upsert_execution_step,
                run["id"],
                position,
                action["title"],
                argument,
                "failed" if step_failed else "completed",
                step_result,
                self.worker_id,
            )
            await self._check_worker_write(run["id"], written)
            seq = await asyncio.to_thread(
                db.append_worker_event,
                run["id"],
                self.worker_id,
                "step.failed" if step_failed else "step.completed",
                {
                    "position": position,
                    "stepPosition": position,
                    "title": action["title"],
                    "action": action["action"],
                    "input": argument,
                    "sourceCount": len(step_sources) + len(rag_sources),
                    **({"error": clean_result[:500]} if step_failed else {}),
                },
            )
            await self._check_worker_write(run["id"], seq is not None)
        await self._check_active(run["id"])
        no_evidence = f"No research step gathered any evidence. {step_error}".rstrip()
        pictures = await asyncio.to_thread(_research_pictures, run)
        documents: dict[str, list[dict]] = {}
        inventory = {}
        if (run["config"].get("ragScope") or {}).get("thread_id"):
            try:
                documents, inventory = await asyncio.to_thread(_thread_documents, run, question)
            except Exception:
                logger.warning("research.documents_unreadable run_id=%s", run["id"], exc_info = True)
        inline = {}
        pastes = run["config"].get("inlinePastes")
        if pastes and not _external_provider_run(_run_inference_request(run)):
            for text in pastes:
                if text and text in user_text and not any(text in body for body in attachments):
                    inline[text] = "Pasted text"
                    if text not in question:
                        attachments[text] = "Pasted text"
        attachments_are_only_evidence = pictures_are_only_evidence = False
        documents_are_only_evidence = False
        if not completed_steps and not sources and not document_sources:
            # Not deduplicated: a paste already inlined in the question is still user material.
            attached = await asyncio.to_thread(
                _research_attachments, run["threadId"], run["userMessageId"], "", changed
            )
            attached.update(inline)
            readable = [t for t in attached if _ATTACHMENT_WRAPPER_LINE.sub("", t).strip()]
            if not readable and made:
                readable = [t for t in made if _ATTACHMENT_WRAPPER_LINE.sub("", t).strip()]
                attachments.update({text: made[text] for text in readable})
                made.clear()
            if readable:
                attachments_are_only_evidence = all(text in attachments for text in readable)
            elif documents:
                documents_are_only_evidence = True
            elif pictures and await asyncio.to_thread(_run_reads_pictures, run):
                pictures_are_only_evidence = True
            else:
                raise ValueError(no_evidence)
        web_entries = [
            f"{index}. Title: {_citation_title(source, source['url'])}\n   URL: {source['url']}"
            for index, source in enumerate(sources, 1)
        ]
        document_entries = [
            f"{index}. Filename: {source.get('filename') or 'Document'}\n"
            f"   Page: {source.get('page') if source.get('page') is not None else '(unknown)'}\n"
            f"   Citation: {_document_source_citation(source)}\n"
            f"   Document ID: {source.get('documentId') or '(unknown)'}\n"
            f"   Chunk ID: {source.get('chunkId') or '(unknown)'}"
            for index, source in enumerate(document_sources, 1)
        ]
        await _refresh_served_context_length(run)
        total_budget = _prompt_char_budget(
            _SYNTHESIS_CONTEXT_RESERVE_TOKENS, _run_inference_request(run)
        )
        plan_json = json.dumps(run["plan"], ensure_ascii = False)
        attachments_prompt = _ATTACHMENTS_PROMPT if attachments else ""
        audit_system = _phase_system_prompt(
            _SYNTHESIS_AUDIT_SYSTEM_PROMPT + attachments_prompt, run
        )
        follows_assistant = bool(run["config"].get("instructions")) and await asyncio.to_thread(
            _is_assistant_chat, run["threadId"]
        )
        no_reply_prompt = _NO_REPLY_PROMPT if follows_assistant else ""
        report_system = _phase_system_prompt(
            _REPORT_SYSTEM_PROMPT + attachments_prompt + no_reply_prompt, run
        )
        catalog_chars = len("\n".join(web_entries)) + len("\n".join(document_entries))
        source_catalog, document_source_catalog = _fit_synthesis_catalogs(
            web_entries,
            document_entries,
            catalog_chars
            if total_budget is None or not document_entries
            else max(
                0,
                total_budget
                - max(len(audit_system), len(report_system))
                - len(question)
                - len(plan_json),
            )
            // 2,
        )
        synthesis_max_tokens = await asyncio.to_thread(
            _synthesis_max_tokens,
            run["config"].get("inferenceRequest") or {},
            (run["config"].get("budgets") or {}).get("modelTimeoutSeconds"),
        )
        beside_attachments = [
            max(audit_system, report_system, key = len),
            question,
            plan_json,
            source_catalog,
            document_source_catalog,
            _cut_messages(conversation_context),
            json.dumps(research_state, ensure_ascii = False),
        ]
        window = _prompt_char_budget(
            synthesis_max_tokens,
            _run_inference_request(run),
            published = await _published_context_length(run) if attachments or documents else None,
        )
        # The audit is written after attachments are fitted, then joins them in the report prompt.
        audit_room = int(_SYNTHESIS_AUDIT_MAX_TOKENS * _SYNTHESIS_EVIDENCE_CHARS_PER_TOKEN)
        attachment_floor = min(
            _MAX_ATTACHMENT_CHARS,
            _trimmable_budget(
                total_budget,
                max(len(audit_system), len(report_system))
                + len(question)
                + len(plan_json)
                + len(source_catalog)
                + len(document_source_catalog),
                _MAX_SYNTHESIS_EVIDENCE_CHARS,
            )
            // 2,
        )
        file_room = note_cost = 0
        if attachments or documents:
            file_room = (window or 0) - audit_room - sum(map(_prompt_cost, beside_attachments))
            note_cost = _prompt_cost(_bounded_synthesis_evidence(notes))
        attachment_text = (
            _fit_attachments(list(attachments), file_room - note_cost, attachment_floor)
            if attachments
            else ""
        )
        if (
            attachments_are_only_evidence
            and not _ATTACHMENT_WRAPPER_LINE.sub("", attachment_text).strip()
        ):
            if not (pictures and await asyncio.to_thread(_run_reads_pictures, run)):
                raise ValueError(no_evidence)
            pictures_are_only_evidence = True

        found_notes, found_catalog = notes, document_source_catalog
        texts, read_whole, cut_file, documents_cost = [], [], (), 0
        if documents:
            if window is None and _external_provider_run(_run_inference_request(run)):
                file_room = math.inf
            used = _prompt_cost(attachment_text)
            retrieved = {source.get("documentId") for source in document_sources}
            for doc_id, pages in sorted(
                documents.items(), key = lambda pair: len(_passages_text(pair[1]))
            ):
                text = _passages_text(pages)
                candidate, candidate_cost = notes, note_cost
                if doc_id in retrieved:
                    candidate = [_without_document(note, doc_id) for note in notes]
                    candidate_cost = _prompt_cost(_bounded_synthesis_evidence(candidate))
                more = _unlisted_citations(pages, found_catalog)
                cost = await self._while_active(
                    run["id"], _document_cost, text + more, _run_inference_request(run)
                )
                if used + cost <= max(file_room - candidate_cost, attachment_floor):
                    notes, note_cost = candidate, candidate_cost
                    used += cost
                    documents_cost += cost
                    texts.append(text)
                    read_whole += pages
            if documents_are_only_evidence and not texts:
                shortest = min(documents.values(), key = lambda pages: len(_passages_text(pages)))
                document_room = max(file_room - note_cost, attachment_floor) - used
                fitted, read_whole = _fit_document(
                    shortest, _passages_text(shortest), int(document_room), found_catalog
                )
                texts = [fitted] if read_whole else []
                cut_file = (shortest[0]["filename"],)
        documents_block = "\n\n".join(filter(None, texts))
        if documents_are_only_evidence and not documents_block:
            raise ValueError(no_evidence)
        if documents_block:
            if more := _unlisted_citations(read_whole, found_catalog):
                document_source_catalog = f"{found_catalog}\nCitations: {more}".lstrip()
            documents_block = _shield_untrusted(
                f"\n\n### The user's documents\nKnowledge base:\n{documents_block}"
            )
        # Budgets count a space as one unit, so this stands in for files the tokenizer priced lower.
        documents_charge = (
            " " * documents_cost if 0 < documents_cost < len(documents_block) else documents_block
        )

        made_text = made_block = ""

        def _render(evidence: str, *, pictured: bool = False) -> str:
            state = "{}" if pictured else state_json
            audit = (
                f"<untrusted_synthesis_audit_json>\n{_shield_untrusted(audit_json)}\n"
                f"</untrusted_synthesis_audit_json>\n\n"
                if audit_json is not None
                else ""
            )
            return (
                f"<conversation_context_json>\n{_shield_untrusted(context_json)}\n"
                f"</conversation_context_json>\n\n"
                f"<research_question>\n{_shield_untrusted(question)}\n</research_question>\n\n"
                f"{attachments_block}{made_block}"
                f"<approved_plan>\n{_shield_untrusted(plan_json)}\n</approved_plan>\n\n"
                f"<source_catalog>\n{_shield_untrusted(source_catalog) or '(no web sources gathered)'}\n"
                f"</source_catalog>\n\n"
                f"{_document_catalog_block(evidence)}"
                f"<untrusted_research_state_json>\n{_shield_untrusted(state)}\n"
                f"</untrusted_research_state_json>\n\n{audit}"
                f"<untrusted_evidence>\n{_shield_untrusted(evidence)}{documents_block}\n"
                f"</untrusted_evidence>{language_prompt}"
            )

        def _messages(system_text: str, evidence: str) -> list[dict]:
            nonlocal made_text, made_block
            made_block = ""
            system = {"role": "system", "content": system_text}
            user = {"role": "user", "content": _render(evidence)}
            if not made:
                return [system, user]
            prompt = "" if attachments else _ATTACHMENTS_PROMPT
            charged = user["content"].replace(documents_block, documents_charge, 1)
            used = "".join((system["content"], prompt, charged))
            chars = 3 * len(used) - 2 * len(used.encode("ascii", "ignore"))
            room = max(
                min((window or 0) - _prompt_cost(used), _MAX_MADE_FILES_CHARS),
                _trimmable_budget(total_budget, chars, _MAX_ATTACHMENT_CHARS),
            )
            made_text = _fit_attachments(
                [("Files saved in this chat, as they are now:", *made)], room, 0
            )
            if len(made_text) < min(_MIN_SYNTHESIS_EVIDENCE_CHARS, sum(map(len, made))):
                return [system, user]
            made_block = (
                f"<user_attachments>\n{_shield_untrusted(made_text)}\n</user_attachments>\n\n"
            )
            system["content"] += prompt
            user["content"] = _render(evidence)
            return [system, user]

        def _attachments_block() -> str:
            if not attachment_text:
                return ""
            return (
                f"<user_attachments>\n{_shield_untrusted(attachment_text)}\n</user_attachments>\n\n"
            )

        attachments_block = _attachments_block()

        def _shorten_attachments(messages: list[dict], evidence: str) -> bool:
            """Some scripts, rate limits and slow machines need less than the window."""
            nonlocal attachment_text, attachments_block, made_block
            if made_block:
                logger.warning("research.made_files_dropped run_id=%s", run["id"], exc_info = True)
                made.clear()
                made_block = ""
                messages[1]["content"] = _render(evidence)
                return True
            if documents_are_only_evidence and len(read_whole) > 1:
                nonlocal documents_block, documents_charge, cut_file
                half = len(read_whole) // 2
                last, dropped = read_whole[half - 1 : half + 1]
                del read_whole[half:]
                split = last["documentId"] == dropped["documentId"]
                cut_file = (last["filename"],) if split else ()
                documents_block = _shield_untrusted(
                    "\n\n### The user's documents\nKnowledge base:\n" + _passages_text(read_whole)
                )
                documents_charge = documents_charge[: len(documents_block)]
                messages[1]["content"] = _render(evidence)
                return True
            if attachment_floor <= 0 or len(attachment_text) <= attachment_floor:
                return False
            logger.warning(
                "research.attachments_shortened run_id=%s chars=%s",
                run["id"],
                len(attachment_text),
                exc_info = True,
            )
            attachment_text = _bounded_synthesis_evidence(list(attachments), attachment_floor)
            attachments_block = _attachments_block()
            messages[1]["content"] = _render(evidence)
            return True

        def _present(evidence: str) -> list[dict]:
            included = getattr(evidence, "included", ())
            return [
                source
                for source in document_sources
                if source.get("kind") == "mcp" or _passage_id(source) in included
            ] + read_whole

        def _document_catalog_block(evidence: str) -> str:
            whole = set(map(_document_source_citation, read_whole))
            room, listed = len(found_catalog), []
            for citation in dict.fromkeys(map(_document_source_citation, _present(evidence))):
                if citation not in whole:
                    room -= len(citation) + 1
                    if room < 0:
                        continue
                listed.append(citation)
            entries = _shield_untrusted("\n".join(listed))
            return (
                f"<document_source_catalog>\n{entries or '(no document sources gathered)'}\n"
                f"</document_source_catalog>\n\n"
            )

        def _drop_documents(
            messages: list[dict], evidence: str, payloads: list[dict], scaffold: str
        ) -> str:
            nonlocal notes, documents_block, documents_charge, document_source_catalog
            logger.warning("research.documents_dropped run_id=%s", run["id"], exc_info = True)
            fixed = (
                len(scaffold)
                - len(documents_charge)
                - len(document_source_catalog)
                + len(found_catalog)
            )
            fitted, _ = _fit_synthesis_context(
                found_notes,
                payloads,
                fixed,
                _run_inference_request(run),
                expand = False,
            )
            document_source_catalog = found_catalog
            notes, documents_block, documents_charge = found_notes, "", ""
            read_whole.clear()
            messages[1]["content"] = _render(fitted)
            return fitted

        def _shorten_evidence(
            messages: list[dict],
            evidence: str,
            payloads: list[dict],
            scaffold: str,
            refused: Exception | None = None,
        ) -> str:
            shorter, _ = _fit_synthesis_context(
                notes, payloads, len(scaffold), _run_inference_request(run), expand = False
            )
            if len(shorter) >= len(evidence):
                return evidence
            logger.warning(
                "research.evidence_shortened run_id=%s chars=%s",
                run["id"],
                len(evidence),
                exc_info = refused,
            )
            messages[1]["content"] = _render(shorter)
            return shorter

        async def _stream_with_pictures(messages: list[dict], evidence: str, **kwargs: Any):
            from core.inference.orchestrator import routed_slot
            from core.scheduled_tasks.scheduler import serving_model_reads_pictures

            nonlocal included_evidence
            included_evidence = evidence
            while pictures:
                routed = routed_slot.set(await asyncio.to_thread(_kept_slot, run))
                try:
                    if not serving_model_reads_pictures():
                        break
                    await self._while_active(
                        run["id"], _count_pictures, pictures, self._cancel_event(run["id"])
                    )
                    # Re-read: the model can be loaded or changed between audit and report.
                    loaded = _prompt_char_budget(synthesis_max_tokens, _run_inference_request(run))
                    if loaded is not None:
                        loaded += len(documents_block) - len(documents_charge)
                    shown, included_evidence = _with_pictures(
                        messages, pictures, notes, evidence, loaded, _render
                    )
                    if shown is messages:
                        break
                    return await self._stream_completion(run, shown, **kwargs)
                except (RunCancelled, LeaseLost, ModelOutputIdleTimeout):
                    raise
                except Exception as exc:
                    logger.warning("research.pictures_refused run_id=%s", run["id"], exc_info = True)
                    # Some engines take one picture per message.
                    one_left = len(pictures) > 1 and not isinstance(exc, httpx.ReadTimeout)
                    if pictures_are_only_evidence and not one_left:
                        raise
                    pictures[:] = pictures[-1:] if one_left else []
                finally:
                    routed_slot.reset(routed)
                await self._check_active(run["id"])
            if pictures_are_only_evidence and kwargs["phase"] != "synthesis_audit":
                raise ValueError(no_evidence)
            included_evidence = evidence
            return await self._stream_completion(run, messages, **kwargs)

        audit_scaffold = (
            audit_system
            + attachments_block
            + documents_charge
            + question
            + plan_json
            + source_catalog
            + document_source_catalog
        )
        audit_evidence_text, [audit_state_json] = _fit_synthesis_context(
            notes,
            [research_state],
            len(audit_scaffold),
            _run_inference_request(run),
            fixed_cost = _prompt_cost(audit_scaffold),
        )
        audit_conversation_context = _fit_conversation_context(
            conversation_context,
            _trimmable_budget(
                total_budget,
                len(audit_scaffold) + len(audit_evidence_text) + len(audit_state_json),
                _MAX_CONTEXT_PROMPT_COST,
            ),
        )
        context_json, state_json = audit_conversation_context, audit_state_json
        audit_json, language_prompt = None, ""
        included_evidence = audit_evidence_text
        audit_messages = _messages(audit_system, audit_evidence_text)
        while True:
            try:
                (
                    audit_response,
                    audit_reasoning,
                    _audit_finish_reason,
                    _audit_usage,
                ) = await _stream_with_pictures(
                    audit_messages,
                    audit_evidence_text,
                    json_mode = True,
                    report_progress = False,
                    phase = "synthesis_audit",
                    max_tokens = _SYNTHESIS_AUDIT_MAX_TOKENS,
                    enable_thinking = False,
                )
                break
            except (RunCancelled, LeaseLost):
                raise
            except Exception as exc:
                if documents_block and not documents_are_only_evidence:
                    audit_evidence_text = _drop_documents(
                        audit_messages, audit_evidence_text, [research_state], audit_scaffold
                    )
                else:
                    refused_evidence = audit_evidence_text
                    audit_evidence_text = _shorten_evidence(
                        audit_messages, refused_evidence, [research_state], audit_scaffold, exc
                    )
                    if audit_evidence_text == refused_evidence and not _shorten_attachments(
                        audit_messages, audit_evidence_text
                    ):
                        raise
            await self._check_active(run["id"])
        synthesis_audit: dict[str, Any] = {}
        for candidate in (audit_response, audit_reasoning):
            if not candidate.strip():
                continue
            try:
                synthesis_audit = _normalize_synthesis_audit(
                    _parse_json_object(candidate),
                    {source["url"] for source in sources},
                    _allowed_document_citations(_present(included_evidence)),
                )
                if synthesis_audit:
                    break
            except (ValueError, json.JSONDecodeError):
                continue
        language_prompt = await asyncio.to_thread(
            _language_prompt, run, question, "the whole report", report = True
        )
        report_scaffold = (
            report_system
            + language_prompt
            + attachments_block
            + documents_charge
            + question
            + plan_json
            + source_catalog
            + document_source_catalog
        )
        evidence_room = (
            _prompt_char_budget(synthesis_max_tokens, _run_inference_request(run)) or 0
        ) - _prompt_cost(report_scaffold + conversation_context)
        if (
            _loaded_context_length(_run_inference_request(run)) or 0
        ) <= _LONG_EVIDENCE_ABOVE_TOKENS:
            evidence_room = 0
        evidence_text, [synthesis_audit_json, synthesis_state_json] = _fit_synthesis_context(
            notes,
            [synthesis_audit, research_state],
            len(report_scaffold),
            _run_inference_request(run),
            evidence_room,
            _prompt_cost(report_scaffold),
        )
        beside_history = [
            report_system,
            language_prompt,
            question,
            plan_json,
            source_catalog,
            document_source_catalog,
            evidence_text,
            synthesis_audit_json,
            synthesis_state_json,
        ]
        report_room = None
        if window is not None:
            # Files were fitted by cost; for the rest, 3 bytes of UTF-8 are about one token.
            beside_bytes = sum(len(part.encode("utf-8", "replace")) for part in beside_history)
            report_room = window - _prompt_cost(attachments_block + documents_charge) - beside_bytes
        synthesis_conversation_context = _fit_conversation_context(
            conversation_context,
            _trimmable_budget(
                total_budget,
                len(report_scaffold)
                + len(evidence_text)
                + len(synthesis_audit_json)
                + len(synthesis_state_json),
                _MAX_CONTEXT_PROMPT_COST,
            ),
            report_room,
        )
        context_json, state_json = synthesis_conversation_context, synthesis_state_json
        audit_json = synthesis_audit_json
        included_evidence = evidence_text
        synthesis_messages = _messages(report_system, evidence_text)

        def _delivered(draft: str) -> str:
            """What the reader would get: a model out of budget pads with citations validation drops."""
            read_ids = {source["documentId"] for source in read_whole}
            covered = Counter(
                source.get("documentId")
                for source in document_sources
                if source.get("documentId") in inventory
                and source.get("documentId") not in read_ids
                and (snippet := (source.get("snippet") or "").rstrip())
                and not snippet.endswith("[Evidence truncated]")
                and _passage_id(source) in getattr(included_evidence, "complete", ())
            )
            return _with_partly_read_note(
                _with_not_opened_note(
                    _validate_report(draft, sources, _present(included_evidence)),
                    [site for site in not_opened if site not in opened],
                ),
                sources,
                unread,
                *(
                    name
                    for i, name in enumerate(attachments.values())
                    if i not in getattr(attachment_text, "full_notes", ())
                ),
                *cut_file,
                *(
                    name
                    for text, name in made.items()
                    if made_block and text not in made_text and os.path.basename(name) in draft
                ),
                searched = [
                    name
                    for doc_id, (name, count) in inventory.items()
                    if doc_id not in read_ids and covered[doc_id] < count
                ],
            )

        def _keep_draft(
            report: str,
            finish_reason: str | None,
            reason: str = "",
        ) -> None:
            """Keep the best report reached, so a later failure can still publish it."""
            if not reason and finish_reason == "length":
                # Without the token count, which only a call reaching its own end reports.
                reason = _synthesis_length_limit_error(
                    None, requested_max_tokens = 0, inference = _run_inference_request(run)
                ).rstrip(".")
            text = _delivered(report).strip()
            draft = _ReportDraft(
                text, finish_reason in _NATURAL_FINISH_REASONS and bool(text), reason
            )
            kept = self._report_drafts.get(account_key(run["id"]))
            if kept is None or (draft.whole, len(draft.text)) >= (kept.whole, len(kept.text)):
                self._report_drafts[account_key(run["id"])] = draft

        def _keep_partial(content: str, reasoning: str, finish_reason: str | None) -> None:
            """Keep a cut-off stream's text past the final-report boundary; above it is analysis."""
            draft = (
                _report_after_boundary(content, _REPORT_BOUNDARY_MARKER)
                or _report_after_boundary(reasoning, _REPORT_BOUNDARY_MARKER)
                or ""
            )
            _keep_draft(draft, finish_reason)

        while True:
            try:
                (
                    report,
                    synthesis_reasoning,
                    synthesis_finish_reason,
                    synthesis_usage,
                ) = await _stream_with_pictures(
                    synthesis_messages,
                    evidence_text,
                    phase = "synthesis",
                    max_tokens = synthesis_max_tokens,
                    on_partial = _keep_partial,
                )
                break
            except (RunCancelled, LeaseLost):
                raise
            except Exception as exc:
                timed_out = isinstance(exc, httpx.ReadTimeout)
                if isinstance(exc, ModelOutputIdleTimeout):
                    raise
                if synthesis_max_tokens > _SYNTHESIS_MAX_TOKENS and not timed_out:
                    # Connection refusals of a raised budget can't be enumerated; failing would discard a finished run.
                    logger.warning(
                        "research.synthesis_budget_refused run_id=%s budget=%s",
                        run["id"],
                        synthesis_max_tokens,
                        exc_info = True,
                    )
                    synthesis_max_tokens = _SYNTHESIS_MAX_TOKENS
                elif documents_block and not documents_are_only_evidence:
                    evidence_text = _drop_documents(
                        synthesis_messages,
                        evidence_text,
                        [synthesis_audit, research_state],
                        report_scaffold,
                    )
                else:
                    refused_evidence = evidence_text
                    evidence_text = _shorten_evidence(
                        synthesis_messages,
                        refused_evidence,
                        [synthesis_audit, research_state],
                        report_scaffold,
                        exc,
                    )
                    if evidence_text == refused_evidence and not _shorten_attachments(
                        synthesis_messages, evidence_text
                    ):
                        raise
            await self._check_active(run["id"])
        asked_back = (
            follows_assistant and synthesis_finish_reason != "length" and _asks_back(report)
        )
        report = _select_synthesis_report(report, synthesis_reasoning)
        # Before the checks below, which can fail once the report already exists.
        _keep_draft(report, synthesis_finish_reason)
        await self._check_active(run["id"])
        truncation_notice = ""
        if asked_back or _synthesis_needs_recovery(report, synthesis_finish_reason):
            if synthesis_finish_reason == "length" and _completion_hit_context_wall(
                synthesis_usage,
                requested_max_tokens = synthesis_max_tokens,
                inference = _run_inference_request(run),
            ):
                # A request that fits can still leave no room for the report.
                evidence_text = _shorten_evidence(
                    synthesis_messages,
                    evidence_text,
                    [synthesis_audit, research_state],
                    report_scaffold,
                )
            recovery_reason = (
                "exhausted its output budget"
                if synthesis_finish_reason == "length"
                else "did not return a safely identifiable final report"
            )
            prior_evidence = included_evidence
            recovery_messages = [
                {
                    **synthesis_messages[0],
                    "content": (
                        synthesis_messages[0]["content"]
                        + f"\nThe previous synthesis {recovery_reason}. Write the report "
                        "directly without exposing analysis or reconstructing source URLs. Copy "
                        "citation titles and URLs only from the supplied catalogs. Begin with the "
                        "required final-report boundary on its own line."
                    ),
                },
                synthesis_messages[1],
            ]
            recovery_max_tokens = await self._while_active(
                run["id"],
                _resolve_max_tokens,
                synthesis_max_tokens,
                _run_inference_request(run),
                recovery_messages,
            )
            try:
                (
                    recovered_report,
                    recovery_reasoning,
                    recovery_finish_reason,
                    recovery_usage,
                ) = await _stream_with_pictures(
                    recovery_messages,
                    evidence_text,
                    phase = "synthesis_recovery",
                    max_tokens = synthesis_max_tokens,
                    enable_thinking = False,
                    on_partial = _keep_partial,
                )
            except (RunCancelled, LeaseLost):
                raise
            except Exception:
                # Failing discards the draft being rescued; its larger prompt may be refused where the first fit.
                logger.warning(
                    "research.synthesis_recovery_failed run_id=%s budget=%s",
                    run["id"],
                    synthesis_max_tokens,
                    exc_info = True,
                )
                await self._check_active(run["id"])
                recovered_report, recovery_reasoning = "", ""
                recovery_finish_reason, recovery_usage = None, None
            synthesis_reasoning += recovery_reasoning
            recovered = _select_synthesis_report(recovered_report, recovery_reasoning)
            # An asked-back draft may be a whole report that ends in a question, so only a longer retry replaces it.
            comparable_recovered = _delivered(recovered)
            recovery_evidence = included_evidence
            included_evidence = prior_evidence
            comparable_report = _delivered(report)
            included_evidence = recovery_evidence
            recovered_whole = (
                bool(comparable_recovered)
                and recovery_finish_reason in _NATURAL_FINISH_REASONS
                and not asked_back
            )
            take_recovery = recovered_whole or len(comparable_recovered) >= len(comparable_report)
            requested_max_tokens = recovery_max_tokens
            discarded = synthesis_usage if take_recovery else recovery_usage
            await asyncio.to_thread(_count_undelivered, run, discarded)
            if take_recovery:
                report = recovered
                synthesis_finish_reason = recovery_finish_reason
                synthesis_usage = recovery_usage
            else:
                included_evidence = prior_evidence
                requested_max_tokens = await self._while_active(
                    run["id"],
                    _resolve_max_tokens,
                    synthesis_max_tokens,
                    _run_inference_request(run),
                    synthesis_messages,
                )
            _keep_draft(report, synthesis_finish_reason)
            await self._check_active(run["id"])
            if report and synthesis_finish_reason == "length":
                truncation_notice = _synthesis_length_limit_error(
                    synthesis_usage,
                    requested_max_tokens = requested_max_tokens,
                    inference = _run_inference_request(run),
                ).rstrip(".")
        delivered = _delivered(report)
        if not delivered:
            await asyncio.to_thread(_count_undelivered, run, synthesis_usage)
            raise ValueError(
                "Local model returned no safely identifiable final report. Disable thinking or "
                "use a compatible chat template and retry."
            )
        # Notice goes above, after the validators, which must only ever see what the model wrote.
        _keep_draft(report, synthesis_finish_reason, truncation_notice)
        report = delivered
        if truncation_notice:
            report = _report_under_notice(report, "Incomplete report.", f"{truncation_notice}.")
        reasoning = await asyncio.to_thread(db.get_reasoning_text, run["id"])
        if synthesis_reasoning and synthesis_reasoning not in reasoning:
            reasoning += synthesis_reasoning
        # Renew ownership before syncing the discoverable chat message; a restarted worker can safely overwrite it.
        renewed = await asyncio.to_thread(db.heartbeat, run["id"], self.worker_id)
        if not renewed:
            await self._check_active(run["id"])
            raise LeaseLost()
        listed = {(source.get("documentId"), source.get("page")) for source in document_sources}
        shown = [page for page in read_whole if _document_source_citation(page) in report]
        named = {source.get("documentId") for source in [*document_sources, *shown]}
        for _, pages in groupby(read_whole, lambda page: page["documentId"]):
            first = next(pages)
            if first["documentId"] not in named:
                shown.append(first)
        for source in shown:
            if (source["documentId"], source["page"]) not in listed:
                written = await asyncio.to_thread(
                    db.upsert_document_source, run["id"], 0, source, self.worker_id
                )
                await self._check_worker_write(run["id"], written)
        await asyncio.to_thread(
            _update_assistant,
            run,
            report,
            "completed",
            sources,
            reasoning,
            self.worker_id,
        )
        report_usage = await asyncio.to_thread(_report_usage, run, synthesis_usage)
        actual_status = await self._finish_terminal(
            run["id"], "completed", None, report, report_usage
        )
        if actual_status is None:
            raise LeaseLost()
        run = await asyncio.to_thread(db.get_run, run["id"])
        if actual_status == "cancelled" and not _run_moved_on(run, research_attempt):
            await asyncio.to_thread(_update_assistant, run, "Research cancelled.", "cancelled")


def retire_account_research(account) -> None:
    for supervisor in tuple(_supervisors):
        for key, event in list(supervisor._cancel_events.items()):
            if (isinstance(key, str) and account.is_owner) or (
                isinstance(key, tuple) and key[0] == account.account_id
            ):
                event.set()
