# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import logging
import os
import sys
import tempfile
import threading
import zlib

__all__ = ["counting_dropped_text", "dropped_by_template", "note_dropped_text"]

logger = logging.getLogger(__name__)

# Dataset.map workers inherit the variable and append to the file; the process that set it counts in _counted.
_COUNT_FILE = "UNSLOTH_TEMPLATE_DROPS_FILE"
_LABELS = {
    "messages": "messages",
    "system": "system messages",
    "calls": "tool calls",
    "results": "tool results",
    "tools": "tool definitions",
    "reasoning_content": "reasoning (reasoning_content)",
    "reasoning": "reasoning (reasoning)",
    "thinking": "reasoning (thinking)",
    "inline": "reasoning (<think> in the answer)",
}
_NO_THINK_BLOCK = "no_think_block"
_LONG_CHATS = "long_chats"
_REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")
_PROBE_MODULES = ("trl.chat_template_utils", "unsloth.models._trl_tool_templates")
_PROBE_FUNCTIONS = ("train_on_responses_only", "get_chat_template_parts", "_forged_marker_rule")
_probing = threading.local()
_open_files = {}
_counted = {}
_dropped = {}
_MOST_CHECKS = 64
_OWN_ARGUMENTS = frozenset((
    "conversations", "tools", "documents", "chat_template", "return_assistant_tokens_mask",
    "continue_final_message", "add_generation_prompt",
))  # fmt: skip


def _user(text):
    return {"role": "user", "content": text}


def _answer(text, **fields):
    return {"role": "assistant", "content": text, **fields}


def dropped_by_template(
    chat_template,
    render,
    options = (),
):
    def shown(
        row,
        tools = None,
        **kwargs,
    ):
        parts = [
            {
                **m,
                "content": [{"type": "text", "text": m["content"]}]
                if m["content"]
                else m["content"],
            }
            for m in row
        ]
        text = None
        for turns in (row, parts):
            try:
                text = render(
                    [turns],
                    tools = tools,
                    chat_template = chat_template,
                    **{"bos_token": "", "eos_token": "", **dict(options)},
                    **kwargs,
                )[0][0]
            except Exception:
                continue
            if "Uone" in text:
                break
        return text

    def missing(
        row,
        marker,
        tools = None,
    ):
        text = shown(row, tools)
        return text is not None and marker not in text

    chat = [_user("Uone"), _answer("Aone"), _user("Utwo"), _answer("Atwo")]
    call = {"id": "abcdefghi", "type": "function"}
    call["function"] = {"name": "Ccall", "arguments": {"city": "Rome"}}
    result = {"role": "tool", "name": "Ccall", "tool_call_id": "abcdefghi", "content": "Rone"}
    called = [_user("Uone"), _answer("", tool_calls = [call]), result, _answer("Aone")]
    schema = {"type": "object", "properties": {"city": {"type": "string"}}}
    tool = {"name": "Ttool", "description": "Tdescription", "parameters": schema}
    tool = [{"type": "function", "function": tool}]
    system = [{"role": "system", "content": "Sone"}, *chat[:2]]
    _probing.on = True
    try:
        found = {
            "messages": any(missing(chat[:2], marker) for marker in ("Uone", "Aone")),
            _LONG_CHATS: any(missing(chat, marker) for marker in ("Uone", "Aone", "Utwo", "Atwo")),
            "system": missing(system, "Sone") or missing(system, "Uone"),
            "calls": missing(called, "Rome"),
            "results": missing(called, "Rone"),
            "tools": missing(chat, "Tdescription", tool),
            **{
                name: missing([_user("Uone"), _answer("Aone", **{name: "Tone"})], "Tone")
                for name in _REASONING_FIELDS
            },
            "inline": missing([_user("Uone"), _answer("<think>\nTone\n</think>\n\nAone")], "Tone"),
            _NO_THINK_BLOCK: (shown(chat[:1], add_generation_prompt = True) or "")
            .rstrip()
            .endswith("<think>")
            and missing(chat[:2], "<think>"),
        }
    finally:
        _probing.on = False
    return frozenset(kind for kind, dropped in found.items() if dropped)


def _dropped_from(row, tools, dropped):
    kinds = {"messages"} & dropped
    questions = 0
    for turn in filter(lambda turn: isinstance(turn, dict), row):
        role = turn.get("role")
        questions += role == "user"
        if role == "system" and turn.get("content"):
            kinds.add("system")
        elif role in ("tool", "tool_results"):
            kinds.add("results")
        if turn.get("tool_calls"):
            kinds.add("calls")
    if tools:
        kinds.add("tools")
    # Templates leave out the reasoning of earlier turns on purpose.
    last = row[-1]
    fields = [name for name in _REASONING_FIELDS if last.get(name)]
    if fields:
        # The same text under a second name is not lost.
        if dropped.issuperset(fields):
            kinds.add(fields[0])
    elif "</think>" in str(last.get("content")):
        kinds.add("inline")
    else:
        kinds.add(_NO_THINK_BLOCK)
    kinds &= dropped
    if questions > 1 and _LONG_CHATS in dropped:
        kinds.add("messages")
    return kinds


def _from_a_probe():
    frame = sys._getframe(1)
    while frame is not None:
        module = frame.f_globals.get("__name__")
        if module in _PROBE_MODULES or (
            module == "unsloth_zoo.dataset_utils" and frame.f_code.co_name in _PROBE_FUNCTIONS
        ):
            return True
        frame = frame.f_back
    return False


def _row_key(row):
    """Same in every process, unlike hash(): a trainer renders again rows that a worker counted."""
    key = 0
    for turn in row:
        for value in turn.values() if isinstance(turn, dict) else (turn,):
            text = value if isinstance(value, str) else repr(value)
            key = zlib.crc32(text.encode("utf-8", "replace"), key)
    return key


def _cached_dropped(chat_template, render, arguments):
    options = tuple(
        [
            (name, value)
            for name, value in arguments.items()
            if name not in _OWN_ARGUMENTS and isinstance(value, (str, int, float, type(None)))
        ]
    )
    key = (chat_template, options)
    if key not in _dropped:
        if len(_dropped) >= _MOST_CHECKS:
            return (
                frozenset()
            )  # An option that differs per row would check the template for each row.
        _dropped[key] = dropped_by_template(chat_template, render, options)
    return _dropped[key]


def note_dropped_text(
    conversations,
    tools,
    chat_template,
    render,
    arguments = {},
):
    if not isinstance(chat_template, str):
        return
    if getattr(_probing, "on", False) or not isinstance(conversations, (list, tuple)):
        return
    path = os.environ.get(_COUNT_FILE)
    if path is None and chat_template in _warned:
        return
    rows = [
        row
        for row in conversations
        if isinstance(row, (list, tuple))
        and row
        and isinstance(row[-1], dict)
        and row[-1].get("role") == "assistant"
    ]
    if not rows:
        return
    dropped = _cached_dropped(chat_template, render, arguments)
    if not dropped:
        return
    everywhere = {"all"} if path is not None and _NO_THINK_BLOCK in dropped else set()
    if path is None:
        dropped = dropped - {_NO_THINK_BLOCK}
    found = {}
    for row in rows:
        kinds = _dropped_from(row, tools, dropped) | everywhere
        if kinds:
            found[_row_key(row)] = sys.intern(",".join(sorted(kinds)))
    if not found or _from_a_probe():
        return
    if path is None:
        if _first_worker(chat_template):
            _warned.add(chat_template)
            _warn("this chat template", dict.fromkeys(",".join(found.values()).split(",")))
        return
    pid = os.getpid()
    if (pid, path) in _counted:
        _counted[pid, path].update(found)
        return
    if (pid, path) not in _open_files:
        _open_files[pid, path] = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    lines = "".join(f"{key} {kinds}\n" for key, kinds in found.items())
    os.write(_open_files[pid, path], lines.encode())


_warned = set()


def _first_worker(chat_template):
    """Workers of one parent agree through a file: numbers go on from pool to pool, and pids get reused."""
    try:
        from multiprocess import current_process
    except ImportError:
        from multiprocessing import current_process
    if not getattr(current_process(), "_identity", ()):
        return True
    parent = os.getppid()
    try:
        import psutil
        parent = f"{parent}_{psutil.Process(parent).create_time()}"
    except Exception:
        pass
    key = zlib.crc32(chat_template.encode("utf-8", "replace"))
    try:
        path = os.path.join(tempfile.gettempdir(), f"unsloth_template_drops_{parent}_{key}")
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        return False
    except OSError:
        pass
    return True


def _warn(template, counts):
    parts = [
        _LABELS[kind] + (f" ({counts[kind]:,} chats)" if counts[kind] else "")
        for kind in _LABELS
        if kind in counts
    ]
    if parts:
        logger.warning(
            f"Unsloth: {template} leaves out text of your dataset: {', '.join(parts)}. The model is trained without "
            "it. Use a model whose chat template supports it, or set another one with get_chat_template."
        )
    total, plain = counts.get("all", 0), counts.get(_NO_THINK_BLOCK, 0)
    if plain * 2 > total:
        logger.warning(
            f"Unsloth: {plain / total:.0%} of the chats in your dataset have no reasoning, but the prompt of this "
            "model opens a <think> block. After training it may answer without closing that block. Train with reasoning in "
            "the answers, or use a model that does not think."
        )


@contextlib.contextmanager
def counting_dropped_text(model = None):
    if os.environ.get(_COUNT_FILE):
        yield
        return
    try:
        handle, path = tempfile.mkstemp(prefix = "unsloth_template_drops_")
    except OSError:
        yield
        return
    os.close(handle)
    os.environ[_COUNT_FILE] = path
    here = (os.getpid(), path)
    _counted[here] = {}
    try:
        yield
    finally:
        os.environ.pop(_COUNT_FILE, None)
        rows = _counted.pop(here)
        with contextlib.suppress(OSError, ValueError):
            with open(path, encoding = "ascii") as lines:
                for line in lines:
                    key, kinds = line.split()
                    rows[int(key)] = sys.intern(kinds)
        with contextlib.suppress(OSError):
            os.remove(path)
        counts = {}
        for kinds in rows.values():
            for kind in kinds.split(","):
                counts[kind] = counts.get(kind, 0) + 1
        if counts:
            name = model if isinstance(model, str) else ""
            name = name or getattr(getattr(model, "config", None), "_name_or_path", "")
            _warn(f"the chat template of {name or 'this model'}", counts)
