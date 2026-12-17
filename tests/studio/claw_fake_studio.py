# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Studio from this checkout for exercising the Claw window without a GPU or a real bot.

Runs the backend in-process with a fake Telegram Bot API, and (unless --real-model) replaces the
claw's model turn with a script that streams real-shaped frames through Studio's own collector, the
real approval gate and the real browser action slot. Test-only routes under /__test__/claw:

- POST /__test__/claw/script     {"steps": [...]}   queue the next turn's script (FIFO)
- POST /__test__/claw/telegram   {"text"} | {"photo": path} | {"press": {"message_id", "data"}}
- GET  /__test__/claw/telegram/sent?after=N         what the bot sent
- POST /__test__/claw/model      {"state": "ready" | "loading" | "none", "turn_delay": s,
  "name": id, "load_seconds": s, "load_fails": reason}
  the scripted model, how long each turn waits before its run starts, and how a load of the
  claw's configured model goes
- POST /__test__/claw/seed       {"turns", "toolCalls", "smallBytes", "big": [MB, ...], "chat"}
  a long conversation written into the claw's current thread (and a regular chat with "chat")

Script steps: {"reasoning": str}, {"text": str}, {"sleep": s},
{"tool": name, "args": {...}, "result": str, "seconds": s}, {"browser": name, "args": {...}},
{"send_file": path, "caption": str}, {"job_done": {...}}, {"call": tool, "args": {...}},
{"write": path, "image": [w, h, colour]} or {"write": path, "text": str},
{"fail": code, "message": str}.

Run it with the Studio venv's Python:
    UNSLOTH_STUDIO_HOME=$(mktemp -d) python tests/studio/claw_fake_studio.py --port 8851 \
        --frontend /tmp/dist [--paired] [--real-model]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "studio" / "backend"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tests"))

from fastapi import APIRouter, Request  # noqa: E402

TOKEN = "123456789:FAKE_token_for_the_claw_window_harness_xx"
SCRIPTS: list[list[dict]] = []
SCRIPTED_MODEL = "unsloth/Scripted-Model-GGUF"
# The scripted model's state: "ready", "loading" or "none" (POST /__test__/claw/model).
MODEL = {"state": "ready", "name": SCRIPTED_MODEL, "load_seconds": 3.0, "load_fails": ""}


def _sse(payload: dict) -> str:
    return "data: " + json.dumps(payload)


def _delta(**delta: Any) -> dict:
    return {"choices": [{"index": 0, "delta": delta}]}


async def scripted_turn(
    app,
    *,
    run_id,
    owner_subject,
    messages,
    tool_fields,
    model,
    timezone,
    cancel_event,
    timeout_s,
    extra_fields = None,
    sampling = None,
    claw_context = None,
    on_text = None,
    on_event = None,
    confirmation_rule = None,
    private_attrs = None,
):
    """engine.run_turn's stand-in: a script's frames through Studio's collector."""
    from core.claw import tools as claw_tools
    from core.claw.engine import TurnFailed, TurnResult, _partial_parts
    from core.claw.store import now_ms
    from core.scheduled_tasks.scheduler import _ToolSteps

    started = now_ms()
    if tool_fields.get("tool_choice") == "none":
        # A handoff note.
        return TurnResult(
            content = "- (scripted) The owner and the claw talked.",
            reasoning = "",
            model = SCRIPTED_MODEL,
            checkpoint = SCRIPTED_MODEL,
            gguf_variant = None,
            provider = None,
            steps = [],
            reasoning_durations = [],
            replay = {},
            started_at = started,
            finished_at = now_ms(),
        )
    script = SCRIPTS.pop(0) if SCRIPTS else _default_script(messages, claw_context)
    session_id = (extra_fields or {}).get("session_id") or ""
    steps = _ToolSteps(on_text, on_event)
    queue: asyncio.Queue = asyncio.Queue()

    async def lines():
        while True:
            line = await queue.get()
            if line is None:
                return
            yield line

    async def consume():
        async for _ in steps.relay(lines()):
            pass

    consumer = asyncio.create_task(consume())

    async def emit(payload: dict) -> None:
        await queue.put(_sse(payload))
        await asyncio.sleep(0)

    def cancelled() -> bool:
        return cancel_event.is_set()

    token = claw_tools.activate(claw_context)
    try:
        for step in script:
            if cancelled():
                raise TurnFailed("cancelled")
            if "sleep" in step:
                await _sleep(float(step["sleep"]), cancel_event)
            elif "reasoning" in step:
                for piece in _pieces(step["reasoning"]):
                    await emit(_delta(reasoning_content = piece))
                    await _sleep(0.04, cancel_event)
            elif "text" in step:
                for piece in _pieces(step["text"]):
                    await emit(_delta(content = piece))
                    await _sleep(0.04, cancel_event)
            elif "tool" in step:
                await _tool(step, emit, confirmation_rule, session_id, cancel_event, tool_fields)
            elif "browser" in step:
                await _browser(step, emit, session_id, cancel_event)
            elif "send_file" in step:
                result = claw_tools.execute(
                    "send_file", {"path": step["send_file"], "caption": step.get("caption", "")}
                )
                await _tool_frames(emit, "send_file", {"path": step["send_file"]}, result)
            elif "job_done" in step:
                result = claw_tools.execute("job_done", step["job_done"])
                await _tool_frames(emit, "job_done", step["job_done"], result)
            elif "call" in step:
                result = claw_tools.execute(step["call"], step.get("args") or {})
                await _tool_frames(emit, step["call"], step.get("args") or {}, result or "")
            elif "write" in step:
                _write_workspace_file(step["write"], step.get("image"), step.get("text"))
            elif "fail" in step:
                raise TurnFailed(step["fail"], step.get("message", "the scripted turn failed"))
        await emit({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    except TurnFailed as failure:
        await queue.put(None)
        await consumer
        failure.partial = _partial_parts(steps)
        raise
    finally:
        claw_tools.deactivate(token)
    await queue.put(None)
    await consumer
    content = steps.text
    steps.flush_reasoning()
    return TurnResult(
        content = content,
        reasoning = "",
        model = SCRIPTED_MODEL,
        checkpoint = SCRIPTED_MODEL,
        gguf_variant = None,
        provider = None,
        steps = steps.parts,
        reasoning_durations = steps.reasoning_durations,
        replay = steps.replay,
        usage = {"prompt_tokens": 1200, "completion_tokens": 80},
        started_at = started,
        finished_at = now_ms(),
        finish_reason = "stop",
    )


def _write_workspace_file(relative: str, image, text) -> None:
    """A file the turn "made": an image (width, height, colour) or text, in the workspace."""
    from core.claw import workspace

    target = Path(workspace.workspace_dir()) / relative
    target.parent.mkdir(parents = True, exist_ok = True)
    if image:
        from PIL import Image, ImageDraw

        width, height, colour = image
        canvas = Image.new("RGB", (width, height), colour)
        draw = ImageDraw.Draw(canvas)
        for x in range(0, width, max(1, width // 12)):
            draw.line(
                [(x, height), (x + width // 12, height - (x * 7) % height)],
                fill = "white",
                width = 4,
            )
        canvas.save(target)
    else:
        target.write_text(text or "")


def _default_script(messages: list[dict], context) -> list[dict]:
    if context is not None and context.kind != "chat":
        return [
            {"reasoning": "Checking what the job asks for."},
            {
                "job_done": {
                    "notify": True,
                    "message": "Scripted run: nothing changed.",
                    "state": "ok",
                }
            },
        ]
    last = messages[-1]["content"] if messages else ""
    if isinstance(last, list):
        last = " ".join(str(p.get("text") or "") for p in last if isinstance(p, dict))
    said = str(last).split("\n", 1)[-1].strip()[:200]
    return [
        {"reasoning": "The owner wrote something; answer briefly."},
        {"text": f"(scripted) You said: {said}"},
    ]


def _pieces(text: str) -> list[str]:
    words = text.split(" ")
    return [word + (" " if index < len(words) - 1 else "") for index, word in enumerate(words)]


async def _sleep(seconds: float, cancel_event) -> None:
    from core.claw.engine import TurnFailed
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if cancel_event.is_set():
            raise TurnFailed("cancelled")
        await asyncio.sleep(min(0.05, deadline - time.monotonic()))


async def _tool_frames(emit, name: str, args: dict, result: str) -> None:
    call_id = f"call_{uuid.uuid4().hex[:8]}"
    await emit(
        {"type": "tool_start", "tool_name": name, "tool_call_id": call_id, "arguments": args}
    )
    await emit({"type": "tool_end", "tool_name": name, "tool_call_id": call_id, "result": result})


async def _tool(step, emit, rule, session_id, cancel_event, tool_fields) -> None:
    """A tool call, through the real approval gate when the claw's rule asks."""
    from state.tool_approvals import (
        begin_tool_decision,
        decision_reason,
        denied_tool_message,
        new_approval_id,
        note_host_access,
        wait_tool_decision,
    )
    from state.tool_policy import confirmation_override, needs_tool_confirmation

    name, args = step["tool"], step.get("args") or {}
    token = confirmation_override.set(rule)
    try:
        ask = needs_tool_confirmation(
            confirm_tool_calls = bool(tool_fields.get("confirm_tool_calls")),
            bypass_permissions = tool_fields.get("permission_mode") == "full",
            permission_mode = tool_fields.get("permission_mode"),
            name = name,
            arguments = args,
        )
    finally:
        confirmation_override.reset(token)
    call_id = f"call_{uuid.uuid4().hex[:8]}"
    approval_id = new_approval_id() if ask else ""
    slot = begin_tool_decision(session_id, approval_id) if ask else None
    if ask:
        note_host_access(approval_id, name, args)
    await emit(
        {
            "type": "tool_start",
            "tool_name": name,
            "tool_call_id": call_id,
            "arguments": args,
            "approval_id": approval_id,
            "awaiting_confirmation": bool(ask),
        }
    )
    if ask:
        decision = await asyncio.to_thread(wait_tool_decision, slot, approval_id, cancel_event)
        if decision == "deny":
            text = denied_tool_message(decision_reason(slot))
            await emit(
                {"type": "tool_end", "tool_name": name, "tool_call_id": call_id, "result": text}
            )
            return
        await emit(
            {
                "type": "tool_approved",
                "tool_name": name,
                "tool_call_id": call_id,
                "approval_id": approval_id,
            }
        )
    await _sleep(float(step.get("seconds", 0.6)), cancel_event)
    await emit(
        {
            "type": "tool_end",
            "tool_name": name,
            "tool_call_id": call_id,
            "result": step.get("result", "ok"),
        }
    )


async def _browser(step, emit, session_id, cancel_event) -> None:
    """A browser tool call, through the real action slot the Claw window answers."""
    from core.inference.browser_agent import execute_browser_tool

    name, args = step["browser"], step.get("args") or {}
    call_id = f"call_{uuid.uuid4().hex[:8]}"
    loop = asyncio.get_running_loop()
    await emit(
        {"type": "tool_start", "tool_name": name, "tool_call_id": call_id, "arguments": args}
    )

    def output(payload) -> None:
        frame = {"type": "tool_output", "tool_name": name, "tool_call_id": call_id, **payload}
        asyncio.run_coroutine_threadsafe(emit(frame), loop).result(timeout = 10)

    result = await asyncio.to_thread(
        execute_browser_tool,
        name,
        args,
        cancel_event = cancel_event,
        output_callback = output,
        session_id = session_id,
        timeout = 120,
    )
    await emit({"type": "tool_end", "tool_name": name, "tool_call_id": call_id, "result": result})


def _test_router(fake):
    router = APIRouter()

    @router.post("/__test__/claw/script")
    async def queue_script(request: Request):
        body = await request.json()
        SCRIPTS.append(list(body.get("steps") or []))
        return {"queued": len(SCRIPTS)}

    @router.post("/__test__/claw/telegram")
    async def telegram(request: Request):
        body = await request.json()
        if "press" in body:
            update = fake.press(int(body["press"]["message_id"]), body["press"]["data"])
        elif "photo" in body:
            update = fake.inject_photo(body["photo"], body.get("caption", ""))
        else:
            update = fake.inject_text(body["text"])
        return {"update": update}

    @router.post("/__test__/claw/model")
    async def model_state(request: Request):
        body = await request.json()
        MODEL["state"] = body.get("state", "ready")
        MODEL["turn_delay"] = float(body.get("turn_delay", 0))
        # What a load of the claw's configured model does: how long it takes, and whether it fails.
        for key in ("name", "load_seconds", "load_fails"):
            if key in body:
                MODEL[key] = body[key]
        return MODEL

    @router.get("/__test__/claw/telegram/sent")
    async def sent(after: int = 0):
        return {"sent": fake.sent_after(after)}

    @router.post("/__test__/claw/seed")
    async def seed(request: Request):
        body = await request.json()
        return await asyncio.to_thread(_seed_history, request.app, body)

    return router


def _seed_history(app, body: dict) -> dict:
    """A long conversation written straight into the claw's current thread (and, with
    "chat": true, into a regular chat thread too): "turns" owner messages, each answered with
    tool calls whose results are mostly small and, for "big" (sizes in MB), very large."""
    import random

    from core.claw.service import get_service
    from storage import studio_db

    turns = int(body.get("turns", 188))
    calls = int(body.get("toolCalls", 898))
    big = [float(size) for size in body.get("big", [])]
    small = int(body.get("smallBytes", 5000))
    rng = random.Random(int(body.get("seed", 7)))
    words = (
        "alpha beta gamma delta request response build cache index module status error "
        "warning commit branch report value table column runtime memory thread socket"
    ).split()

    def prose(size: int) -> str:
        lines, total, number = [], 0, 0
        while total < size:
            number += 1
            line = f"{number:06d} " + " ".join(rng.choice(words) for _ in range(12))
            lines.append(line)
            total += len(line) + 1
        return "\n".join(lines)[:size]

    service = get_service(app)
    claw_thread = service.conversation.ensure_thread()
    threads = [claw_thread]
    if body.get("chat"):
        chat_thread = str(uuid.uuid4())
        now = int(time.time() * 1000)
        studio_db.upsert_chat_thread(
            {
                "id": chat_thread,
                "title": "Long tool conversation",
                "modelType": "base",
                "modelId": SCRIPTED_MODEL,
                "createdAt": now,
                "updatedAt": now,
                "archived": False,
            }
        )
        threads.append(chat_thread)
    per_turn = [calls // turns + (1 if index < calls % turns else 0) for index in range(turns)]
    # The big results land on evenly spread turns, the largest nearest the end.
    big_turns = {
        turns - 1 - index * max(1, turns // max(1, len(big))): size
        for index, size in enumerate(sorted(big, reverse = True))
    }
    start = int(time.time() * 1000) - turns * 60_000
    plan = []
    for index in range(turns):
        parts: list[dict] = [{"type": "reasoning", "text": prose(2500)}]
        for call in range(per_turn[index]):
            size = small
            if call == 0 and index in big_turns:
                size = int(big_turns[index] * 1_000_000)
            args = {"command": f"cat logs/run-{index}-{call}.txt"}
            parts.append(
                {
                    "type": "tool-call",
                    "toolCallId": f"call_{index}_{call}:{uuid.uuid4()}",
                    "toolName": "terminal",
                    "args": args,
                    "argsText": json.dumps(args),
                    "result": prose(rng.randint(size // 2, size) if size == small else size),
                }
            )
        parts.append({"type": "text", "text": f"Turn {index + 1}: " + prose(1500)})
        plan.append((index, parts))
    sizes = {}
    for thread_id in threads:
        parent, rows = None, []
        for index, parts in plan:
            at = start + index * 60_000
            user_id, reply_id = str(uuid.uuid4()), str(uuid.uuid4())
            rows.append(
                {
                    "id": user_id,
                    "threadId": thread_id,
                    "parentId": parent,
                    "role": "user",
                    "content": [{"type": "text", "text": f"Owner message {index + 1}"}],
                    "createdAt": at,
                }
            )
            rows.append(
                {
                    "id": reply_id,
                    "threadId": thread_id,
                    "parentId": user_id,
                    "role": "assistant",
                    "content": parts,
                    "metadata": {
                        "generationRunId": f"claw-seed-{uuid.uuid4()}",
                        "generationStatus": "completed",
                        "generationSettled": True,
                        "serverManaged": True,
                    },
                    "createdAt": at + 1000,
                }
            )
            parent = reply_id
        studio_db.sync_chat_messages(thread_id, rows, return_rows = False)
        sizes[thread_id] = sum(len(json.dumps(row["content"])) for row in rows)
    return {
        "clawThread": claw_thread,
        "chatThread": threads[1] if len(threads) > 1 else None,
        "messages": 2 * turns,
        "contentBytes": sizes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type = int, default = 8851)
    parser.add_argument("--frontend", required = True)
    parser.add_argument("--paired", action = "store_true", help = "a bot token and a paired owner")
    parser.add_argument("--real-model", action = "store_true", help = "keep the real model turn")
    args = parser.parse_args()
    if args.port == 8849:
        raise SystemExit("Port 8849 is reserved.")
    if not os.environ.get("UNSLOTH_STUDIO_HOME"):
        raise SystemExit("Set UNSLOTH_STUDIO_HOME to a fresh directory.")

    from _fake_telegram_api import OWNER_ID, FakeTelegram

    fake = FakeTelegram(
        token = TOKEN, upload_dir = Path(os.environ["UNSLOTH_STUDIO_HOME"]) / "tg-uploads"
    )
    base = fake.start()
    os.environ["UNSLOTH_CLAW_TELEGRAM_API_BASE"] = base
    print(f"FAKE_TELEGRAM={base}", flush = True)

    from core.claw import config as claw_config

    if args.paired:
        config = claw_config.load_config(apply_env = False)
        config["telegram"].update(
            {"owner_user_id": OWNER_ID, "owner_chat_id": OWNER_ID, "bot_username": "fake_claw_bot"}
        )
        claw_config.save_config(config)
        claw_config.save_token(TOKEN)

    import main as studio_main

    if not args.real_model:
        from core.claw import engine
        from core.claw.models import ModelKeeper

        engine.run_turn = scripted_turn

        async def scripted_model(self):
            if MODEL["state"] == "none":
                return {
                    "ready": False,
                    "loading": False,
                    "model": None,
                    "context": None,
                    "vision": False,
                }
            return {
                "ready": MODEL["state"] == "ready",
                "loading": MODEL["state"] == "loading",
                "model": MODEL["name"],
                "variant": "Q4_K_M",
                "context": 65536,
                "vision": True,
            }

        ModelKeeper.model_state = scripted_model

        async def scripted_load(self, model):
            # Loading the claw's configured model: "loading" for a while, then ready (or failed).
            MODEL["state"], MODEL["name"] = "loading", model
            await asyncio.sleep(float(MODEL.get("load_seconds", 3)))
            if MODEL.get("load_fails"):
                MODEL["state"] = "none"
                return False, str(MODEL["load_fails"])
            MODEL["state"] = "ready"
            return True, ""

        ModelKeeper.load_model = scripted_load
        ensure_model = ModelKeeper.ensure_model

        async def slow_ensure_model(self, *args, **kwargs):
            # A turn that waits before its run starts, as a real model's checks can.
            await asyncio.sleep(MODEL.get("turn_delay", 0))
            return await ensure_model(self, *args, **kwargs)

        ModelKeeper.ensure_model = slow_ensure_model
    studio_main.app.include_router(_test_router(fake))

    import run

    run.run_server(host = "127.0.0.1", port = args.port, frontend_path = Path(args.frontend))
    print(f"STUDIO=http://127.0.0.1:{args.port}", flush = True)
    stop = threading.Event()
    try:
        while not stop.wait(3600):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        fake.stop()


if __name__ == "__main__":
    main()
