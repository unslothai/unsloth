#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Repeatable real-model evaluation for Generative UI.

Runs the ten natural-language prompts from the integration brief through a live
Studio backend and records whether a tool call was produced, whether its payload
was accepted, whether the reply fell back to ASCII or a code block, and how long
the first interface took.

    set UNSLOTH_E2E_AUTH_TOKEN=...
    python scripts/openui_eval.py --reps 3 --out openui-eval.jsonl

The model must be selected in Studio through a connection; pass --provider and
--model, or set UNSLOTH_E2E_PROVIDER / UNSLOTH_E2E_MODEL.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

VISUAL_PROMPTS = [
    "Compare the VRAM requirements of 7B, 14B, 32B and 70B models using a bar chart.",
    "Visualize training loss over ten epochs using sample data.",
    "Build an interactive GPU memory calculator with adjustable parameter count and quantization.",
    "Create a dashboard comparing five programming languages.",
    "Make an interactive monthly budget calculator.",
    "Create a questionnaire to help configure LoRA training.",
    "Show a visual comparison of FP16, INT8 and INT4 quantization.",
    "Create a form for configuring local model inference.",
]
TEXT_PROMPTS = [
    "Explain what LoRA is.",
    "Write a Python function that reverses a string.",
]
PROMPTS = VISUAL_PROMPTS + TEXT_PROMPTS
MODE = (
    "Generative UI is enabled. Call render_openui whenever the user asks to compare values, "
    "visualize data or a trend, explore data, calculate something they can adjust, configure "
    "an option set, fill in a questionnaire, track progress, or see a visual explanation. "
    "Treat those as visual requests even when the user does not mention a chart, tool or "
    "interface. Never answer one with ASCII art, box drawing, a fenced code block or a plain "
    "Markdown table when render_openui is available. Answer definitions, ordinary explanations, "
    "code and conversation in Markdown without calling it."
)


def post_stream(
    base: str,
    token: str,
    body: dict,
    timeout: float = 900,
):
    request = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data = json.dumps(body).encode(),
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + token,
            "X-Unsloth-Events": "1",
        },
    )
    return urllib.request.urlopen(request, timeout = timeout)


def evaluate_one(base: str, token: str, body: dict) -> dict:
    started = time.time()
    first_tool_at = None
    text: list[str] = []
    reasoning: list[str] = []
    tool_starts: list[dict] = []
    tool_ends: list[dict] = []
    saw_done = False
    error = ""
    try:
        with post_stream(base, token, body) as response:
            buffer = b""
            while True:
                chunk = (
                    response.read1(65536) if hasattr(response, "read1") else response.read(65536)
                )
                if not chunk:
                    break
                buffer += chunk
                while b"\n\n" in buffer:
                    frame, buffer = buffer.split(b"\n\n", 1)
                    for line in frame.decode("utf-8", "replace").splitlines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            saw_done = True
                            continue
                        try:
                            event = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        if "error" in event:
                            error = str(event["error"])[:500]
                            continue
                        kind = event.get("type")
                        if kind == "tool_start":
                            if first_tool_at is None:
                                first_tool_at = time.time() - started
                            tool_starts.append(event)
                        elif kind == "tool_end":
                            tool_ends.append(event)
                        else:
                            choices = event.get("choices") or []
                            delta = choices[0].get("delta") if choices else None
                            if delta:
                                if delta.get("content"):
                                    text.append(delta["content"])
                                if delta.get("reasoning_content"):
                                    reasoning.append(delta["reasoning_content"])
    except urllib.error.HTTPError as exc:
        error = exc.read().decode("utf-8", "replace")[:500]
    duration = time.time() - started
    final_text = "".join(text)
    failures = [
        end.get("result", "") for end in tool_ends if str(end.get("result", "")).startswith("Error")
    ]
    server_accepted = any(
        str(end.get("result", "")).startswith("OpenUI program passed") for end in tool_ends
    )
    ascii_substitute = "\u2588" in final_text or (
        "```" in final_text and any(word in final_text for word in ("GB", "tok", "loss"))
    )
    return {
        "tool_calls": len(tool_starts),
        "server_accepted": server_accepted,
        "invalid_payload": bool(failures),
        "failure_reasons": failures,
        "ascii_or_code_substitute": ascii_substitute,
        "first_ui_seconds": round(first_tool_at, 2) if first_tool_at is not None else None,
        "duration_seconds": round(duration, 1),
        "answer_head": final_text.strip()[:280],
        "reasoning_head": "".join(reasoning).strip()[:280],
        "error": error,
        "saw_done": saw_done,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base", default = os.environ.get("UNSLOTH_E2E_BASE_URL", "http://127.0.0.1:8889")
    )
    parser.add_argument("--provider", default = os.environ.get("UNSLOTH_E2E_PROVIDER", ""))
    parser.add_argument("--model", default = os.environ.get("UNSLOTH_E2E_MODEL", "qwen4"))
    parser.add_argument("--reps", type = int, default = 3)
    parser.add_argument("--max-tokens", type = int, default = 8192)
    parser.add_argument("--temperature", type = float, default = 0.6)
    parser.add_argument("--out", default = "openui-eval.jsonl")
    parser.add_argument("--only", default = "", help = "comma-separated prompt indexes, 1-based")
    args = parser.parse_args()

    token = os.environ.get("UNSLOTH_E2E_AUTH_TOKEN", "")
    if not token:
        print("UNSLOTH_E2E_AUTH_TOKEN is required.", file = sys.stderr)
        return 2
    selected = (
        [int(part) for part in args.only.split(",") if part.strip()]
        if args.only
        else list(range(1, len(PROMPTS) + 1))
    )
    rows: list[dict] = []
    with open(args.out, "w", encoding = "utf-8") as out:
        for index in selected:
            prompt = PROMPTS[index - 1]
            for rep in range(1, args.reps + 1):
                body = {
                    "model": args.model,
                    "messages": [
                        {"role": "system", "content": "You are a helpful assistant. " + MODE},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "temperature": args.temperature,
                    "top_p": 0.95,
                    "max_tokens": args.max_tokens,
                    "enable_tools": True,
                    "enabled_tools": ["render_openui"],
                    "run_tools_locally": True,
                    "permission_mode": "auto",
                    "max_tool_calls_per_message": 3,
                    "auto_heal_tool_calls": True,
                    "nudge_tool_calls": False,
                }
                if args.provider:
                    body["provider_id"] = args.provider
                row = {
                    "index": index,
                    "rep": rep,
                    "prompt": prompt,
                    "expect_ui": index <= len(VISUAL_PROMPTS),
                    "model": args.model,
                    **evaluate_one(args.base, token, body),
                }
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii = False) + "\n")
                out.flush()
                print(
                    f"[{index}.{rep}] tool={row['tool_calls']} accepted={row['server_accepted']} "
                    f"ascii={row['ascii_or_code_substitute']} first={row['first_ui_seconds']}s "
                    f"err={bool(row['error'] or row['failure_reasons'])}",
                    flush = True,
                )
    visual = [row for row in rows if row["expect_ui"]]
    ordinary = [row for row in rows if not row["expect_ui"]]
    print("\nSUMMARY")
    if visual:
        ok = sum(1 for row in visual if row["server_accepted"])
        print(f"server acceptance: {ok}/{len(visual)} ({100 * ok / len(visual):.0f}%)")
        times = [row["first_ui_seconds"] for row in visual if row["first_ui_seconds"] is not None]
        if times:
            print(f"first UI tool event median: {statistics.median(times):.2f}s")
        print(f"ASCII/code fallback: {sum(1 for row in visual if row['ascii_or_code_substitute'])}")
    if ordinary:
        unnecessary = sum(1 for row in ordinary if row["tool_calls"])
        print(f"unnecessary UI calls: {unnecessary}/{len(ordinary)}")
    print(f"rows written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
