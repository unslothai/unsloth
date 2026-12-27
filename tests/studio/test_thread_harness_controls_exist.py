# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _en_catalog import en_string  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
THREAD_TSX = REPO / "studio" / "frontend" / "src" / "components" / "assistant-ui" / "thread.tsx"
HARNESSES = (
    "tests/studio/playwright_heavy_thread.py",
    "tests/studio/playwright_thread_weight.py",
    "tests/studio/probe_dismiss_guard.py",
)


def _component_body(tsx: str, name: str) -> str | None:
    match = re.search(rf"^(?:const {name}\b[^\n]*=>\s*\{{|function {name}\()", tsx, re.M)
    if not match:
        return None
    end = tsx.find("\n}", match.end())
    return tsx[match.start() : end if end != -1 else len(tsx)]


def _assistant_bar_source(tsx: str) -> str:
    """A whole-file search would also match the user bar."""
    seen: dict[str, str] = {}
    queue = ["AssistantActionBar"]
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        body = _component_body(tsx, name)
        if body is None:
            continue
        seen[name] = body
        queue.extend(re.findall(r"<([A-Z][A-Za-z0-9]*)\b(?!\.)", body))
    assert "AssistantActionBar" in seen, "could not find AssistantActionBar in thread.tsx"
    return "\n".join(seen.values())


def _asked_for() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    buttons: dict[str, set[str]] = {}
    items: dict[str, set[str]] = {}
    for rel in HARNESSES:
        text = (REPO / rel).read_text(encoding = "utf-8")
        buttons[rel] = set(re.findall(r"\bactionButton\(\s*[\"']([^\"']+)[\"']\s*\)", text))
        items[rel] = set(re.findall(r"\.trim\(\)\s*===\s*\"([^\"]+)\"", text))
    return buttons, items


def _rendered(tsx: str) -> tuple[set[str], set[str]]:
    bar = _assistant_bar_source(tsx)
    tooltips = {en_string(key) for key in re.findall(r"tooltip=\{t\(\"([^\"]+)\"\)\}", bar)}
    # Label is the last text before the closing tag; arrow attributes break a [^>] match.
    menu_items = set()
    for body in re.findall(
        r"<ActionBarMorePrimitive\.Item\b([\s\S]*?)</ActionBarMorePrimitive\.Item>", bar
    ):
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        label = re.fullmatch(r"\{t\(\"([^\"]+)\"\)\}", lines[-1]) if lines else None
        if label:
            menu_items.add(en_string(label.group(1)))
    return tooltips, menu_items


def test_the_scan_reads_the_controls_the_harnesses_use():
    buttons, items = _asked_for()
    assert {"More"} <= buttons["tests/studio/playwright_heavy_thread.py"]
    assert {"More", "Copy"} <= buttons["tests/studio/probe_dismiss_guard.py"]
    assert "Delete" in buttons["tests/studio/playwright_heavy_thread.py"]
    assert "Delete" in buttons["tests/studio/playwright_thread_weight.py"]
    tooltips, menu_items = _rendered(THREAD_TSX.read_text(encoding = "utf-8"))
    assert {"Copy", "More", "Delete"} <= tooltips and menu_items, (
        "parsed fewer controls out of thread.tsx than the assistant bar renders; "
        "the check below would pass on nothing"
    )


def test_every_control_a_harness_asks_for_is_still_rendered():
    tooltips, menu_items = _rendered(THREAD_TSX.read_text(encoding = "utf-8"))
    buttons, items = _asked_for()
    missing = {
        rel: sorted(buttons[rel] - tooltips) + sorted(items[rel] - menu_items)
        for rel in HARNESSES
        if (buttons[rel] - tooltips) or (items[rel] - menu_items)
    }
    assert not missing, (
        f"these harnesses ask for controls the assistant action bar in thread.tsx no longer "
        f"renders as a tooltip or a More-menu item, so the action would not run: {missing}"
    )
