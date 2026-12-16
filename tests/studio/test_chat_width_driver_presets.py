# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""playwright_chat_width.py picks the chat width options by position, so the component's value order is its contract,
and opens one settings tab to reach the control, so that tab must still render it."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMPONENT = (
    ROOT
    / "studio"
    / "frontend"
    / "src"
    / "features"
    / "settings"
    / "components"
    / "appearance-custom-controls.tsx"
)
DRIVER = Path(__file__).resolve().parent / "playwright_chat_width.py"
SETTINGS = ROOT / "studio" / "frontend" / "src" / "features" / "settings"
EN = ROOT / "studio" / "frontend" / "src" / "i18n" / "locales" / "en.ts"


def _component_order():
    source = COMPONENT.read_text(encoding = "utf-8")
    found = re.findall(r"\(\[([^\]]*)\] as const\)\.map\(\(width\)", source)
    assert (
        len(found) == 1
    ), "the chat width options are no longer one `[...] as const` map over `width`"
    return tuple(part.strip().strip("\"'") for part in found[0].split(","))


def _driver_constant(name):
    tree = ast.parse(DRIVER.read_text(encoding = "utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is gone from playwright_chat_width.py")


def _driver_presets():
    return _driver_constant("CHAT_WIDTH_PRESETS")


def _tab_files():
    """settings-dialog.tsx lazy-loads each tab as `<id>: () => import("./tabs/<file>")`."""
    source = (SETTINGS / "settings-dialog.tsx").read_text(encoding = "utf-8")
    found = dict(re.findall(r"\b(\w+): \(\) =>\s*import\(\"\./tabs/([\w-]+)\"\)", source))
    assert "chat" in found and "appearance" in found, "the settings tab import map changed shape"
    return found


def _en_tab_label(tab_id):
    source = EN.read_text(encoding = "utf-8")
    block = re.search(r"\n    tabs: \{\n(.*?)\n    \},", source, re.S)
    assert block, "settings.tabs is gone from en.ts"
    label = re.search(rf"^\s+{tab_id}: \"([^\"]*)\",", block.group(1), re.M)
    assert label, f"en.ts has no settings.tabs.{tab_id} label"
    return label.group(1)


def test_the_driver_presets_follow_the_component_order():
    assert _component_order() == ("standard", "wide", "full")
    assert len(_driver_presets()) == len(_component_order())


def test_the_driver_opens_the_tab_that_renders_chat_width():
    tab_id, label = _driver_constant("CHAT_WIDTH_TAB")
    files = _tab_files()
    renders = [
        tab
        for tab, name in files.items()
        if "settings.appearance.custom.chatWidth.label"
        in (SETTINGS / "tabs" / f"{name}.tsx").read_text(encoding = "utf-8")
    ]
    assert renders == [
        tab_id
    ], f"the Chat width control is rendered by {renders}, the driver opens {tab_id!r}"
    assert _en_tab_label(tab_id) == label
