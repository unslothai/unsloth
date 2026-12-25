# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Interaction matrix for the long-chat gate: every interactive area x appearance mode x chat length.

The real Studio app (production build of index.html, every /api call answered in-process) opens a
seeded agent-style chat of SHORT and LONG turns. For each chat length and each appearance mode (the
default, then every window material incl. Transparent, every lens mode, glass menus off, dark; read
from the app's registries in chat-background/model.ts) one fresh page runs every AREA in turn:
typing, scrolling, each menu and dialog (Settings and its tabs and selects, command palette, search
chats, model picker, chat options, composer and tools menus, rename, API monitor, shortcuts, ...),
the browser pane, the sidebar, and the message controls (action menu, copy, reasoning and tool
blocks, code copy, source cards).

One Chromium trace covers a whole page; each area is a window between two console.timeStamp marks.
Per window: elements restyled and layout objects (deterministic counts), style / layout / paint ms on
the renderer's main thread, the longest main-thread task, and the CPU time of every browser thread
(main, compositor, raster, GPU/viz), which is where glass (backdrop-filter, blurred shadows) costs.

  (a) length: an area's elements restyled or layout objects at LONG turns over SHORT turns above
      LENGTH_RATIO (healthy: 1x; restyling the thread on open: ~LONG/SHORT x).
  (b) appearance: an area's CPU, or elements restyled, in a mode over the same area in the default
      appearance above MAX_RATIO (settings that exist only on glass compare with plain glass).
  (c) ambient: idle or reply pending, endless animations must use steps() (#24446) and no mix-blend-mode.
A failure is measured again on fresh pages before the verdict, and names the area, the mode, the
counters and the threads; for (b) the worst one is re-run with backdrop-filter, box-shadow and
filter switched off to name the property responsible.

Coverage: every popup trigger on the chat page (aria-haspopup, Radix *-trigger slots) must belong
to an area or be listed in NOT_AREAS with the reason, so a new menu, dialog or picker fails the gate
until it is measured (test_area_matrix.py does the same for keyboard shortcuts and Settings tabs).
"""

from __future__ import annotations

import functools
import http.server
import json
import os
import re
import statistics
import threading
import time
from pathlib import Path

import _appearance_coverage as cov
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "studio" / "frontend" / "src"
MODEL_TS = SRC / "features" / "chat-background" / "model.ts"
EN_TS = SRC / "i18n" / "locales" / "en.ts"
CUSTOM_TS = SRC / "features" / "settings" / "stores" / "appearance-custom-store.ts"
SHORTCUTS_TS = SRC / "features" / "settings" / "lib" / "keyboard-shortcuts.ts"
SETTINGS_STORE_TS = SRC / "features" / "settings" / "stores" / "settings-dialog-store.ts"

SHORT = int(os.environ.get("LONG_THREAD_AREAS_SHORT", "40"))
LONG = int(os.environ.get("LONG_THREAD_AREAS_LONG", "200"))
DEFAULT = {"material": "solid", "lens": "off", "menus": True, "theme": "light"}
GLASS = "liquid-3d"
# Thresholds (env overridable); see the measured table in the PR that added this.
LENGTH_RATIO = float(os.environ.get("LONG_THREAD_AREAS_LENGTH_RATIO", "2.0"))
# Counts below this many elements / layout objects at LONG turns never fail the length check.
COUNT_FLOOR = int(os.environ.get("LONG_THREAD_AREAS_COUNT_FLOOR", "3000"))
# Paint and main-thread CPU, long over short chat (the cheapest long reading over the median short one,
# each from the first reading and its rechecks):
# fails over TIME_LENGTH_RATIO AND over TIME_LENGTH_FLOOR_MS more (TIME_LENGTH_CPU_FLOOR_MS for CPU). A short reading below
# TIME_BASE_FLOOR_MS counts as that, so a near-free area cannot make a large ratio.
TIME_LENGTH_RATIO = float(os.environ.get("LONG_THREAD_AREAS_TIME_LENGTH_RATIO", "2.5"))
# Blocking. A first reading at LONG turns carries 100-250 ms of work spilled over from the areas run
# before it (chat_row_menu 404-518 ms first, 178-268 on a fresh page), so a cell over the limit is
# measured again on fresh pages at both lengths and judged on those. Main, 3 local gate runs: worst
# 2.1x after rechecks, 2.4x on a first reading that stayed under the limit; a menu-open script walk
# over every message (+~1 s at 200 turns) reads 2.8-3.0x after rechecks. Set
# LONG_THREAD_AREAS_LENGTH_TIME_BLOCKING=0 to report only.
LENGTH_TIME_BLOCKING = os.environ.get("LONG_THREAD_AREAS_LENGTH_TIME_BLOCKING", "1") == "1"
TIME_LENGTH_FLOOR_MS = float(os.environ.get("LONG_THREAD_AREAS_TIME_LENGTH_FLOOR_MS", "50"))
# Main-thread CPU also has to grow by this much. On 2-core GitHub runners (10 gate runs, rechecked) message-level
# actions and a few sidebar surfaces read 2.3-2.9x, up to +175 ms (sidebar_toggle 119 -> 294, tools_menu
# 99 -> 269), so a ratio alone has no margin there; a feature adding real per-interaction work over the
# thread (the synthetic menu-open walk: about +1 s) is far above this.
TIME_LENGTH_CPU_FLOOR_MS = float(
    os.environ.get("LONG_THREAD_AREAS_TIME_LENGTH_CPU_FLOOR_MS", "250")
)
TIME_BASE_FLOOR_MS = float(os.environ.get("LONG_THREAD_AREAS_TIME_BASE_FLOOR_MS", "20"))
MAX_RATIO = float(os.environ.get("LONG_THREAD_AREAS_MAX_RATIO", "4.0"))
# Also judged on CPU growth with chat length: a streamed reply restyles only its own message, so its
# element / layout counts stay flat while per-token work over the thread grows.
CPU_LENGTH = {"stream": float(os.environ.get("LONG_THREAD_AREAS_STREAM_LENGTH_RATIO", "3.0"))}
# CPU ms a mode must add on top of the ratio before it fails.
CPU_FLOOR_MS = float(os.environ.get("LONG_THREAD_AREAS_CPU_FLOOR_MS", "150"))
# Ratios are taken over at least this many ms of the base's CPU: a 20 ms click is not a fair yardstick.
CPU_BASE_FLOOR_MS = float(os.environ.get("LONG_THREAD_AREAS_CPU_BASE_FLOOR_MS", "50"))
# Idle reads 35-123 ms in the default look on one runner (load settling), so its ratios start at 100 ms;
# an endless CSS animation there fails the ambient check whatever it costs.
AREA_BASE_FLOOR_MS = {"idle": float(os.environ.get("LONG_THREAD_AREAS_IDLE_BASE_FLOOR_MS", "100"))}
RECHECKS = int(os.environ.get("LONG_THREAD_AREAS_RECHECKS", "2"))
# At most this many mode pages are measured again (each loads only its failing areas).
RECHECK_PAGES = int(os.environ.get("LONG_THREAD_AREAS_RECHECK_PAGES", "10"))
# Costs main already has, as `mode:area=ratio`, `mode:*=ratio`, `length:area=ratio` or
# `count:area=elements` (elements restyled at LONG turns, replacing the length ratio for that area).
# Ceilings, not targets: they may not rise. api_monitor's 2.5x covers Reduce motion cutting its 300 ms fade.
# message_click has none: reset() presses no Escape for disclosures (see OVER).
# glass-motion.ts no longer swaps the blur for its fill on a press: that swap and swap back cost more
# than the press's own frame or two (a bare hold read 110-170 ms in frosted / liquid-3d).
# LONG_THREAD_AREAS_KNOWN="" holds main to the plain limits.
_GLASS_MODES = ("frosted", "blurred", "liquid", GLASS)
KNOWN_DEFAULT = ",".join(f"{m}:api_monitor=2.5" for m in _GLASS_MODES)
KNOWN = os.environ.get("LONG_THREAD_AREAS_KNOWN", KNOWN_DEFAULT)

# Without this wait, a recheck's fresh-page warm-up is billed to the failing area.
QUIET_SAMPLE_MS, QUIET_SAMPLES, QUIET_SCRIPT_MS = 250, 6, 40.0
QUIET_LIMIT_MS = 20_000

# After an open or close is visible: room for its animation, so its frames are in the window.
SETTLE_MS = 60


# --- registries ---------------------------------------------------------------------------------


def parse_registry(source: str, name: str) -> list[str]:
    """String entries of `export const NAME = [ ... ] as const` in a TS module."""
    m = re.search(rf"export const {name}\s*=\s*\[(.*?)\]\s*as const", source, re.S)
    if not m:
        raise ValueError(f"{name} registry not found")
    return re.findall(r"""["']([^"']+)["']""", m.group(1))


def shortcut_ids(source: str) -> list[str]:
    m = re.search(r"export type ShortcutId\s*=(.*?);", source, re.S)
    if not m:
        raise ValueError("ShortcutId union not found")
    return re.findall(r'"([^"]+)"', m.group(1))


def modes(materials: list[str], lens_modes: list[str]) -> list[dict]:
    """Every non-default appearance mode, each with the mode it is compared with."""
    out = [{"name": "default", "base": None, "set": dict(DEFAULT)}]
    for m in materials:
        if m != DEFAULT["material"]:
            out.append({"name": m, "base": "default", "set": {**DEFAULT, "material": m}})
    on_glass = {**DEFAULT, "material": GLASS}
    for lens in lens_modes:
        if lens != DEFAULT["lens"]:
            out.append(
                {"name": f"{GLASS}+lens-{lens}", "base": GLASS, "set": {**on_glass, "lens": lens}}
            )
    out.append({"name": f"{GLASS}+menus-off", "base": GLASS, "set": {**on_glass, "menus": False}})
    # The Desktop pins its glass to a full-window title-bar frame (#24446).
    out.append(
        {"name": f"{GLASS}+desktop-frame", "base": GLASS, "set": {**on_glass, "frame": True}}
    )
    out.append({"name": "solid+dark", "base": "default", "set": {**DEFAULT, "theme": "dark"}})
    out.append({"name": f"{GLASS}+dark", "base": GLASS, "set": {**on_glass, "theme": "dark"}})
    # Costliest value of every other appearance setting (_appearance_coverage.py keeps this complete).
    for name, base, setting in (("solid", "default", DEFAULT), (GLASS, GLASS, on_glass)):
        out.append(
            {
                "name": f"{name}+custom",
                "base": base,
                "set": {**setting, "custom": dict(cov.CUSTOM_MEASURED)},
                "expect": cov.CUSTOM_EXPECT,
            }
        )
        out.append(
            {
                "name": f"{name}+motion",
                "base": base,
                "set": {**setting, "custom": dict(cov.MOTION_MEASURED)},
                "expect": cov.MOTION_EXPECT,
            }
        )
        out.append(
            {
                "name": f"{name}+wallpaper",
                "base": base,
                "set": {**setting, "wallpaper": dict(cov.WALLPAPER_MEASURED)},
                "expect": cov.WALLPAPER_EXPECT,
            }
        )
    out.append(
        {
            "name": "solid+palette",
            "base": "default",
            "set": {**DEFAULT, "palette": cov.PALETTE_MEASURED},
            "expect": [f"data-palette={cov.PALETTE_MEASURED}"],
        }
    )
    for palette in cov.PALETTE_EFFECTS:
        out.append(
            {
                "name": cov.palette_mode(palette),
                "base": "default",
                # Holiday palettes only stay on (and dress the app) in season (holiday/season.ts).
                "set": {**DEFAULT, "palette": palette, "season": "christmas"},
                "expect": [f"data-palette={palette}"],
            }
        )
    out.append(
        {
            "name": f"{GLASS}+strength-max",
            "base": GLASS,
            "set": {**on_glass, "strength": {"light": 100, "dark": 100}},
            "expect": ["--glass-strength=2.000"],
        }
    )
    return out


def app_modes() -> list[dict]:
    source = MODEL_TS.read_text(encoding = "utf-8")
    return modes(parse_registry(source, "MATERIALS"), parse_registry(source, "LENS_MODES"))


def known_limits(text: str) -> dict[tuple[str, str], float]:
    out = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        key, _, value = part.partition("=")
        mode, _, area = key.partition(":")
        out[(mode.strip(), area.strip())] = float(value)
    return out


# --- areas ---------------------------------------------------------------------------------------
# name: {open, ready, close, gone, setup, teardown, covers}
#   actions: ("key", chord) | ("click", css) | ("rclick", css) | ("hover", css) | ("js", expr) | ("type", text)
#            | ("scroll", where) | ("tabs", None) | None ; chords use Mod for Meta on macOS, Control elsewhere
#   ready / gone: ("overlay",) a new visible dialog/menu/listbox | ("overlay_gone",) | ("sel", css) | ("gone", css)
#                 | ("settle",) wait only | ("streamed", text) a streamed reply ended with text
#   setup / teardown run outside the measured window; covers: trigger keys (see trigger_key) it measures.
# "last|css": inside the last assistant message; "js|expr": an expression returning the element.
# Fixed frames at a fixed cadence, answered in-page, so every run renders the same tokens on the same clock.
STREAM_PROMPT = "Explain the scheduler buffer in detail."
# The model the stub reports resident (/api/inference/status); its chip is the model picker trigger.
STUB_MODEL = "unsloth/Qwen3-4B"
STREAM_END = "GATE-STREAM-END"
STREAM_MS = 25


def stream_frames() -> list[dict]:
    """The reply as SSE payloads: reasoning, a web search tool call, prose, a code fence, a list."""

    def delta(d: dict) -> dict:
        return {
            "id": "gate",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": STUB_MODEL,
            "choices": [{"index": 0, "delta": d, "finish_reason": None}],
        }

    words = PARA.split(" ")
    frames = [delta({"role": "assistant"})]
    frames += [
        delta({"reasoning_content": f"Step {k}: " + " ".join(words[:8]) + ". "}) for k in range(20)
    ]
    q = {"query": "scheduler buffer stream"}
    frames.append(
        {"type": "tool_start", "tool_name": "web_search", "tool_call_id": "gate_ws", "arguments": q}
    )
    frames.append(
        {"type": "tool_end", "tool_name": "web_search", "tool_call_id": "gate_ws", "result": PARA}
    )
    for para in range(3):
        frames += [
            delta({"content": " ".join(words[i : i + 4]) + " "}) for i in range(0, len(words), 4)
        ]
        frames.append(delta({"content": "\n\n"}))
    frames.append(delta({"content": "```python\n"}))
    frames += [delta({"content": line + "\n"}) for line in CODE.splitlines()]
    frames.append(delta({"content": "```\n\n"}))
    frames += [delta({"content": f"- item {k}: {PARA[:60]}\n"}) for k in range(6)]
    frames.append(delta({"content": f"\nDone. {STREAM_END}"}))
    frames.append(
        {
            "id": "gate",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": STUB_MODEL,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    )
    return frames


STREAM_TIMEOUT_MS = 30_000
AMBIENT_MS = int(os.environ.get("LONG_THREAD_AREAS_AMBIENT_MS", "2000"))
WAIT_PROMPT = "Take your time before answering."
PENDING = """() => !!document.querySelector('.aui-composer-cancel') && window.__gatePending > 0"""
AMBIENT_ALLOWED: dict[str, str] = {
    # Stepping it would visibly change the sweep.
    "generating-glint": "the Working... shimmer, only when the user turns motion on",
}
AMBIENT_AUDIT = """() => document.getAnimations().filter((a) => a.playState === 'running').flatMap((a) => {
  const fx = a.effect, el = fx && fx.target;
  if (!fx || fx.getComputedTiming().iterations !== Infinity || !(el instanceof Element)) return [];
  const cs = getComputedStyle(el, fx.pseudoElement || null);
  const names = cs.animationName.split(','), fns = cs.animationTimingFunction.split(/,(?![^(]*\\))/);
  const i = Math.max(0, names.map((n) => n.trim()).indexOf(a.animationName || ''));
  const fn = (a.animationName ? fns[i % fns.length] : fx.getTiming().easing).trim();
  let blend = cs.mixBlendMode;
  for (let e = fx.pseudoElement ? el : el.parentElement; e && blend === 'normal'; e = e.parentElement)
    blend = getComputedStyle(e).mixBlendMode;
  if (fn.startsWith('steps(') && blend === 'normal') return [];
  const where = el.tagName.toLowerCase() + (el.classList.length ? '.' + [...el.classList].slice(0, 3).join('.') : '');
  return [{ name: a.animationName || a.id || 'script', easing: fn, blend, where }];
})"""
# Polled inside the measured window: no DOM walk until the shim has sent its last frame.
STREAMED = """(end) => {
  if (!window.__gateStreamDone) return false;
  const all = document.querySelectorAll('[data-role="assistant"]');
  const a = all[all.length - 1];
  return !!a && (a.textContent || '').includes(end) && !document.querySelector('.aui-composer-cancel');
}"""

# Only near rows mount, so loaded is the aria-setsize; a thread mounted whole publishes none.
THREAD_LOADED = """(n) => {
  const rows = document.querySelectorAll('[data-role]');
  if (rows.length >= n) return true;
  const last = rows[rows.length - 1];
  return !!last && Number(last.getAttribute('aria-setsize')) >= n;
}"""

STREAM_SHIM = (
    """(([frames, ms]) => {
  const realFetch = window.fetch.bind(window);
  window.__gateStreams = 0;
  window.fetch = (input, init) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    if (!/\\/v1\\/chat\\/completions(\\?|$)/.test(url)) return realFetch(input, init);
    if (init && typeof init.body === 'string' && init.body.includes(__WAIT__)) {
      window.__gatePending = (window.__gatePending || 0) + 1;
      const body = new ReadableStream({
        start(ctrl) {
          init.signal?.addEventListener('abort', () => {
            window.__gatePending--;
            ctrl.error(new DOMException('aborted', 'AbortError'));
          });
        },
      });
      return Promise.resolve(new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } }));
    }
    window.__gateStreams++;
    window.__gateStreamDone = false;
    const enc = new TextEncoder();
    const out = frames.map((f) => 'data: ' + JSON.stringify(f) + '\\n\\n').concat(['data: [DONE]\\n\\n']);
    let i = 0;
    const body = new ReadableStream({
      pull(ctrl) {
        return new Promise((done) => setTimeout(() => {
          if (i < out.length) ctrl.enqueue(enc.encode(out[i++]));
          else { ctrl.close(); window.__gateStreamDone = true; }
          done();
        }, ms));
      },
    });
    return Promise.resolve(new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } }));
  };
})"""
).replace("__WAIT__", json.dumps(WAIT_PROMPT))

DESKTOP_FRAME = """() => { const c = document.querySelector('[data-slot="sidebar-container"]'); if (!c) return false;
  document.documentElement.style.setProperty('--studio-custom-titlebar-height', '34px');
  c.setAttribute('data-windows-glass-frame', 'true'); return true; }"""

LAST = "last|"
CODE_COPY = "js|(() => { const a = [...document.querySelectorAll('[data-role=\"assistant\"]')].pop(); const pre = a && a.querySelector('pre'); let n = pre; while (n && n !== a && !n.querySelector('button')) n = n.parentElement; return n && n !== a ? n.querySelector('button') : null; })()"
PANE = '[aria-label="Browser tabs"]'
# Pre-#24570 builds say "New tab"; long_thread_ab.py still compares against them.
PANE_OPEN = 'button[aria-label="Open side panel"], button[aria-label="New tab"]'
PANE_CLOSE = 'button[aria-label="Close side panel"], button[aria-label="Close browser"]'


def surface_title(key: str) -> str:
    surfaces = re.search(
        r"^    surfaces: \{$(.*?)^    \},$", EN_TS.read_text(encoding = "utf-8"), re.M | re.S
    )
    return json.loads(re.search(rf'^      {key}: (".*"),$', surfaces[1], re.M)[1])


def pane_tab(key: str, *older: str) -> dict:
    """`older`: titles of earlier builds, which long_thread_ab.py still compares against."""
    names = [surface_title(key), *older]
    tab = f"{PANE} [role=\"tab\"]:is({', '.join(f'[title={json.dumps(n)}]' for n in names)})"
    return {
        "setup": ("click", PANE_OPEN),
        "open": (
            "click",
            f"js|[...document.querySelectorAll('section button')].find((b) => {json.dumps(names)}.includes(b.textContent.trim()))",
        ),
        "ready": ("sel", tab),
        "close": ("click", f'{PANE} button[aria-label="Close tab"]'),
        "gone": ("gone", tab),
        "teardown": ("click", PANE_CLOSE),
        "covers": [],
    }


AREAS: dict[str, dict] = {
    "type": {
        "open": ("type", "abcd"),
        "ready": ("settle",),
        "close": ("key", "Control+a"),
        "gone": ("settle",),
        "setup": ("click", ".aui-composer-input"),
        "teardown": ("key", "Delete"),
        "covers": [],
    },
    "thread_scroll": {
        "open": ("scroll", "thread"),
        "ready": ("settle",),
        "close": None,
        "gone": ("settle",),
        "covers": [],
    },
    "settings": {
        "open": ("key", "Mod+Comma"),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": ["Settings", "Open settings"],
    },
    # These three share one open Settings dialog ("keep": no reset before them); tabs ends on the first tab.
    "settings_tabs": {
        "setup": ("key", "Mod+Comma"),
        "open": ("tabs", None),
        "ready": ("settle",),
        "close": None,
        "gone": ("settle",),
        "covers": [],
    },
    "settings_select": {
        "keep": True,
        "open": ("click", '[role="dialog"] [role="combobox"]'),
        "ready": ("sel", '[role="listbox"]'),
        "close": ("key", "Escape"),
        "gone": ("gone", '[role="listbox"]'),
        "covers": [],
    },
    "settings_scroll": {
        "keep": True,
        "open": ("scroll", "dialog"),
        "ready": ("settle",),
        "close": None,
        "gone": ("settle",),
        "teardown": ("key", "Escape"),
        "covers": [],
    },
    "command_palette": {
        "open": ("key", "Mod+KeyP"),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": [],
    },
    "search_chats": {
        "open": ("key", "Mod+KeyK"),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": ["Search"],
    },
    "model_picker": {
        # The composer's model chip; its label reads "Model: <name>" (or "Model: Select model").
        "open": ("click", 'button[data-tour="chat-model-selector"]'),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": ["popover-trigger:Model: "],
    },
    "composer_menu": {
        "open": ("key", "Mod+Shift+Period"),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": [],
    },
    "tools_menu": {
        "open": ("click", 'button[aria-label="Tools and attachments"]'),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": ["dropdown-menu-trigger:Tools and attachments"],
    },
    "permission_menu": {
        "open": ("click", 'button[aria-label="Permission level for tool calls"]'),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": ["dropdown-menu-trigger:Permission level for tool calls"],
    },
    "chat_options": {
        "open": ("click", 'button[aria-label="Chat options"]'),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": ["dropdown-menu-trigger:Chat options"],
    },
    "chat_summary": {
        "open": ("pclick", "[data-chat-summary-trigger]"),
        "ready": ("sel", '[data-slot="activity-sidebar"]'),
        "close": ("pclick", "[data-chat-summary-trigger]"),
        "gone": ("gone", '[data-slot="activity-sidebar"]'),
        "covers": ["popover-trigger:Activity"],
    },
    "browser_pane": {
        "open": ("click", PANE_OPEN),
        "ready": ("sel", PANE),
        "close": ("click", PANE_CLOSE),
        "gone": ("gone", PANE),
        "covers": ["dropdown-menu-trigger:Open side panel"],
    },
    "pane_activity": pane_tab("activity", "Steps"),
    "pane_files": pane_tab("files"),
    "pane_side_chat": pane_tab("side"),
    "account_menu": {
        "open": ("click", 'button[aria-label="Unsloth account menu"]'),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": ["dropdown-menu-trigger:Unsloth account menu"],
    },
    "organize_chats": {
        "open": ("click", 'button[aria-label="Organize chats"]'),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": [
            "dropdown-menu-trigger:Organize chats",
            "dropdown-menu-trigger:Organize projects",
        ],
    },
    "chat_row_menu": {
        "open": ("rclick", '[data-slot="context-menu-trigger"]'),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": ["context-menu-trigger:*"],
    },
    "sidebar_sections": {
        "open": ("click", 'button[data-slot="collapsible-trigger"]'),
        "ready": ("settle",),
        "close": ("click", 'button[data-slot="collapsible-trigger"]'),
        "gone": ("settle",),
        "covers": ["collapsible-trigger:*"],
    },
    "sidebar_toggle": {
        "open": ("key", "Mod+KeyB"),
        # the sidebar's own state flips, then flips back
        "ready": ("changed", ".sidebar-peer[data-state]", "data-state"),
        "close": ("key", "Mod+KeyB"),
        "gone": ("restored", ".sidebar-peer[data-state]", "data-state"),
        "covers": [],
    },
    "run_settings": {
        "open": ("click", 'button[aria-label="Open run settings"]'),
        "ready": ("settle",),
        "close": ("click", 'button[aria-label="Close run settings"]'),
        "gone": ("settle",),
        "covers": [],
    },
    "api_monitor": {
        "open": ("key", {"mac": "Control+Shift+KeyU", "other": "Control+Alt+Shift+KeyM"}),
        "ready": ("sel", '[data-testid="api-monitor-panel"]'),
        "close": ("key", {"mac": "Control+Shift+KeyU", "other": "Control+Alt+Shift+KeyM"}),
        "gone": ("gone", '[data-testid="api-monitor-panel"]'),
        "covers": [],
    },
    "rename_chat": {
        "open": ("key", "Mod+Alt+KeyR"),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": [],
    },
    "shortcuts_dialog": {
        "open": ("key", "Mod+Slash"),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": [],
    },
    "message_menu": {
        "open": ("click", "lastbtn|More"),
        "ready": ("overlay",),
        "close": ("key", "Escape"),
        "gone": ("overlay_gone",),
        "covers": ["dropdown-menu-trigger:More"],
    },
    "message_copy": {
        "open": ("click", "lastbtn|Copy"),
        "ready": ("settle",),
        "close": None,
        "gone": ("settle",),
        "covers": [],
    },
    # A real (Playwright) click: native focus moves into the message, so the action bar's focus reveal
    # runs inside the window; the area fails if no focusin reached the message.
    "message_click": {
        "open": ("pclick", f"{LAST}p"),
        "ready": ("focusin", '[data-role="assistant"]'),
        "close": ("pclick", ".aui-composer-input"),
        "gone": ("settle",),
        "covers": [],
    },
    "reasoning_toggle": {
        "open": ("click", f'{LAST}[data-slot="reasoning-trigger"]'),
        "ready": ("settle",),
        "close": ("click", f'{LAST}[data-slot="reasoning-trigger"]'),
        "gone": ("settle",),
        "covers": ["reasoning-trigger:*"],
    },
    "tool_toggle": {
        "open": ("click", f'{LAST}[data-slot="tool-fallback-trigger"]'),
        "ready": ("settle",),
        "close": ("click", f'{LAST}[data-slot="tool-fallback-trigger"]'),
        "gone": ("settle",),
        "covers": ["tool-fallback-trigger:*"],
    },
    "code_copy": {
        "open": ("click", CODE_COPY),
        "ready": ("settle",),
        "close": None,
        "gone": ("settle",),
        "covers": [],
    },
    "source_card": {
        "open": ("hover", f'{LAST}[data-slot="hover-card-trigger"]'),
        "ready": ("sel", '[data-slot="hover-card-content"]'),
        "close": ("hover", ".aui-composer-input"),
        "gone": ("gone", '[data-slot="hover-card-content"]'),
        "covers": ["hover-card-trigger:*"],
    },
    "idle": {
        # What the previous area left running drains first, or it is billed to doing nothing.
        "setup": ("rest", 1500),
        "open": None,
        "ready": ("hold", AMBIENT_MS),
        "close": None,
        "gone": ("settle",),
        "covers": [],
    },
    # Last on purpose: it adds a turn to the thread.
    "stream": {
        "setup": ("compose", STREAM_PROMPT),
        "open": ("key", "Enter"),
        "ready": ("streamed", STREAM_END),
        "close": None,
        "gone": ("settle",),
        "covers": [],
    },
    # After stream: a stopped reply leaves the composer in a state the stream area cannot start from.
    "wait": {
        "setup": ("send", WAIT_PROMPT),
        "open": None,
        "ready": ("pending", AMBIENT_MS),
        "close": ("click", ".aui-composer-cancel"),
        "gone": ("gone", ".aui-composer-cancel"),
        "covers": [],
    },
}

# Unmeasured chat-page popup triggers, with why; a trigger in neither here nor covers fails.
NOT_AREAS = {
    "popover-trigger:Request failed": "the gate's API stub has no model runtime; this chip only shows a failed status call",
    "dropdown-menu-trigger:Open preset list": "inside the run settings panel, measured as run_settings",
    "dropdown-menu-trigger:Run settings for this model": "in the run settings sheet (mounted off screen once a model is resident), measured as run_settings",
    "dropdown-menu-trigger:Attach files or connect apps": "inside the Activity sidebar, measured as chat_summary",
    "select-trigger:Inference engine": "in the run settings sheet (mounted off screen once a model is resident), measured as run_settings",
    "message-timing-trigger:Message timing": "a hover readout on the reply the stream area streamed; the seeded turns carry no timing",
}

# Keyboard shortcuts (features/settings/lib/keyboard-shortcuts.ts): the area that measures what it
# opens, or why it opens nothing to measure. A new shortcut fails test_area_matrix.py until listed.
SHORTCUT_AREAS = {
    "openSettings": "settings",
    "openCommandPalette": "command_palette",
    "searchChats": "search_chats",
    "openComposerMenu": "composer_menu",
    "openModelPicker": "model_picker",
    "toggleSidebar": "sidebar_toggle",
    "toggleApiMonitor": "api_monitor",
    "renameChat": "rename_chat",
    "openKeyboardShortcuts": "shortcuts_dialog",
    "openChatFiles": "chat_summary",
    "newBrowserTab": "browser_pane",
    "reopenBrowserTab": "browser_pane",
    "openSidePanelActivity": "pane_activity",
    "openSidePanelPlan": "pane_activity",
    "openSidePanelFiles": "pane_files",
    "openSidePanelSideChat": "pane_side_chat",
    "toggleSidePanel": "browser_pane",
    # The editor preview opens as a browser tab (#22785): the same pane, on its internal editor page.
    "toggleEditorPreview": "browser_pane",
}
SHORTCUT_NOT_AREAS = {
    "navigation or a route change, not a surface on the chat page": [
        "newChat",
        "newTemporaryChat",
        "newStandaloneChat",
        "nextRecentlyViewedChat",
        "nextChat",
        "nextChatNeedingAttention",
        "previousRecentlyViewedChat",
        "previousChat",
        "goToRecentChat1",
        "goToRecentChat2",
        "goToRecentChat3",
        "goToRecentChat4",
        "goToRecentChat5",
        "goToRecentChat6",
        "switchToChat",
        "switchToProjects",
        "switchToHub",
        "switchToTrain",
        "switchToRecipes",
        "switchToImages",
        "switchToVideo",
        "switchToAudio",
        "switchToExport",
        "logOut",
    ],
    "a state change on the chat row or thread with no surface of its own": [
        "archiveChat",
        "markChatUnread",
        "togglePinChat",
        "selectAllChats",
        "clearChatSelection",
        "deleteSelectedChats",
        "clearAllUnreads",
        "copyChatAsMarkdown",
        "copySessionId",
        "forkChat",
        # Flips the auto read aloud setting and only shows a toast.
        "toggleAutoReadAloud",
    ],
    "needs a running model, a tool call or a device the gate does not have": [
        "approveToolRequest",
        "declineToolRequest",
        "sendMessage",
        "queueMessage",
        "steerMessage",
        "stopGeneration",
        "startDictation",
        # Read aloud needs a finished reply and a TTS engine (#24329).
        "readLastReplyAloud",
        "cycleReasoningEffort",
        "decreaseReasoningEffort",
        "increaseReasoningEffort",
        "attachFiles",
    ],
    "opens a surface measured elsewhere or one the stub cannot fill": [
        "findInPage",
        "toggleBrowserFullView",
        "openMcpServers",
        "openProjectPicker",
        "openSidePanelChanges",
    ],
}

# --- seeded chat and API stub --------------------------------------------------------------------

PARA = (
    "The scheduler drains each buffer before the next commit, so the observer sees a stable layout "
    "and the shard boundary stays aligned with the token lane. Gradient checkpoints are written per epoch."
)
CODE = "\n".join(f"def step_{k}(x):\n    return sum(v * {k} for v in range(x))\n" for k in range(6))
T0 = 1_767_225_600_000


def turn(tid: str, t: int, parent: str | None) -> list[dict]:
    """One agent turn: reasoning, a web search with six sources, a python call, prose, code, a table, math."""
    uid, aid = f"{tid}-u{t}", f"{tid}-a{t}"
    q, c = {"query": f"scheduler buffer reference {t}"}, {"code": f"print(sum(range({t + 10})))"}
    parts = [
        {"type": "reasoning", "text": f"Turn {t}. " + "\n\n".join([PARA] * 6)},
        {
            "type": "tool-call",
            "toolCallId": f"ws_{t}",
            "toolName": "web_search",
            "argsText": json.dumps(q),
            "args": q,
            "state": "result",
            "result": " ".join([PARA] * 3),
        },
        *[
            {
                "type": "source",
                "sourceType": "url",
                "id": f"src_{t}_{s}",
                "url": f"https://example{s}.org/t{t}",
                "title": f"Source {s} for turn {t}",
            }
            for s in range(6)
        ],
        {
            "type": "tool-call",
            "toolCallId": f"py_{t}",
            "toolName": "python",
            "argsText": json.dumps(c),
            "args": c,
            "state": "result",
            "result": " ".join([PARA] * 2),
        },
        {
            "type": "text",
            "text": f"Answer {t}. {PARA}\n\n```python\n# turn {t}\n{CODE}```\n\n| step | loss |\n|---|---|\n"
            f"| {t} | 0.{t % 10}4 |\n\nThe update is $\\theta_{{t+1}} = \\theta_t - \\eta g_{{{t}}}$.\n\n- {PARA[:90]}\n- {PARA[:60]}",
        },
    ]
    return [
        {
            "id": uid,
            "threadId": tid,
            "parentId": parent,
            "role": "user",
            "content": [{"type": "text", "text": f"Question {t}: {PARA}"}],
            "createdAt": T0 + 2 * t,
        },
        {
            "id": aid,
            "threadId": tid,
            "parentId": uid,
            "role": "assistant",
            "content": parts,
            "createdAt": T0 + 2 * t + 1,
        },
    ]


def thread(turns: int) -> tuple[dict, list[dict]]:
    tid = f"gate-{turns}"
    msgs, parent = [], None
    for t in range(turns):
        pair = turn(tid, t, parent)
        msgs += pair
        parent = pair[1]["id"]
    rec = {
        "id": tid,
        "title": f"Gate {turns} turns",
        "modelType": "base",
        "modelId": "unsloth/Qwen3-4B",
        "archived": False,
        "createdAt": T0,
        "updatedAt": T0 + 10_000,
    }
    return rec, msgs


class Api:
    """In-process answers for /api: the seeded thread, empty lists, 404 for the rest."""

    def __init__(self, turns: int):
        self.rec, self.msgs = thread(turns)
        tid = self.rec["id"]
        self.bodies = {
            "/api/auth/status": {
                "initialized": True,
                "requires_password_change": False,
                "login_mode": "single",
                "full_access": True,
            },
            "/api/chat/threads": {"threads": [self.rec], "has_more": False},
            f"/api/chat/threads/{tid}": self.rec,
            f"/api/chat/threads/{tid}/messages": {"messages": self.msgs},
            f"/api/chat/threads/{tid}/forks": {"forks": []},
            "/api/chat/projects": {"projects": []},
            "/api/chat/pins": {"pins": []},
            "/api/models/list": {"models": [], "default_models": []},
            "/api/models/loras": {"loras": [], "outputs_dir": "/out"},
            "/api/hub/local": {"models": []},
            "/api/hub/hidden-models": {"hidden": []},
            "/api/settings/pinned-models": {"pinned": []},
            # Without version and chat_only, the Train row spins for the run and costs grow with the
            # chat.
            "/api/health": {
                "status": "healthy",
                "version": "2026.11.1",
                "device_type": "linux",
                "chat_only": False,
                "hardware_detecting": False,
            },
            "/api/inference/status": {
                "active_model": STUB_MODEL,
                "model_identifier": STUB_MODEL,
                "is_vision": False,
                "is_gguf": False,
            },
            "/api/chat/settings": {"settings": {}},
            "/api/rag/knowledge-bases": {"knowledgeBases": [], "ragAvailable": True},
        }

    def handle(self, route) -> None:
        req = route.request
        path = urlparse(req.url).path
        if path == "/api/chat/messages:batch":
            body = {"messagesByThreadId": {self.rec["id"]: self.msgs}}
        elif req.method == "GET" and path in self.bodies:
            body = self.bodies[path]
        elif req.method == "PUT" and path.startswith(
            f"/api/chat/threads/{self.rec['id']}/messages"
        ):
            body = {}  # the streamed turn is saved; nothing reads it back
        else:
            return route.fulfill(status = 404, content_type = "application/json", body = "{}")
        route.fulfill(status = 200, content_type = "application/json", body = json.dumps(body))


class _SpaHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:  # noqa: D401
        pass

    def send_head(self):
        path = urlparse(self.path).path
        if path == "/" or not (Path(self.directory) / path.lstrip("/")).is_file():
            self.path = "/index.html"
        return super().send_head()


class AppServer(http.server.ThreadingHTTPServer):
    # The default of 5 is fewer than a page asks for at once; Windows refuses the rest and the page stays blank.
    request_queue_size = 128


def serve_app(dist: Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    server = AppServer(("127.0.0.1", 0), functools.partial(_SpaHandler, directory = str(dist)))
    threading.Thread(target = server.serve_forever, daemon = True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


# --- page side ------------------------------------------------------------------------------------

# Open surfaces; not the bare popper wrapper, which a tooltip (focus returning to a trigger) also uses.
# Expanded sections are open content, not layers Escape dismisses. Counting them made reset() press
# Escape before every area, and each key holds the glass blur (glass-motion.ts) into the next window.
DISCLOSURES = (
    "collapsible-content",
    "accordion-content",
    "reasoning-content",
    "tool-fallback-content",
    "tool-group-content",
)
OVER = (
    '[role=dialog],[role=alertdialog],[role=menu],[role=listbox],[cmdk-root],[data-slot$="-content"][data-state="open"]'
    + "".join(f':not([data-slot="{d}"])' for d in DISCLOSURES)
)
PROBE = (
    """() => {
  const OVER = '%s';
  const vis = (e) => { const r = e.getBoundingClientRect(); return r.width > 1 && r.height > 1; };
  // Polled every frame inside the measured window, so never a document-wide query: that would cost the
  // gate's own CPU in proportion to the chat. Message bodies (nearly all of a long chat) are skipped; no
  // overlay or waited-for control renders inside one (portals sit under <body>).
  const skip = { acceptNode: (e) => (e.hasAttribute('data-role') ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT) };
  const outside = (sel) => { const out = []; const w = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT, skip);
    for (let e = w.nextNode(); e; e = w.nextNode()) if (e.matches(sel)) out.push(e); return out; };
  window.__gateOverlays = () => outside(OVER).filter(vis).length;
  window.__gateVisible = (sel) => outside(sel).some(vis);
  window.__gateFrames = (n) => new Promise((r) => { let k = 0; const f = () => (++k >= n ? r() : requestAnimationFrame(f)); requestAnimationFrame(f); });
  window.__gateFocusins = [];
  document.addEventListener('focusin', (e) => window.__gateFocusins.push(e.target), true);
  window.__gateAttr = (sel, attr) => { const e = document.querySelector(sel); return e ? e.getAttribute(attr) : null; };
}"""
    % OVER
)
APPLIED = """() => {
  const root = document.documentElement;
  const cs = (sel) => { const e = document.querySelector(sel); if (!e) return null; const s = getComputedStyle(e);
    return [s.backdropFilter || s.getPropertyValue('-webkit-backdrop-filter') || 'none', s.boxShadow].join(' | '); };
  return {glass: root.getAttribute('data-glass'), clear: root.hasAttribute('data-glass-clear'),
    menus: root.hasAttribute('data-glass-menus'), dark: root.classList.contains('dark'),
    lens: document.querySelectorAll('.glass-lens, .glass-lens-copy').length,
    composer: cs('.unsloth-composer-surface'), sidebar: cs('[data-slot="sidebar-inner"]')};
}"""
TRIGGERS = """() => {
  const vis = (e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const out = {};
  for (const e of document.querySelectorAll('[aria-haspopup]:not([aria-haspopup="false"]), [data-slot$="-trigger"]')) {
    const slot = e.getAttribute('data-slot') || ('haspopup-' + e.getAttribute('aria-haspopup'));
    if (slot === 'tooltip-trigger' || !vis(e)) continue;
    const label = (e.getAttribute('aria-label') || (e.textContent || '').trim()).slice(0, 60);
    const key = slot + ':' + label;
    out[key] = (out[key] || 0) + 1;
  }
  return out;
}"""
# Returns the distance the steps actually moved (px, the jump back excluded), null without a scroller.
SCROLL = """async ([where, frames, step]) => {
  let el = null;
  if (where === 'thread') el = document.querySelector('.aui-thread-viewport');
  else { const dlg = document.querySelector('[role="dialog"]'); let room = 0;
    for (const e of dlg ? dlg.querySelectorAll('*') : []) { const r = e.scrollHeight - e.clientHeight;
      if (r > room && /(auto|scroll)/.test(getComputedStyle(e).overflowY)) { el = e; room = r; } } }
  if (!el) return null;
  const sign = where === 'thread' ? -1 : 1;
  // With Reduce motion off the thread viewport is scroll-smooth, and a smooth write reads back unmoved.
  const behavior = el.style.scrollBehavior; el.style.scrollBehavior = 'auto';
  if (where !== 'thread') el.scrollTop = 0;
  let moved = 0;
  for (let i = 0; i < frames; i++) {
    const before = el.scrollTop; el.scrollTop += sign * step; moved += Math.abs(el.scrollTop - before);
    await new Promise((r) => requestAnimationFrame(r));
  }
  if (where === 'thread') el.scrollTop = el.scrollHeight;
  el.style.scrollBehavior = behavior;
  return Math.round(moved);
}"""
# The thread scroll: SCROLL_FRAMES steps of SCROLL_STEP_PX up from the bottom, then back.
SCROLL_FRAMES, SCROLL_STEP_PX = 20, 60
SCROLL_PX = SCROLL_FRAMES * SCROLL_STEP_PX
# Every tab the Settings dialog renders, in order, then back to the first: a new tab is measured
# without a list to update. Panels are lazy and behind useDeferredValue + Suspense, so after each
# click this waits until the resolved panel itself has committed (a hidden data-settings-panel-ready
# marker rendered inside the panel's Suspense boundary in settings-dialog.tsx, so a panel still
# showing its Loading fallback has none) and did not fail; a panel that never gets there within
# TAB_READY_MS fails the area.
TABS = """async (timeoutMs) => {
  const dlg = document.querySelector('[role="dialog"]'); if (!dlg) return {count: 0, missing: [], failed: []};
  const tabs = [...dlg.querySelectorAll('button[data-testid^="settings-tab-"]')];
  const missing = [], failed = [];
  for (const tab of tabs.concat(tabs.slice(0, 1))) {
    const id = tab.getAttribute('data-testid').slice('settings-tab-'.length);
    tab.click();
    const deadline = performance.now() + timeoutMs;
    let ready = false;
    while (performance.now() < deadline) {
      await window.__gateFrames(1);
      if (dlg.querySelector('[data-settings-panel-failed]')) { failed.push(id); break; }
      if (dlg.querySelector(`[data-settings-panel-ready="${id}"]`)) { ready = true; break; }
    }
    if (!ready && !failed.includes(id)) missing.push(id);
    await window.__gateFrames(2);
  }
  return {count: tabs.length, missing, failed};
}"""
FIND = """(spec) => {
  // The target is kept by reference: a document-wide lookup would cost in proportion to the chat.
  if (window.__gateTarget) window.__gateTarget.removeAttribute('data-gate-target');
  window.__gateTarget = null;
  const vis = (e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  let el = null;
  if (spec.startsWith('js|')) el = (0, eval)(spec.slice(3));
  else if (spec.startsWith('lastbtn|')) { const a = [...document.querySelectorAll('[data-role="assistant"]')].pop();
    el = a ? [...a.querySelectorAll('button')].filter((b) => vis(b) && ((b.getAttribute('aria-label') || b.textContent || '').trim() === spec.slice(8))).pop() : null; }
  else if (spec.startsWith('last|')) { const a = [...document.querySelectorAll('[data-role="assistant"]')].pop();
    el = a ? [...a.querySelectorAll(spec.slice(5))].filter(vis).pop() : null; }
  else el = [...document.querySelectorAll(spec)].filter(vis).pop();
  if (!el) return false;
  // Instant: the thread viewport is scroll-smooth, so a plain scrollIntoView animates and returns while the
  // target is still moving; a trusted pointer action then lands wherever the target has got to.
  el.setAttribute('data-gate-target', ''); window.__gateTarget = el; el.scrollIntoView({block: 'nearest', behavior: 'instant'});
  return true;
}"""
# The target must hold still and be hit at its centre: the floating composer can cover a row scrolled in from
# below. Only an occluded target is re-centred, so a clear one adds no scroll to the measured window.
STEADY = """async () => {
  const el = window.__gateTarget;
  if (!el) return false;
  const frame = () => new Promise((r) => requestAnimationFrame(() => r()));
  const still = async () => {
    let last = '', same = 0;
    for (let i = 0; i < 120 && same < 3; i++) {
      await frame();
      const r = el.getBoundingClientRect();
      const k = `${Math.round(r.x)},${Math.round(r.y)},${Math.round(r.width)},${Math.round(r.height)}`;
      same = k === last ? same + 1 : 0; last = k;
    }
  };
  const hit = () => { const r = el.getBoundingClientRect(); const t = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2); return !!t && (t === el || el.contains(t)); };
  await still();
  if (!hit()) { el.scrollIntoView({block: 'center', behavior: 'instant'}); await still(); }
  return hit();
}"""
CLICK = """(right) => {
  const el = window.__gateTarget; const r = el.getBoundingClientRect();
  const at = {bubbles: true, cancelable: true, composed: true, clientX: r.x + r.width / 2, clientY: r.y + r.height / 2,
              button: right ? 2 : 0, buttons: right ? 2 : 1, pointerType: 'mouse', isPrimary: true, view: window};
  el.dispatchEvent(new PointerEvent('pointerdown', at)); el.dispatchEvent(new MouseEvent('mousedown', at));
  el.dispatchEvent(new PointerEvent('pointerup', {...at, buttons: 0})); el.dispatchEvent(new MouseEvent('mouseup', {...at, buttons: 0}));
  if (right) el.dispatchEvent(new MouseEvent('contextmenu', at)); else el.dispatchEvent(new MouseEvent('click', {...at, buttons: 0}));
}"""
OVERRIDE = """(css) => {
  let s = document.getElementById('gate-override');
  if (!css) { if (s) s.remove(); return; }
  if (!s) { s = document.createElement('style'); s.id = 'gate-override'; document.head.append(s); }
  s.textContent = css;
}"""
OFF = {
    "backdrop-filter": "*, *::before, *::after { backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }",
    "box-shadow": "*, *::before, *::after { box-shadow: none !important; }",
    "filter": "*, *::before, *::after { filter: none !important; }",
}
HINTS = {
    "backdrop-filter": "backdrop-filter re-blurs what is behind the surface whenever anything under or inside it repaints; "
    "shrink the blurred area, keep it off surfaces over scrolling or typed content, or give the repainting children "
    "their own layer (will-change: opacity)",
    "box-shadow": "a large blurred box-shadow is re-rasterised when its surface repaints; smaller blur, a border, or "
    "isolate the repainting children in their own layer",
    "filter": "a CSS filter re-renders its whole subtree on every repaint inside it",
}
TRACE_CATS = ["toplevel", "devtools.timeline", "__metadata"]


# A Settings panel that has not committed this long after its tab was clicked fails the area.
TAB_READY_MS = int(os.environ.get("LONG_THREAD_AREAS_TAB_READY_MS", "8000"))


def settings_tabs() -> list[str]:
    """Every Settings tab the app defines; the owner session the gate uses sees all of them."""
    return parse_registry(SETTINGS_STORE_TS.read_text(encoding = "utf-8"), "SETTINGS_TABS")


def auth_token(claims: dict | None = None) -> str:
    """An unsigned token the app reads as the installation owner (account-session.ts sessionAccount):
    a string `sub` and role owner, so owner-only Settings tabs render. The stub API never checks it."""
    import base64

    body = {"exp": 9_999_999_999, "sub": "unsloth", "role": "owner", **(claims or {})}
    payload = base64.urlsafe_b64encode(json.dumps(body).encode()).decode().rstrip("=")
    return f"gate.{payload}.gate"


# Out of season the app swaps a holiday palette back to the normal theme (holiday-store.ts
# useHolidaySeason) and drops its decor, so a holiday mode always runs on Dec 20 12:00 of this year
# (season.ts phaseOn: Dec 1 - Jan 6), weeks from a phase boundary and off the fixed-greeting days.
# The clock keeps ticking; only Date moves (performance.now and timers are untouched).
CHRISTMAS_SHIM = """(() => {
  const Real = Date;
  const now = new Real();
  const offset = new Real(now.getFullYear(), 11, 20, 12).getTime() - now.getTime();
  const shifted = () => Real.now() + offset;
  // A Proxy, not a subclass: Date() called without new must still return a string.
  globalThis.Date = new Proxy(Real, {
    construct: (t, a, nt) => Reflect.construct(t, a.length ? a : [shifted()], nt),
    apply: () => new Real(shifted()).toString(),
    get: (t, p, r) => (p === "now" ? shifted : Reflect.get(t, p, r)),
  });
})"""


def material_storage(mode: dict) -> str:
    state = {
        "material": mode["material"],
        "style": mode["material"]
        if mode["material"] not in ("solid", "transparent", "macos")
        else GLASS,
        "menus": mode["menus"],
        "lens": mode["lens"],
        "scope": "all",
    }
    if mode.get("strength"):
        state["strength"] = mode["strength"]
    return json.dumps({"state": state, "version": 0})


def custom_storage(custom: dict) -> str:
    """unsloth_appearance_customization at the store's current version, so no migration rewrites it."""
    version = int(
        re.search(
            r'name: "unsloth_appearance_customization",\s*version: (\d+)',
            CUSTOM_TS.read_text(encoding = "utf-8"),
        ).group(1)
    )
    return json.dumps({"state": {"customization": custom}, "version": version})


# Seeds a wallpaper into the app's chat-background database; a reload then hydrates it like an upload.
SEED_WALLPAPER = """async (adjust) => {
  const dbs = await indexedDB.databases();
  const hit = dbs.find((d) => d.name && d.name.startsWith('unsloth-chat-background'));
  if (!hit) return 'no chat-background database';
  const canvas = new OffscreenCanvas(1600, 1000);
  const ctx = canvas.getContext('2d');
  const g = ctx.createLinearGradient(0, 0, 1600, 1000);
  g.addColorStop(0, '#3b6fd8'); g.addColorStop(0.5, '#e7a34b'); g.addColorStop(1, '#2a9d6f');
  ctx.fillStyle = g; ctx.fillRect(0, 0, 1600, 1000);
  for (let i = 0; i < 400; i++) {
    ctx.fillStyle = `hsla(${(i * 37) % 360}, 70%, ${30 + (i % 50)}%, 0.5)`;
    ctx.beginPath(); ctx.arc((i * 97) % 1600, (i * 61) % 1000, 10 + (i % 60), 0, 7); ctx.fill();
  }
  const blob = await canvas.convertToBlob({ type: 'image/png' });
  const db = await new Promise((ok, no) => { const r = indexedDB.open(hit.name); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
  await new Promise((ok, no) => {
    const tx = db.transaction('backgrounds', 'readwrite');
    tx.objectStore('backgrounds').put({ id: 'current', value: { ...adjust, blob }, sha256: null });
    tx.oncomplete = ok; tx.onerror = () => no(tx.error);
  });
  db.close();
  return 'ok';
}"""
ROOT_STATE = """() => { const r = document.documentElement; const out = {};
  for (const a of r.getAttributeNames()) out[a + (a === 'class' ? '' : '=' + r.getAttribute(a))] = 1;
  for (const c of r.classList) out[c] = 1;
  for (const a of r.getAttributeNames()) out[a] = 1;
  const v = r.style.getPropertyValue('--glass-strength').trim(); if (v) out['--glass-strength=' + v] = 1;
  return Object.keys(out); }"""


# Set by the app when its one-off syntax warm-up ends (PREWARM_DONE_MARK in grammar-prewarm.ts). That
# warm-up pauses for a second or more between steps, which looks like rest to wait_quiet.
WARM_UP_DONE = "unsloth:grammar-prewarm-done"


def wait_warm_up(page) -> bool:
    """Wait for the app's syntax warm-up to end; False if it has not at QUIET_LIMIT_MS."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    try:
        page.wait_for_function(
            "(name) => performance.getEntriesByName(name).length > 0",
            arg = WARM_UP_DONE,
            timeout = QUIET_LIMIT_MS,
        )
    except PlaywrightTimeout:
        return False
    return True


def wait_quiet(script_ms, wait) -> bool:
    """Wait for the page's own work to end; False if it is still busy at QUIET_LIMIT_MS."""
    last, calm = script_ms(), 0
    for _ in range(QUIET_LIMIT_MS // QUIET_SAMPLE_MS):
        wait(QUIET_SAMPLE_MS)
        now = script_ms()
        calm = calm + 1 if now - last < QUIET_SCRIPT_MS else 0
        last = now
        if calm == QUIET_SAMPLES:
            return True
    return False


class Page:
    """One app page at one chat length and one appearance mode."""

    full_scroll = True  # act(("scroll", "thread")) fails unless the thread moved SCROLL_PX
    scrolled = None  # px the last scroll action moved

    def __init__(self, browser, base: str, turns: int, mode: dict, settings_tabs: list[str]):
        self.browser, self.turns, self.mode, self.tabs = browser, turns, mode, settings_tabs
        self.api = Api(turns)
        self.ctx = browser.new_context(viewport = {"width": 1440, "height": 900})
        self.ctx.grant_permissions(["clipboard-read", "clipboard-write"], origin = base)
        init = {
            "unsloth_auth_token": auth_token(),
            "unsloth_auth_refresh_token": "r",
            "unsloth_window_material": material_storage(mode["set"]),
            "theme": mode["set"]["theme"],
        }
        if mode["set"].get("custom"):
            init["unsloth_appearance_customization"] = custom_storage(mode["set"]["custom"])
        if mode["set"].get("palette"):
            init["palette"] = mode["set"]["palette"]
        if mode["set"].get("season") == "christmas":
            self.ctx.add_init_script(f"{CHRISTMAS_SHIM}()")
        self.ctx.add_init_script(
            "(() => { const v = %s; for (const k in v) localStorage.setItem(k, v[k]); })()"
            % json.dumps(init)
        )
        self.ctx.add_init_script(f"{STREAM_SHIM}({json.dumps([stream_frames(), STREAM_MS])})")
        self.ctx.route(lambda url: urlparse(url).path.startswith("/api/"), self.api.handle)
        self.ctx.route(
            lambda url: not url.startswith(base), lambda route: route.fulfill(status = 204, body = "")
        )
        self.page = page = self.ctx.new_page()
        self.errors: list[str] = []
        self.last_error = ""
        self.attr_before = None
        self.focusins_before = 0
        page.on("pageerror", lambda e: self.errors.append(str(e)[:200]))

        def load():
            page.goto(
                f"{base}/chat?thread={self.api.rec['id']}", wait_until = "load", timeout = 120_000
            )
            page.wait_for_function(
                THREAD_LOADED,
                arg = 2 * turns,
                timeout = 120_000,
            )

        load()
        if mode["set"].get("frame") and not page.evaluate(DESKTOP_FRAME):
            raise RuntimeError(f"mode {mode['name']}: no sidebar container to frame")
        if mode["set"].get("wallpaper"):
            seeded = page.evaluate(SEED_WALLPAPER, mode["set"]["wallpaper"])
            if seeded != "ok":
                raise RuntimeError(f"wallpaper not seeded: {seeded}")
            load()
            if mode["set"]["wallpaper"].get("blur"):
                # Fail if the bake (artwork.tsx) never replaces the live, per-frame blur.
                try:
                    page.wait_for_function(
                        "() => { const a = [...document.querySelectorAll('.chat-wallpaper-artwork')]"
                        ".filter((e) => !e.classList.contains('glass-backdrop'));"
                        " return a.length > 0 && a.every((e) => e.hasAttribute('data-baked') && !e.style.filter); }",
                        timeout = 15_000,
                    )
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(
                        f"mode {mode['name']}: the blurred wallpaper never baked (live filter still on the artwork)"
                    ) from exc
        if mode["set"].get("season") == "christmas":
            # data-palette comes from localStorage before the app reads the clock, so wait for the
            # composer frost instead: it is written only in season, idle-deferred, and restyles all
            # of <html>, so it must land before the sweep, not inside an area's window.
            try:
                page.wait_for_function(
                    "() => ['--holiday-frost-bl', '--holiday-frost-tr'].every((v) =>"
                    " document.documentElement.style.getPropertyValue(v))",
                    timeout = 30_000,
                )
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"mode {mode['name']}: the holiday frost never applied (season not in effect)"
                ) from exc
        if mode.get("expect"):
            # A setting that did not reach the page would measure the default look and pass silently.
            want = list(mode["expect"])
            try:
                page.wait_for_function(
                    "(want) => { const r = document.documentElement;"
                    " return want.every((w) => w.startsWith('--') ? r.style.getPropertyValue(w.split('=')[0]).trim() === w.split('=')[1]"
                    " : w.includes('=') ? r.getAttribute(w.split('=')[0]) === w.split('=')[1]"
                    " : r.hasAttribute(w) || r.classList.contains(w)); }",
                    arg = want,
                    timeout = 30_000,
                )
            except Exception as exc:  # noqa: BLE001
                have = page.evaluate(ROOT_STATE)
                raise RuntimeError(
                    f"mode {mode['name']} did not apply: want {want}, <html> has {sorted(have)}"
                ) from exc
        page.evaluate(PROBE)
        page.wait_for_timeout(600)
        self.mac = page.evaluate(
            "() => /mac|iphone|ipad|ipod/i.test(`${navigator.platform || ''} ${navigator.userAgent || ''}`)"
        )
        self.applied = page.evaluate(APPLIED)
        self.hovered = False
        page.mouse.move(1435, 450)
        self.cdp = browser.new_browser_cdp_session()
        metrics = self.ctx.new_cdp_session(page)
        metrics.send("Performance.enable")
        warm = wait_warm_up(page)
        self.quiet = (
            wait_quiet(
                lambda: next(
                    1000 * m["value"]
                    for m in metrics.send("Performance.getMetrics")["metrics"]
                    if m["name"] == "ScriptDuration"
                ),
                page.wait_for_timeout,
            )
            and warm
        )
        metrics.detach()

    def close(self) -> None:
        self.ctx.close()

    def target(self):
        # A handle, not a locator: Playwright's selector engine walks the whole document (for shadow
        # roots) on every resolve, inside the measured window, at a cost that grows with the chat.
        return self.page.evaluate_handle("() => window.__gateTarget").as_element()

    def chord(self, arg) -> str:
        if isinstance(arg, dict):
            return arg["mac" if self.mac else "other"]
        return arg.replace("Mod+", "Meta+" if self.mac else "Control+")

    def act(self, action) -> bool:
        if action is None:
            return True
        kind, arg = action
        page = self.page
        if kind == "key":
            page.keyboard.press(self.chord(arg))
            return True
        if kind == "type":
            for ch in arg:
                page.keyboard.press(ch)
                page.wait_for_timeout(40)
            return True
        if kind == "compose":
            page.click(".aui-composer-input", timeout = 3_000)
            page.keyboard.insert_text(arg)
            return True
        if kind == "rest":
            page.wait_for_timeout(arg)
            return True
        if kind == "send":
            page.click(".aui-composer-input", timeout = 3_000)
            page.keyboard.insert_text(arg)
            page.keyboard.press("Enter")
            page.wait_for_function(PENDING, timeout = 6_000, polling = 50)
            return True
        if kind == "scroll":
            thread = arg == "thread"
            moved = page.evaluate(SCROLL, [arg, SCROLL_FRAMES, SCROLL_STEP_PX if thread else 40])
            self.scrolled = moved
            if moved is None:
                return False
            # A thread too short for the whole distance times idle frames, not scrolling: never a
            # reading (the WebKit leg compares the distances of its two arms instead).
            if thread and self.full_scroll and moved < SCROLL_PX - 1:
                self.last_error = f"scrolled only {moved} of {SCROLL_PX} px"
                return False
            return True
        if kind == "tabs":
            got = page.evaluate(TABS, TAB_READY_MS)
            expected = len(settings_tabs())
            problems = []
            if got["count"] < expected:
                problems.append(
                    f"only {got['count']} of {expected} Settings tabs rendered (owner session lost?)"
                )
            if got["missing"]:
                problems.append(
                    f"panel(s) never committed within {TAB_READY_MS} ms: {', '.join(got['missing'])}"
                )
            if got["failed"]:
                problems.append(
                    f"panel(s) rendered their error boundary: {', '.join(got['failed'])}"
                )
            self.last_error = "; ".join(problems)
            return not problems
        if not page.evaluate(FIND, arg):
            return False
        if kind in ("hover", "pclick") and not page.evaluate(STEADY):
            self.last_error = "target never held still and clear of overlays under its centre"
            return False
        if kind == "hover":
            self.target().hover(timeout = 3_000, force = True)
            self.hovered = True
            return True
        if kind == "pclick":
            # A trusted click (mouse move, press, native focus), for areas whose cost is the focus change.
            self.target().click(timeout = 3_000, force = True)
            self.hovered = True
            return True
        # Clicks are dispatched in the page: the pointer stays parked, so no tooltip or :hover state
        # lands in a window by chance and the counts stay deterministic.
        page.evaluate(CLICK, kind == "rclick")
        return True

    def wait(self, pred, base_overlays: int) -> bool:
        kind = pred[0]
        js = {
            "overlay": f"() => window.__gateOverlays() > {base_overlays}",
            "overlay_gone": f"() => window.__gateOverlays() <= {max(0, base_overlays - 1)} || window.__gateOverlays() === 0",
        }.get(kind)
        try:
            if js:
                self.page.wait_for_function(js, timeout = 3_000)
            elif kind == "sel":
                # A hover card waits its open delay; a busy runner adds to it.
                self.page.wait_for_function(
                    "(s) => window.__gateVisible(s)", arg = pred[1], timeout = 6_000
                )
            elif kind == "gone":
                self.page.wait_for_function(
                    "(s) => !window.__gateVisible(s)", arg = pred[1], timeout = 3_000
                )
            elif kind == "changed":
                self.page.wait_for_function(
                    "([s, a, v]) => window.__gateAttr(s, a) !== null && window.__gateAttr(s, a) !== v",
                    arg = [pred[1], pred[2], self.attr_before],
                    timeout = 3_000,
                )
            elif kind == "restored":
                self.page.wait_for_function(
                    "([s, a, v]) => window.__gateAttr(s, a) === v",
                    arg = [pred[1], pred[2], self.attr_before],
                    timeout = 3_000,
                )
            elif kind == "streamed":
                # A reply that never draws is NOT_RUN, which fails on the default page.
                self.page.wait_for_function(
                    STREAMED, arg = pred[1], timeout = STREAM_TIMEOUT_MS, polling = 50
                )
            elif kind == "hold":
                self.page.wait_for_timeout(pred[1])
                self.ambient = self.page.evaluate(AMBIENT_AUDIT)
            elif kind == "pending":
                self.page.wait_for_timeout(pred[1])
                self.ambient = self.page.evaluate(AMBIENT_AUDIT)
                if not self.page.evaluate(PENDING):
                    raise RuntimeError("the reply stopped pending inside the window")
            elif kind == "focusin":
                self.page.wait_for_function(
                    "([s, n]) => window.__gateFocusins.slice(n).some((t) => t instanceof Element && t.closest(s))",
                    arg = [pred[1], self.focusins_before],
                    timeout = 3_000,
                )
            ok = True
        except Exception:  # noqa: BLE001 - reported as a NOT_RUN area
            ok = False
        self.page.evaluate(
            "(ms) => window.__gateFrames(2).then(() => new Promise((r) => setTimeout(r, ms)))",
            SETTLE_MS,
        )
        return ok

    def reset(self) -> None:
        page = self.page
        for _ in range(3):
            if page.evaluate("() => window.__gateOverlays()") == 0:
                break
            page.keyboard.press("Escape")
            page.wait_for_timeout(150)
        if self.hovered:
            page.mouse.move(1435, 450)
            self.hovered = False

    def sweep(self, areas: list[str]) -> dict[str, dict]:
        """A failure still ends the browser-wide trace, so the next page can start its own."""
        try:
            return self._sweep(areas)
        except BaseException:
            if getattr(self, "_tracing", False):
                try:
                    self.cdp.send("Tracing.end")
                except Exception:  # noqa: BLE001 - the original error is the one to report
                    pass
                self._tracing = False
            raise

    def _sweep(self, areas: list[str]) -> dict[str, dict]:
        """Run the areas inside one trace; returns per-area status and counters."""
        page, cdp = self.page, self.cdp
        events: list = []
        done: list = []
        cdp.on("Tracing.dataCollected", lambda d: events.extend(d["value"]))
        cdp.on("Tracing.tracingComplete", lambda d: done.append(bool(d.get("dataLossOccurred"))))
        t_sweep = time.time()
        cdp.send(
            "Tracing.start",
            {
                "traceConfig": {
                    "includedCategories": TRACE_CATS,
                    # Room for a whole page (a 200-turn sweep is ~200k events); a full buffer drops
                    # events and is reported as data loss, which voids the page (TraceDataLoss).
                    "recordMode": "recordAsMuchAsPossible",
                    "traceBufferSizeInKb": TRACE_BUFFER_KB,
                },
                "transferMode": "ReportEvents",
            },
        )
        self._tracing = True
        status: dict[str, str] = {}
        walls: dict[str, float] = {}
        ambient: dict[str, list] = {}
        for name in areas:
            spec = AREAS[name]
            t_area = time.time()
            self.ambient = None
            if not spec.get("keep"):
                self.reset()
            try:
                if spec.get("setup") and not self.act(spec["setup"]):
                    status[name] = "NOT_RUN: setup control not found"
                    continue
                if spec.get("setup"):
                    self.wait(("settle",), 0)
                base = page.evaluate("() => window.__gateOverlays()")
                ready = spec["ready"]
                self.attr_before = (
                    page.evaluate("([s, a]) => window.__gateAttr(s, a)", [ready[1], ready[2]])
                    if ready[0] == "changed"
                    else None
                )
                self.focusins_before = page.evaluate("() => window.__gateFocusins.length")
                page.evaluate("(n) => console.timeStamp('gate:begin:' + n)", name)
                self.last_error = ""
                if not self.act(spec["open"]):
                    status[name] = f"NOT_RUN: {self.last_error or 'control not found'}"
                    page.evaluate("(n) => console.timeStamp('gate:end:' + n)", name)
                    continue
                opened = self.wait(spec["ready"], base)
                closed = True
                if spec.get("close"):
                    self.act(spec["close"])
                    closed = self.wait(spec["gone"], base + 1)
                page.evaluate("(n) => console.timeStamp('gate:end:' + n)", name)
                status[name] = area_status(spec, opened, closed)
                if self.ambient is not None:
                    ambient[name] = self.ambient
                if spec.get("teardown"):
                    self.act(spec["teardown"])
                    self.wait(("settle",), 0)
                walls[name] = time.time() - t_area
            except Exception as exc:  # noqa: BLE001 - an area that breaks is reported, the sweep goes on
                status[name] = f"NOT_RUN: {type(exc).__name__}: {str(exc)[:120]}"
                page.evaluate("(n) => console.timeStamp('gate:end:' + n)", name)
        t_end = time.time()
        cdp.send("Tracing.end")
        self._tracing = False
        while not done:
            page.wait_for_timeout(50)
        t_split = time.time()
        if done[0]:
            raise TraceDataLoss(f"Chromium reported trace data loss ({len(events):,} events kept)")
        counters = split_trace(events)
        self.timing = {
            "areas_s": round(t_end - t_sweep, 1),
            "collect_s": round(t_split - t_end, 1),
            "split_s": round(time.time() - t_split, 1),
            "events": len(events),
        }
        return finish_cells(areas, status, walls, counters, ambient)


# --- trace -> per-area counters --------------------------------------------------------------------


class TraceDataLoss(RuntimeError):
    """The trace of a page is incomplete; its counters cannot be trusted."""


TRACE_BUFFER_KB = int(os.environ.get("LONG_THREAD_AREAS_TRACE_BUFFER_KB", str(256 * 1024)))


def finish_cells(
    areas: list[str],
    status: dict,
    walls: dict,
    counters: dict,
    ambient: dict | None = None,
) -> dict[str, dict]:
    """Per-area result. An area the page ran but whose trace window (both marks) is missing has no
    counters to judge, so it is NOT_RUN, never an OK with zero cost."""
    out = {}
    for name in areas:
        st = status.get(name, "NOT_RUN")
        row = counters.get(name)
        if st == "OK" and not row:
            st = "NOT_RUN: its trace window is incomplete (a begin or end mark is missing)"
        out[name] = {"status": st, "wall_s": round(walls.get(name, 0.0), 2), **(row or {})}
        if ambient and name in ambient:
            out[name]["ambient"] = ambient[name]
    return out


def area_status(spec: dict, opened: bool, closed: bool) -> str:
    """OK only when the area visibly opened and, if it closes, visibly closed again."""
    if not opened:
        return f"NOT_RUN: never reached {spec['ready'][0]}"
    if not closed:
        return f"NOT_RUN: opened but never reached {spec['gone'][0]} after closing"
    return "OK"


def split_trace(events: list) -> dict[str, dict]:
    names, procs = {}, {}
    windows: dict[str, list] = {}
    for e in events:
        if e.get("ph") == "M":
            if e.get("name") == "thread_name":
                names[(e["pid"], e["tid"])] = (e.get("args") or {}).get("name", "")
            elif e.get("name") == "process_name":
                procs[e["pid"]] = (e.get("args") or {}).get("name", "")
        elif e.get("name") == "TimeStamp":
            msg = ((e.get("args") or {}).get("data") or {}).get("message") or ""
            if msg.startswith("gate:"):
                _, edge, area = msg.split(":", 2)
                windows.setdefault(area, [None, None])[0 if edge == "begin" else 1] = e["ts"]
    spans = sorted(
        (w[0], w[1], a) for a, w in windows.items() if w[0] is not None and w[1] is not None
    )
    out = {
        a: {
            "elements": 0,
            "layout_objects": 0,
            "style_ms": 0.0,
            "layout_ms": 0.0,
            "paint_ms": 0.0,
            "longest_task_ms": 0.0,
            "cpu_ms": 0.0,
            "threads": {},
        }
        for _, _, a in spans
    }

    def area_at(ts):
        for b, en, a in spans:
            if b <= ts <= en:
                return a
        return None

    for e in events:
        if e.get("ph") != "X" or "ts" not in e:
            continue
        a = area_at(e["ts"])
        if a is None:
            continue
        row, name, cat = out[a], e.get("name"), e.get("cat", "")
        thread_name = names.get((e.get("pid"), e.get("tid")), "")
        dur = e.get("dur", 0) / 1000
        if cat == "toplevel" and name in (
            "ThreadControllerImpl::RunTask",
            "RunTask",
            "ThreadPool_RunTask",
        ):
            if procs.get(e.get("pid")) == "Browser":
                continue
            ms = e.get("tdur", e.get("dur", 0)) / 1000
            row["cpu_ms"] += ms
            row["threads"][thread_name] = row["threads"].get(thread_name, 0.0) + ms
            if thread_name == "CrRendererMain":
                row["longest_task_ms"] = max(row["longest_task_ms"], dur)
        elif thread_name == "CrRendererMain":
            args = e.get("args") or {}
            if name == "UpdateLayoutTree":
                row["style_ms"] += dur
                row["elements"] += int(args.get("elementCount") or 0)
            elif name == "Layout":
                row["layout_ms"] += dur
                row["layout_objects"] += int((args.get("beginData") or {}).get("dirtyObjects") or 0)
            elif name in ("Paint", "PrePaint", "Layerize", "PaintImage"):
                row["paint_ms"] += dur
    for row in out.values():
        # The renderer's main thread alone: raster and compositor threads (busy on every frame under
        # software compositing) are noise for a "does this area do more work in a longer chat" check.
        row["main_ms"] = row["threads"].get("CrRendererMain", 0.0)
    return out


# --- matrix ---------------------------------------------------------------------------------------


# The full product (every mode x every area x both lengths) is LONG_THREAD_AREAS_FULL=1. By default,
# for CI time: every material x every area at SHORT turns; the default and glass at LONG turns; the
# settings layered on a material (lens modes, glass menus off, dark) x VARIANT_AREAS, the areas
# those settings change (the composer and its lens, menus and dialogs, scrolling, cards).
FULL = os.environ.get("LONG_THREAD_AREAS_FULL") == "1"
LONG_MODES = os.environ.get("LONG_THREAD_AREAS_LONG_MODES", "all" if FULL else f"default,{GLASS}")
VARIANT_AREAS = [
    "idle",
    "wait",
    "type",
    "thread_scroll",
    "settings",
    "settings_scroll",
    "composer_menu",
    "model_picker",
    "message_menu",
    "source_card",
]
# Two browsers: on a 4-CPU runner a third adds contention, not throughput (measured).
WORKERS = int(os.environ.get("LONG_THREAD_AREAS_WORKERS", "2"))


def is_variant(mode: dict) -> bool:
    """A setting layered on a material (lens, glass menus, theme), not a material itself."""
    return "+" in mode["name"]


def plan(
    all_modes: list[dict],
    long_modes: str = LONG_MODES,
    full: bool = FULL,
) -> list[tuple[int, dict, list[str]]]:
    """Pages to load, with the areas each runs: every mode at SHORT turns, LONG_MODES at LONG turns."""
    wanted = {m.strip() for m in long_modes.split(",")}
    longs = [m for m in all_modes if "all" in wanted or m["name"] in wanted]
    every = list(AREAS)

    def areas_for(mode):
        return every if full or not is_variant(mode) else with_deps(VARIANT_AREAS)

    return [(LONG, m, areas_for(m)) for m in longs] + [(SHORT, m, areas_for(m)) for m in all_modes]


def _run_jobs(
    browser,
    jobs,
    base: str,
    out: dict,
    log,
    started,
    page_factory = None,
) -> None:
    """Measure each job's page into `out`; any failure is recorded as that page's error, never dropped."""
    page_factory = page_factory or Page
    for turns, mode, page_areas in jobs:
        key = (turns, mode["name"])
        page = None
        for attempt in range(2):
            try:
                page = page_factory(browser, base, turns, mode, [])
                break
            except Exception as exc:  # noqa: BLE001 - one retry, then the page is reported
                if attempt:
                    out[key] = {"error": f"page did not load: {type(exc).__name__}: {exc}"[:300]}
        if page is None:
            continue
        try:
            try:
                cells = page.sweep(page_areas)
            except TraceDataLoss as exc:
                # once more on a fresh page; a second loss is reported as this page's error
                log(
                    f"  areas: {turns} turns, {mode['name']}: {exc}; measuring the page again",
                    flush = True,
                )
                try:
                    page.close()
                except Exception:  # noqa: BLE001
                    pass
                page = page_factory(browser, base, turns, mode, [])
                cells = page.sweep(page_areas)
            out[key] = {
                "cells": cells,
                "applied": page.applied,
                "errors": page.errors[:3],
                "triggers": page.page.evaluate(TRIGGERS) if key == (SHORT, "default") else None,
            }
        except Exception as exc:  # noqa: BLE001 - a broken page is a finding, not a silent gap
            out[key] = {"error": f"measuring the page failed: {type(exc).__name__}: {exc}"[:300]}
        finally:
            try:
                page.close()
            except Exception:  # noqa: BLE001 - the error above is the one to report
                pass
        busy = (
            ""
            if getattr(page, "quiet", True)
            else f", still busy {QUIET_LIMIT_MS // 1000} s after loading"
        )
        log(
            f"  areas: {turns} turns, {mode['name']} ({time.time() - started:.0f} s{busy})",
            flush = True,
        )


def _worker(
    jobs: list[tuple[int, dict, list[str]]],
    base: str,
    launch_args,
    areas: list[str],
    out: dict,
    log,
    started,
) -> None:
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args = launch_args)
            try:
                _run_jobs(browser, jobs, base, out, log, started)
            finally:
                browser.close()
    except Exception as exc:  # noqa: BLE001 - the browser itself failed: every page it owed is reported
        for turns, mode, _ in jobs:
            out.setdefault(
                (turns, mode["name"]),
                {"error": f"worker failed: {type(exc).__name__}: {exc}"[:300]},
            )


def fill_missing(out: dict, jobs) -> None:
    """Every planned page must have a result; one that has none is an error, so the gate cannot pass."""
    for turns, mode, _ in jobs:
        out.setdefault(
            (turns, mode["name"]), {"error": "no result: the worker measuring it stopped"}
        )


def measure(
    dist: Path,
    launch_args,
    areas: list[str] | None = None,
    long_modes: str = LONG_MODES,
    workers: int = WORKERS,
    log = print,
) -> dict:
    """{(turns, mode): {cells, applied, ...}} for the planned pages, in `workers` browsers."""
    areas = areas or list(AREAS)
    all_modes = app_modes()
    jobs = plan(all_modes, long_modes)
    server, base = serve_app(dist)
    started = time.time()
    out: dict = {}
    try:
        # Balanced by expected cost (areas, and a long chat at about 1.5x), heaviest first.
        shards: list[list] = [[] for _ in range(max(1, workers))]
        load = [0.0] * len(shards)
        for job in sorted(jobs, key = lambda j: -len(j[2]) * (1.5 if j[0] == LONG else 1.0)):
            k = load.index(min(load))
            shards[k].append(job)
            load[k] += len(job[2]) * (1.5 if job[0] == LONG else 1.0)
        threads = [
            threading.Thread(target = _worker, args = (sh, base, launch_args, areas, out, log, started))
            for sh in shards
            if sh
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        fill_missing(out, jobs)
        return {
            "planned": [(t, m["name"]) for t, m, _ in jobs],
            "pages": out,
            "modes": {m["name"]: m for m in all_modes},
            "areas": areas,
            "seconds": time.time() - started,
            "dist": dist,
            "launch_args": launch_args,
        }
    finally:
        server.shutdown()


def remeasure(
    result: dict,
    items: list[tuple[int, str, str]],
    log = print,
) -> None:
    """Measure (turns, mode, area) again on fresh pages, alternating with the base; keep every reading."""
    from playwright.sync_api import sync_playwright

    server, base = serve_app(result["dist"])
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args = result["launch_args"])
            try:
                by_page: dict[tuple[int, str], set] = {}
                for turns, mode, area in items:
                    parent = result["modes"][mode]["base"] or "default"
                    for name in (parent, mode):
                        by_page.setdefault((turns, name), set()).add(area)
                for _ in range(RECHECKS):
                    for (turns, name), areas in sorted(by_page.items()):
                        # A recheck only ever lowers a reading: one that cannot load or measure leaves
                        # the first verdict standing instead of ending the gate with a traceback.
                        try:
                            page = Page(browser, base, turns, result["modes"][name], [])
                        except Exception as exc:  # noqa: BLE001
                            why = f"{turns} turns, {name} did not load: {exc}"[:160]
                            log(f"  areas: recheck page {why}", flush = True)
                            continue
                        try:
                            cells = page.sweep(with_deps(areas))
                        except Exception as exc:  # noqa: BLE001
                            why = f"{turns} turns, {name} failed: {exc}"[:160]
                            log(f"  areas: recheck of {why}", flush = True)
                            continue
                        finally:
                            page.close()
                        row = result["pages"][(turns, name)]["cells"]
                        for area, cell in cells.items():
                            if area in areas:
                                row[area].setdefault("again", []).append(cell)
                log(f"  areas: rechecked {len(items)} cells", flush = True)
            finally:
                browser.close()
    finally:
        server.shutdown()


def _in_thread(fn, *args):
    """Sync Playwright cannot start inside another sync Playwright's thread (the gate's own)."""
    box: dict = {}

    def target():
        try:
            box["value"] = fn(*args)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            box["error"] = exc

    t = threading.Thread(target = target)
    t.start()
    t.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


def with_deps(wanted) -> list[str]:
    """The areas to run, in AREAS order, with the areas a "keep" area relies on (the one that opened its dialog)."""
    names = list(AREAS)
    need = set(wanted)
    for name in wanted:
        k = names.index(name)
        while AREAS[names[k]].get("keep") and k > 0:
            k -= 1
            need.add(names[k])
    return [n for n in names if n in need]


def settled(cell: dict) -> dict:
    """A cell that did not run, but ran when measured again, counts as that later reading."""
    if cell.get("status") == "OK":
        return cell
    for again in cell.get("again", []):
        if again.get("status") == "OK":
            return {**again, "again": [a for a in cell.get("again", []) if a is not again]}
    return cell


def cheapest(cell: dict, key: str) -> float:
    vals = [cell.get(key, 0.0)] + [
        c.get(key, 0.0) for c in cell.get("again", []) if c.get("status") == "OK"
    ]
    return min(vals)


def typical(cell: dict, key: str) -> float:
    """Median of the first reading and its rechecks: the yardstick a length ratio divides by. The
    cheapest short reading would let one unusually quiet sample inflate every ratio taken over it."""
    vals = [cell.get(key, 0.0)] + [
        c.get(key, 0.0) for c in cell.get("again", []) if c.get("status") == "OK"
    ]
    return statistics.median(vals)


def judge(result: dict, known: str | None = None) -> list[dict]:
    """Verdict rows: kind length / appearance / broken; `fail` set on the failing ones."""
    limits = known_limits(KNOWN if known is None else known)
    pages, out = result["pages"], []
    for (turns, mode), page in sorted(pages.items()):
        if "error" in page:
            out.append(
                {
                    "kind": "broken",
                    "turns": turns,
                    "mode": mode,
                    "area": "*",
                    "fail": True,
                    "why": page["error"],
                }
            )
    for (turns, mode), page in sorted(pages.items()):
        for area, cell in (page.get("cells") or {}).items():
            bad = [
                a
                for a in cell.get("ambient") or []
                if a["name"] not in AMBIENT_ALLOWED or a.get("blend", "normal") != "normal"
            ]
            if bad:
                out.append(
                    {
                        "kind": "ambient",
                        "turns": turns,
                        "mode": mode,
                        "area": area,
                        "fail": True,
                        "why": "; ".join(
                            f"{a['name']} on {a['where']} ({a['easing']}"
                            + (
                                f", mix-blend-mode: {a['blend']})"
                                if a.get("blend", "normal") != "normal"
                                else ")"
                            )
                            for a in bad[:4]
                        ),
                    }
                )
    for (turns, mode), page in sorted(pages.items()):
        if "cells" not in page:
            continue
        for area in result["areas"]:
            if area not in page["cells"]:
                continue
            cell = settled(page["cells"].get(area, {}))
            ok = cell.get("status") == "OK"
            if mode == "default" and not ok:
                out.append(
                    {
                        "kind": "broken",
                        "turns": turns,
                        "mode": mode,
                        "area": area,
                        "fail": True,
                        "why": f"{cell.get('status')}: the area no longer runs on the default page (renamed control or "
                        "changed predicate? update AREAS in tests/studio/_area_matrix.py)",
                    }
                )
                continue
            parent = result["modes"][mode]["base"]
            if parent is None:
                continue
            bpage = pages.get((turns, parent), {})
            if area not in bpage.get("cells", {}):
                continue
            bcell = settled(bpage.get("cells", {}).get(area, {}))
            if bcell.get("status") != "OK":
                continue
            if not ok:
                out.append(
                    {
                        "kind": "broken",
                        "turns": turns,
                        "mode": mode,
                        "area": area,
                        "fail": True,
                        "why": f"{cell.get('status')} in this mode, OK in {parent}",
                    }
                )
                continue
            limit = limits.get((mode, area), limits.get((mode, "*"), MAX_RATIO))
            mc, bc = cheapest(cell, "cpu_ms"), cheapest(bcell, "cpu_ms")
            ratio = mc / max(bc, AREA_BASE_FLOOR_MS.get(area, CPU_BASE_FLOOR_MS))
            out.append(
                {
                    "kind": "appearance",
                    "metric": "cpu_ms",
                    "turns": turns,
                    "mode": mode,
                    "base": parent,
                    "area": area,
                    "value": mc,
                    "base_value": bc,
                    "ratio": ratio,
                    "limit": limit,
                    "fail": ratio > limit and mc - bc >= CPU_FLOOR_MS,
                    "threads": cell.get("threads", {}),
                }
            )
            me, be = cell.get("elements", 0), bcell.get("elements", 0)
            r_el = me / max(be, 1)
            out.append(
                {
                    "kind": "appearance",
                    "metric": "elements",
                    "turns": turns,
                    "mode": mode,
                    "base": parent,
                    "area": area,
                    "value": me,
                    "base_value": be,
                    "ratio": r_el,
                    "limit": limit,
                    "fail": r_el > limit and me - be >= COUNT_FLOOR,
                }
            )
    for (turns, mode), page in sorted(pages.items()):
        if turns != LONG or "cells" not in page or "cells" not in pages.get((SHORT, mode), {}):
            continue
        short = pages[(SHORT, mode)]["cells"]
        for area in result["areas"]:
            if area not in page["cells"] or area not in short:
                continue
            lc, sc = settled(page["cells"].get(area, {})), settled(short.get(area, {}))
            if lc.get("status") != "OK" or sc.get("status") != "OK":
                continue
            # Time grows where counts may not (paint behind an overlay grows with the thread while style
            # and layout stay flat): paint and main-thread CPU, the cheapest long reading over the
            # median short one (a single quiet short sample cannot inflate the ratio).
            for metric, key in (("paint_ms", "paint"), ("main_ms", "cpu")):
                lv, sv = cheapest(lc, metric), typical(sc, metric)
                ratio = lv / max(sv, TIME_BASE_FLOOR_MS)
                tlimit = limits.get(
                    (f"{key}@{mode}", area), limits.get((key, area), TIME_LENGTH_RATIO)
                )
                out.append(
                    {
                        "kind": "length",
                        "metric": metric,
                        "turns": turns,
                        "mode": mode,
                        "area": area,
                        "value": lv,
                        "base_value": sv,
                        "ratio": ratio,
                        "limit": tlimit,
                        "would_fail": (
                            over := ratio > tlimit and lv - sv > length_floor_ms(metric)
                        ),
                        "fail": LENGTH_TIME_BLOCKING and over,
                    }
                )
            limit = limits.get(("length", area), LENGTH_RATIO)
            cap = limits.get(("count", area))
            if area in CPU_LENGTH:
                lv, sv = cheapest(lc, "cpu_ms"), cheapest(sc, "cpu_ms")
                ratio = lv / max(sv, CPU_BASE_FLOOR_MS)
                cpu_limit = limits.get(("length", area), CPU_LENGTH[area])
                out.append(
                    {
                        "kind": "length",
                        "metric": "cpu_ms",
                        "turns": turns,
                        "mode": mode,
                        "area": area,
                        "value": round(lv),
                        "base_value": round(sv),
                        "ratio": ratio,
                        "limit": cpu_limit,
                        "fail": ratio > cpu_limit and lv - sv >= CPU_FLOOR_MS,
                    }
                )
            for metric in ("elements", "layout_objects"):
                lv, sv = lc.get(metric, 0), sc.get(metric, 0)
                ratio = lv / max(sv, 1)
                if metric == "elements" and cap is not None:
                    out.append(
                        {
                            "kind": "length",
                            "metric": metric,
                            "turns": turns,
                            "mode": mode,
                            "area": area,
                            "value": lv,
                            "base_value": sv,
                            "ratio": ratio,
                            "limit": limit,
                            "cap": cap,
                            "fail": lv > cap,
                        }
                    )
                    continue
                out.append(
                    {
                        "kind": "length",
                        "metric": metric,
                        "turns": turns,
                        "mode": mode,
                        "area": area,
                        "value": lv,
                        "base_value": sv,
                        "ratio": ratio,
                        "limit": limit,
                        "fail": ratio > limit and lv >= COUNT_FLOOR,
                    }
                )
    return out


def trigger_matches(key: str, pattern: str) -> bool:
    import fnmatch
    return (
        fnmatch.fnmatchcase(key, pattern)
        or fnmatch.fnmatchcase(key, f"*:{pattern}")
        or key.startswith(pattern)
    )


def uncovered(triggers: dict[str, int]) -> list[str]:
    patterns = [c for spec in AREAS.values() for c in spec.get("covers", [])] + list(NOT_AREAS)
    return sorted(k for k in triggers if not any(trigger_matches(k, p) for p in patterns))


def culprit(result: dict, turns: int, mode: str, area: str) -> list[str]:
    """Re-run one area with one paint property switched off at a time; name what removes the cost."""
    from playwright.sync_api import sync_playwright

    server, base = serve_app(result["dist"])
    out = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args = result["launch_args"])
            try:
                run = with_deps([area])

                def cpu(css: str = "") -> float:
                    page = Page(browser, base, turns, result["modes"][mode], [])
                    try:
                        if css:
                            page.page.evaluate(OVERRIDE, css)
                            page.page.wait_for_timeout(300)
                        cell = page.sweep(run)[area]
                        if "cpu_ms" not in cell:
                            raise RuntimeError(f"{area} did not run again: {cell.get('status')}")
                        return cell["cpu_ms"]
                    finally:
                        page.close()

                shipped = min(cpu() for _ in range(2))
                out.append(
                    f"    measured, {mode} / {area} at {turns} turns, {shipped:.0f} ms CPU as shipped:"
                )
                found = []
                for prop, css in OFF.items():
                    ms = min(cpu(css) for _ in range(2))
                    out.append(
                        f"      without {prop:<15} {ms:8.0f} ms ({ms / max(shipped, 1):.2f}x)"
                    )
                    if ms <= 0.8 * shipped:
                        found.append((ms, prop))
                for _, prop in sorted(found):
                    out.append(f"    likely culprit: {prop}: {HINTS[prop]}")
                if not found:
                    out.append("    no single paint property explains it; see the threads above")
            finally:
                browser.close()
    finally:
        server.shutdown()
    return out


def thread_split(threads: dict[str, float]) -> str:
    top = sorted(threads.items(), key = lambda x: -x[1])[:3]
    return ", ".join(f"{n or '?'} {v:.0f} ms" for n, v in top)


def length_floor_ms(metric: str) -> float:
    """How much a paint / main-thread length cell must grow, on top of the ratio, to fail."""
    return TIME_LENGTH_CPU_FLOOR_MS if metric == "main_ms" else TIME_LENGTH_FLOOR_MS


def recheck_keys(verdicts: list[dict]) -> list[tuple[int, str, str]]:
    """(turns, mode, area) to measure again: every failing CPU cell and broken area, and a paint /
    main-thread length failure at both lengths (also while report-only: a single first reading at LONG
    turns carries 100-250 ms of work spilled over from the areas run before it)."""
    keys = {
        (v["turns"], v["mode"], v["area"])
        for v in verdicts
        if v["fail"]
        and (
            v["kind"] in ("appearance", "length")
            and v["metric"] == "cpu_ms"
            or v["kind"] == "broken"
            and v["area"] != "*"
        )
    }
    keys |= {
        (t, v["mode"], v["area"])
        for v in verdicts
        if v.get("would_fail") and v["kind"] == "length" and v["metric"] in ("paint_ms", "main_ms")
        for t in (SHORT, LONG)
    }
    return sorted(keys)


def run(
    dist: Path,
    launch_args,
    log = print,
) -> tuple[list[str], list[str], list[str], dict]:
    """(report lines, failures, details, result)."""
    started = time.time()
    result = measure(dist, launch_args, log = log)
    verdicts = judge(result)
    # One reading per cell, so every CPU failure is measured again (fresh pages of the mode and its
    # base, RECHECKS times, the cheapest reading kept). Grouped by page; at most RECHECK_PAGES pages,
    # those with the fewest failing cells first (a lone outlier is the usual noise).
    again = recheck_keys(verdicts)
    per_page: dict = {}
    for t, m, _ in again:
        per_page[(t, m)] = per_page.get((t, m), 0) + 1
    keep_pages = sorted(per_page, key = lambda k: per_page[k])[:RECHECK_PAGES]
    again = [k for k in again if (k[0], k[1]) in keep_pages]
    if again and RECHECKS:
        _in_thread(remeasure, result, again, log)
        verdicts = judge(result)
        # A recheck can lower one side of a comparison and expose a new failure, so recheck those
        # once.
        late = sorted(set(recheck_keys(verdicts)) - set(again))
        if late:
            _in_thread(remeasure, result, late, log)
            verdicts = judge(result)
    failures, details = [], []
    trig = (result["pages"].get((SHORT, "default")) or {}).get("triggers")
    if trig is None:
        failures.append(
            f"no popup-trigger list: the default page at {SHORT} turns was not measured, so coverage could not be checked"
        )
    missing = uncovered(trig or {})
    if missing:
        failures.append(
            f"{len(missing)} popup trigger(s) on the chat page belong to no measured area: {', '.join(missing[:8])}. "
            "Add an area for each to AREAS in tests/studio/_area_matrix.py (or to NOT_AREAS with the reason)"
        )
    for v in verdicts:
        if not v["fail"]:
            continue
        if v["kind"] == "broken":
            failures.append(f"area {v['area']} ({v['mode']}, {v['turns']} turns): {v['why']}")
        elif v["kind"] == "ambient":
            failures.append(
                f"area {v['area']} ({v['mode']}): an endless animation runs unstepped or blended while nothing happens: {v['why']}. "
                "It redraws at the display rate, re-blurring any glass over it; give it steps() "
                "(see the .animate-spin rule in studio/frontend/src/index.css) or list it in AMBIENT_ALLOWED with why. "
                "A mix-blend-mode is never allowed there: it redraws the page behind it on every frame"
            )
        elif v["kind"] == "length" and v["metric"] in ("paint_ms", "main_ms"):
            what = "paint" if v["metric"] == "paint_ms" else "main-thread CPU"
            key = "paint" if v["metric"] == "paint_ms" else "cpu"
            failures.append(
                f"area {v['area']} ({v['mode']}) costs more as the chat grows: {what} {v['base_value']:,.0f} ms at "
                f"{SHORT} turns -> {v['value']:,.0f} ms at {LONG} turns = {v['ratio']:.1f}x (limit {v['limit']:.1f}x over "
                f"{length_floor_ms(v['metric']):.0f} ms more; LONG_THREAD_AREAS_KNOWN {key}:{v['area']}=... or {key}@{v['mode']}:{v['area']}=...). "
                "Element and layout counts can stay flat while this grows: the thread behind the surface is repainted, "
                "or script walks every message"
            )
        elif v["kind"] == "length":
            bound = (
                f"known ceiling {v['cap']:,.0f} elements, LONG_THREAD_AREAS_KNOWN count:{v['area']}=..."
                if "cap" in v
                else f"limit {v['limit']:.1f}x; LONG_THREAD_AREAS_LENGTH_RATIO / _KNOWN length:{v['area']}=..."
            )
            if v["metric"] == "cpu_ms":
                failures.append(
                    f"area {v['area']} ({v['mode']}) costs more as the chat grows: {v['base_value']:,} ms CPU at "
                    f"{SHORT} turns -> {v['value']:,} at {LONG} turns = {v['ratio']:.1f}x (limit {v['limit']:.1f}x; "
                    f"LONG_THREAD_AREAS_STREAM_LENGTH_RATIO / _KNOWN length:{v['area']}=...). Per-token work walks the "
                    "whole thread: a selector or effect over every message, a whole-thread layout read, or more "
                    "publishes than frames (src/features/chat/utils/stream-pacing.ts)"
                )
                continue
            failures.append(
                f"area {v['area']} ({v['mode']}) costs more as the chat grows: {v['metric'].replace('_', ' ')} "
                f"{v['base_value']:,} at {SHORT} turns -> {v['value']:,} at {LONG} turns = {v['ratio']:.1f}x ({bound}). "
                "Opening it restyles or re-lays out the thread. Usual causes: a non-subject :has() rule "
                "(`X:has(...) Y` or `X:has(...) > Y`, e.g. a Tailwind group-has-* variant or a rule anchored on "
                "[data-wallpaper-workspace]): Chromium and WebKit re-run it for every message when anything under "
                "an ancestor of the thread changes (see the :has() lint at the top of this log); or an attribute or "
                "inherited style written on an ancestor of the thread (body, html, the sidebar provider)"
            )
        else:
            unit = "ms CPU" if v["metric"] == "cpu_ms" else "elements restyled"
            failures.append(
                f"appearance mode {v['mode']} makes area {v['area']} cost {v['value']:,.0f} {unit} against "
                f"{v['base_value']:,.0f} in {'the default appearance' if v['base'] == 'default' else v['base']} at "
                f"{v['turns']} turns = {v['ratio']:.1f}x (limit {v['limit']:.1f}x; LONG_THREAD_AREAS_MAX_RATIO / _KNOWN "
                f"{v['mode']}:{v['area']}=...)"
            )
            if v["metric"] == "cpu_ms":
                details.append(
                    f"  {v['mode']} / {v['area']}: busiest threads {thread_split(v['threads'])}"
                )
    worst = max(
        (
            v
            for v in verdicts
            if v["fail"] and v["kind"] == "appearance" and v["metric"] == "cpu_ms"
        ),
        key = lambda v: v["ratio"] / v["limit"],
        default = None,
    )
    if worst is not None and time.time() - started < 900:
        try:
            details += _in_thread(culprit, result, worst["turns"], worst["mode"], worst["area"])
        except Exception as exc:  # noqa: BLE001 - the diagnosis must never hide the failure
            details.append(f"    (culprit probe failed: {exc!r})")
    lines = table(result, verdicts)
    lines.append(
        f"  areas x appearance x length: {len(result['areas'])} areas, {len(result['pages'])} pages, "
        f"{time.time() - started:.0f} s"
    )
    return lines, failures, details, {"result": result, "verdicts": verdicts}


def table(result: dict, verdicts: list[dict]) -> list[str]:
    by = {
        (v["kind"], v.get("metric"), v["turns"], v["mode"], v["area"]): v
        for v in verdicts
        if v["kind"] != "broken"
    }
    lines = [
        f"  areas at {SHORT} turns: CPU ms (all browser threads) in the default appearance, then x per mode "
        f"(! = over its limit); elements restyled {SHORT} -> {LONG} turns"
    ]
    modes = [m for m in result["modes"] if m != "default" and (SHORT, m) in result["pages"]]
    short = (result["pages"].get((SHORT, "default")) or {}).get("cells", {})
    long_ = (result["pages"].get((LONG, "default")) or {}).get("cells", {})
    lines.append(
        "    "
        + f"{'area':<18}{'default':>9}"
        + "".join(f"{m[:9]:>10}" for m in modes)
        + f"{'restyled':>22}"
    )
    for area in result["areas"]:
        row = f"    {area:<18}{cheapest(short.get(area, {}), 'cpu_ms') if short.get(area) else 0:>9.0f}"
        for m in modes:
            v = by.get(("appearance", "cpu_ms", SHORT, m, area))
            row += f"{v['ratio']:>9.1f}{'!' if v['fail'] else ' '}" if v else f"{'-':>10}"
        lv = by.get(("length", "elements", LONG, "default", area))
        row += (
            f"{short.get(area, {}).get('elements', 0):>11,} -> {long_.get(area, {}).get('elements', 0):>7,}"
            + ("!" if lv and lv["fail"] else "")
        )
        lines.append(row)
    timed = sorted(
        (v for v in verdicts if v["kind"] == "length" and v["metric"] in ("paint_ms", "main_ms")),
        key = lambda v: -(v["ratio"] / v["limit"]),
    )
    if timed:
        lines.append(
            f"  paint / CPU growth {SHORT} -> {LONG} turns, highest against limit (! = over): "
            + ", ".join(
                f"{v['mode']}/{v['area']} {v['metric'][:-3]} {v['base_value']:.0f}->{v['value']:.0f} ms "
                f"{v['ratio']:.1f}x/{v['limit']:.1f}{'!' if v.get('would_fail') else ''}"
                for v in timed[:6]
            )
        )
        would = [v for v in timed if v.get("would_fail")]
        mode_note = "blocking" if LENGTH_TIME_BLOCKING else "report-only, not failing the gate"
        lines.append(
            f"  paint / CPU growth would fail ({mode_note}): "
            + (
                ", ".join(
                    f"{v['mode']}/{v['area']} {v['metric'][:-3]} {v['base_value']:.0f}->{v['value']:.0f} ms "
                    f"{v['ratio']:.1f}x/{v['limit']:.1f}"
                    for v in would
                )
                or "none"
            )
        )
    return lines
