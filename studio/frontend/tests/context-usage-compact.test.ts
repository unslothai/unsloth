// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { enText } from "./helpers/en-text.ts";

import { deriveContextUsageBar } from "../src/features/chat/lib/context-usage-bar-state.ts";

import { readSrc } from "./helpers/kit.ts";

test("the compact face is the ring, unless there is no window to fill", () => {
  assert.equal(deriveContextUsageBar({ used: 16384, total: 32768 }, enText)?.compactFace, null);
  assert.equal(deriveContextUsageBar({ used: null, total: 32768 }, enText)?.compactFace, null);
  assert.equal(deriveContextUsageBar({ used: 4096, total: null }, enText)?.compactFace, "4.1k");
});

test("the bar hands every input to the state, batching flags included", () => {
  const bar = readSrc("features/chat/components/context-usage-bar.tsx");
  assert.match(bar, /\.\.\.input\s*\n\}\) => \{/);
  assert.match(bar, /const state = deriveContextUsageBar\(input, t\);/);
});

test("the chat header opens an interactive report in the selected thread runtime", () => {
  const bar = readSrc("features/chat/components/context-usage-bar.tsx");
  // The panel gets the bar's usage renderer, whatever it is called, not a copy of the usage rows.
  // A scroll box may wrap it, so the rounded shell clips the scrollbar.
  const panel = bar.match(/<PopoverContent[\s\S]*?\{renderPanel\((\w+)\)\}\s*(?:<\/(?:div|FadingScroll)>\s*)?<\/PopoverContent>/);
  assert.ok(panel, "the popover no longer renders renderPanel(...) with the bar's usage renderer");
  const renderUsage = panel[1];
  assert.match(bar, new RegExp(`const ${renderUsage} = \\(`), `${renderUsage} is not the bar's usage renderer`);
  // The hover tooltip (no panel) draws the same rows, so hover and click cannot drift apart.
  assert.match(bar, new RegExp(`<TooltipContent[\\s\\S]*?\\{${renderUsage}\\(\\)\\}[\\s\\S]*?</TooltipContent>`));
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /<ChatRuntimeProvider[\s\S]*?createPortal\(\s*<LiveContextUsageBar[\s\S]*?<ContextPanel/);
  // The chat page hands that renderer on to ContextPanel instead of dropping it.
  assert.match(page, /renderPanel=\{\((\w+)\) => \([\s\S]*?<ContextPanel[^>]*?renderUsage=\{\1\}/);
});

test("the header shrinks the context bar before the model name", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /"group\/chat-model-controls pointer-events-auto flex min-w-0 items-center gap-1"/);
  assert.match(page, /ml-auto flex min-w-min max-w-max grow basis-0 items-center gap-1 \*:shrink-0/);
});

test("both faces draw the ring, not the line", () => {
  const bar = readSrc("features/chat/components/context-usage-bar.tsx");
  assert.match(bar, /\{compactFace === null \? \(\s*<span[^>]*>\s*<UsageRing /);
  // The full face retains the state's ring policy; only the compact fallback can opt into an icon.
  assert.match(bar, /const showRing = state\.compactFace === null;/);
  assert.match(bar, /\{showRing && ringFirst \? <UsageRing percent=\{percent\} stroke=\{severity\.stroke\} \/> : null\}\s*<Face face=\{face\} \/>\s*\{showRing && !ringFirst \? <UsageRing /);
  assert.doesNotMatch(bar, /style=\{\{ width: `\$\{percent\}%` \}\}/);
});
