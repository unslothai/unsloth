// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const PALETTE = readSrc("components/command-palette.tsx");
const SEARCH = readSrc("features/chat/components/chat-search-dialog.tsx");

function dialogClasses(source: string): string[] {
  const match = /<CommandDialog[\s\S]*?className="([^"]+)"\s*overlayClassName="([^"]+)"/.exec(source);
  assert.ok(match);
  return [match[1], match[2]];
}

test("the palette dialog uses the chat search surface", () => {
  assert.deepEqual(dialogClasses(PALETTE), dialogClasses(SEARCH));
  assert.match(
    PALETTE,
    /<Command className="rounded-3xl p-0" filter=\{paletteFilter\}>/,
  );
});

test("the palette header is chat search's search, input and close row", () => {
  // Search's tabs carry the divider; the palette has none, so its header draws one.
  assert.ok(SEARCH.includes('className="flex items-center gap-3 pt-4 pr-4 pb-2 pl-6"'));
  assert.ok(PALETTE.includes('className="flex items-center gap-3 border-b border-border/40 py-3 pr-4 pl-6"'));
  const input = 'className="h-9 flex-1 bg-transparent text-ui-16 outline-none placeholder:text-muted-foreground"';
  assert.ok(SEARCH.includes(input));
  assert.ok(PALETTE.includes(input));
  assert.doesNotMatch(PALETTE, /<CommandInput\b/);
  assert.match(PALETTE, /<CommandPrimitive\.Input\s+placeholder=\{t\("shell\.commandPalette\.placeholder"\)\}/);
  assert.match(PALETTE, /icon=\{Cancel01Icon\}/);
  assert.match(PALETTE, /aria-label=\{t\("common\.close"\)\}/);
});

test("Enter on the close button closes instead of running the selected row", () => {
  const button = /<button\s+type="button"\s+onClick=\{close\}([\s\S]*?)aria-label=/.exec(PALETTE);
  assert.ok(button);
  assert.match(button[1], /onKeyDown=\{\(e\) => \{\s*if \(e\.key === "Enter"\) e\.stopPropagation\(\);\s*\}\}/);
});

test("palette rows are chat search's rounded rows", () => {
  assert.match(PALETTE, /const ROW_CLASS =\s*"gap-3 rounded-xl px-3 py-2\.5 text-ui-14 data-selected:bg-muted/);
  assert.match(SEARCH, /rounded-xl px-3 py-2\.5 text-sm outline-hidden data-selected:bg-muted/);
  assert.doesNotMatch(PALETTE.split("function PaletteContent()")[1], /<CommandItem\b/);
});

test("the list keeps chat search's fixed height and scrollbar", () => {
  assert.match(
    PALETTE,
    /<CommandList className="cmd-native-scrollbar hover-scrollbar h-\[calc\(420px\*var\(--ui-space-scale,1\)\)\] max-h-\[60dvh\] px-2 py-1\.5">/,
  );
});
