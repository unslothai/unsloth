// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const SRC = fileURLToPath(new URL("../src/", import.meta.url));
const TABS = join(SRC, "features/settings/tabs");
const THREAD = join(SRC, "components/assistant-ui/thread.tsx");
const STATIC = /^[ \t]*(?:import|export)\s+(?!type\b)(?:[^;'"]*?\bfrom\s+)?["']([^"']+)["']/gm;

function resolve(from: string, id: string): string | undefined {
  const base = id.startsWith("@/") ? join(SRC, id.slice(2)) : id.startsWith(".") ? join(dirname(from), id) : null;
  if (!base) return undefined;
  return ["", ".ts", ".tsx", "/index.ts", "/index.tsx"].map((end) => base + end).find((path) => /\.tsx?$/.test(path) && existsSync(path));
}

function chainTo(entry: string, target: string): string[] {
  const parent = new Map<string, string | null>([[entry, null]]);
  for (const file of parent.keys()) {
    if (file === target) {
      const chain: string[] = [];
      for (let at: string | null = file; at; at = parent.get(at) ?? null) chain.unshift(relative(SRC, at));
      return chain;
    }
    for (const [, id] of readFileSync(file, "utf8").matchAll(STATIC)) {
      const next = resolve(file, id);
      if (next && !parent.has(next)) parent.set(next, file);
    }
  }
  return [];
}

// Opening Settings prefetches every tab; the chat view then makes a cold vite dev server reload the page.
test("no settings tab imports the chat thread statically", () => {
  const tabs = readdirSync(TABS).filter((name) => name.endsWith("-tab.tsx"));
  assert.ok(tabs.length > 10);
  for (const tab of tabs) assert.deepEqual(chainTo(join(TABS, tab), THREAD), [], tab);
});

test("the walk does find the thread where it is imported", () => {
  assert.ok(chainTo(join(SRC, "features/chat/chat-page.tsx"), THREAD).length > 1);
});
