// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrcAsync } from "./helpers/kit.ts";

test("deleting the agent always asks first", async () => {
  const menu = await readSrcAsync("features/claw/chat/claw-agent-menu.tsx");
  assert.match(menu, /delete: \{[^}]*run: \(\) => setConfirming\(true\)/);
  assert.equal(menu.match(/erase\(\)/g)?.length, 1);
  assert.match(menu, /onConfirm=\{\(\) => \{\s*setConfirming\(false\);\s*void erase\(\)/);
});

test("a long command label never runs over its slash command", async () => {
  const thread = await readSrcAsync("components/assistant-ui/thread.tsx");
  const start = thread.indexOf('data-claw-commands-menu=""');
  const submenu = thread.slice(start, thread.indexOf("</PlusSubContent>", start));
  const width = submenu.match(/<PlusSubContent[^>]*className="([^"]*)"/)?.[1] ?? "";
  assert.match(width, /(^| )w-max /);
  assert.match(width, /100vw/);
  assert.match(width, /\[&_\.plus-item-label\]:whitespace-normal/);
  const label = (await readSrcAsync("index.css")).match(/\n\t\.plus-item-label \{([^}]*)\}/)?.[1] ?? "";
  assert.match(label, /max-width: 100%;/);
  assert.match(label, /overflow: hidden;/);
});
