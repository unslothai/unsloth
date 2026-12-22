// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

const { nextSideChat } = loadWithStubs<{
  nextSideChat: <T>(target: { closest: (selector: string) => unknown }, current: T | null) => T | null;
}>(new URL("../src/features/chat/side-chat-focus.ts", import.meta.url), {
  react: {},
  "./runtime-provider": {},
});

const inside = (...matches: string[]) => ({
  closest: (selector: string) =>
    matches.find((match) => selector.includes(match)) ?? null,
});

test("the side chat in use follows focus, and a menu it opened does not end its turn", () => {
  const side = nextSideChat<unknown>(inside("[data-side-chat]"), null);
  assert.equal(side, "[data-side-chat]");
  assert.equal(nextSideChat(inside('[role="menu"]'), side), side);
  assert.equal(nextSideChat(inside('[role="menu"]'), null), null);
  assert.equal(nextSideChat(inside(), side), null);
});
