// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { openApprovals } from "../src/features/claw/events.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

let state: Record<string, unknown> = { status: { approvals: [] }, unseen: 0, leftChat: null };
const useClawStore = {
  getState: () => state,
  setState: (next: Record<string, unknown>) => (state = { ...state, ...next }),
};
const { leaveAgent, returnToAgent } = loadWithStubs<typeof import("../src/features/claw/agent-reopened.ts")>(
  new URL("../src/features/claw/agent-reopened.ts", import.meta.url),
  { "./events": { openApprovals }, "./store": { useClawStore } },
);

test("the Agent tab returns to the chat that was open, or to the current one when it has news", () => {
  assert.deepEqual(returnToAgent(), {});
  leaveAgent({ conversation: "old", pane: "jobs" });
  assert.deepEqual(returnToAgent(), { conversation: "old" });
  state.unseen = 1;
  assert.deepEqual(returnToAgent(), {});
  state = { ...state, unseen: 0, status: { approvals: [{ key: "k", outcome: null }] } };
  assert.deepEqual(returnToAgent(), {});
  state = { ...state, status: { approvals: [] } };
  leaveAgent({});
  assert.deepEqual(returnToAgent(), {});
});

test("clicking Agent on its own page asks before starting a new chat, except on an empty one", () => {
  const header = readFileSync(new URL("../src/features/claw/chat/claw-header.tsx", import.meta.url), "utf8");
  assert.match(header, /if \(running && !waiting && !useClawStore\.getState\(\)\.emptyChat\) return setAsking\(true\);/);
  assert.equal(header.match(/newConversation\(true\)/g)?.length, 1);
});
