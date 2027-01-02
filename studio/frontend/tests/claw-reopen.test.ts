// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { openApprovals } from "../src/features/claw/event-state.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

let state: Record<string, unknown> = { status: { approvals: [] }, unseen: 0, leftChat: null };
const useClawStore = {
  getState: () => state,
  setState: (next: Record<string, unknown>) => (state = { ...state, ...next }),
};
const { leaveAgent, returnToAgent } = loadWithStubs<typeof import("../src/features/claw/agent-reopened.ts")>(
  new URL("../src/features/claw/agent-reopened.ts", import.meta.url),
  { "./event-state": { openApprovals }, "./store": { useClawStore } },
);

test("the Agent tab returns to the chat that was open, or to the current one when it has news", () => {
  leaveAgent({ conversation: "old", pane: "jobs" });
  const quiet = state;
  assert.deepEqual(returnToAgent(), { conversation: "old" });
  for (const news of [{ unseen: 1 }, { status: { approvals: [{ key: "k", outcome: null }] } }]) {
    state = { ...quiet, ...news };
    assert.deepEqual(returnToAgent(), {});
  }
  state = quiet;
  leaveAgent({});
  assert.deepEqual(returnToAgent(), {});
});

test("clicking Agent on its own page asks before starting a new chat, except on an empty one", () => {
  const header = readSrc("features/claw/chat/claw-header.tsx");
  assert.match(header, /if \(running && !waiting && !useClawStore\.getState\(\)\.emptyChat\) return setAsking\(true\);/);
  assert.equal(header.match(/newConversation\(true\)/g)?.length, 1);
});
