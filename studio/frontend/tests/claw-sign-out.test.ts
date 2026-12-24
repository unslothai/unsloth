// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";

import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { fireWindowEvent } = installLocalStorageFake();
const SIGNED_OUT = "unsloth:auth-session-cleared";
let epoch = 1;
let answer: (status: unknown) => void;

type Store = typeof import("../src/features/claw/store.ts");
const { useClawStore, refreshClawStatus } = loadWithStubs<Store>(
  new URL("../src/features/claw/store.ts", import.meta.url),
  {
    zustand,
    "@/features/auth": {
      AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT,
      authFetch: () => Promise.reject(new Error("offline")),
      getAuthSessionEpoch: () => epoch,
    },
    "@/lib/open-stream-response": { openStreamResponse: () => undefined },
    "@/lib/sse-json-events": { readSseJsonEvents: () => undefined },
    "@/lib/thread-open-prefetch": { expectThreadOpen: () => undefined },
    "./api": {
      CLAW_API: "/api/claw",
      getClawStatus: () => new Promise((resolve) => (answer = resolve)),
    },
    "./event-share": { createEventCursor: () => null, createEventShare: () => null },
    "./events": { MAX_CARDS: 20, applyClawEvent: () => ({}), resolvePendingSend: () => [] },
  },
);

test("a sign-out drops the owner's claw state, and a status answered after it is not shown", async () => {
  const ownerStatus = { running: true, events_seq: 3, approvals: [{ key: "k", summary: "rm -rf build" }] };
  const first = refreshClawStatus();
  answer(ownerStatus);
  await first;
  useClawStore.setState({ chatThreadId: "t-owner", unseen: 2 });
  assert.deepEqual(useClawStore.getState().status, ownerStatus);

  const late = refreshClawStatus();
  epoch += 1;
  fireWindowEvent(SIGNED_OUT, {});
  const { status, chatThreadId, unseen } = useClawStore.getState();
  assert.deepEqual([status, chatThreadId, unseen], [null, null, 0]);
  answer(ownerStatus);
  assert.equal(await late, null);
  assert.equal(useClawStore.getState().status, null);
});

test("a phone's summary starts closed whatever a desktop saved", async () => {
  const read = refreshClawStatus();
  answer({ running: true, events_seq: 3, approvals: [], summary_open: true });
  await read;
  const { panelOpen, phonePanelOpen } = useClawStore.getState();
  assert.deepEqual([panelOpen, phonePanelOpen], [true, false]);
});
