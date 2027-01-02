// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { READ_RETRY_MS, readUntilAnswered } from "../src/features/chat/utils/read-until-answered.ts";

const dropped = () => Object.assign(new Error("dropped"), { unslothTransportFailure: true });
const refused = (status: number) => Object.assign(new Error(`refused ${status}`), { status });

function reader(failures: Error[]) {
  const state = { reads: 0, retries: 0, wanted: true };
  const read = async () => {
    state.reads += 1;
    const failure = failures.shift();
    if (failure) throw failure;
    return "messages";
  };
  const run = () =>
    readUntilAnswered(read, () => state.wanted, () => {
      state.retries += 1;
    });
  return { state, run };
}

const settle = () => new Promise(setImmediate);

test("a dropped connection or a server error is read again until it answers", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { state, run } = reader([dropped(), refused(503)]);
  const result = run();
  for (let i = 0; i < 2; i++) {
    await settle();
    t.mock.timers.tick(READ_RETRY_MS);
  }
  assert.equal(await result, "messages");
  assert.deepEqual([state.reads, state.retries], [3, 2]);
});

test("a refusal is final, and so is a chat that was left", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  for (const failure of [refused(404), refused(401), new Error("Not authenticated")]) {
    const { state, run } = reader([failure]);
    await assert.rejects(run(), failure);
    assert.equal(state.reads, 1);
  }
  const { state, run } = reader([dropped(), dropped()]);
  const left = assert.rejects(run(), /dropped/);
  await settle();
  state.wanted = false;
  t.mock.timers.tick(READ_RETRY_MS);
  await left;
  assert.equal(state.reads, 1);
});

test("a message waits for the chat's messages like for its settings", () => {
  const composer = readFileSync(
    new URL("../src/components/assistant-ui/thread.tsx", import.meta.url),
    "utf8",
  );
  assert.match(composer, /threadHistoryLoading = useAuiState\(\(\{ thread \}\) => thread\.isLoading\)/);
  assert.match(composer, /s\.threadScopedSettingsPending\) \|\| threadHistoryLoading/);
});
