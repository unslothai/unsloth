// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A run newer than the last active-runs read must not import as interrupted ("An error occurred").

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { afterEach } from "node:test";

import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
registerBundlerResolver();
installLocalStorageFake();

const {
  confirmLiveRuns,
  generationIsCorroboratedLive,
  hasUnconfirmedLiveRun,
  resetServerActiveGenerationRuns,
  syncServerActiveGenerationRuns,
} = await import("../src/features/chat/utils/chat-generation-recovery.ts");

afterEach(() => resetServerActiveGenerationRuns());

const reply = (runId: string, status = "running", role = "assistant") => ({
  role,
  metadata: { generationRunId: runId, generationStatus: status, generationSeq: 0 },
});

for (const [name, read, live] of [
  ["that is still active imports as live", async () => ["run"], true],
  ["whose re-read fails is unknown, not interrupted", () => Promise.reject(new Error("offline")), true],
  ["that ended meanwhile still reads as over", async () => [], false],
] as const) {
  test(`a run started after the last active-runs read, ${name}`, async () => {
    syncServerActiveGenerationRuns("t1", []);
    const run = reply("run");
    assert.equal(generationIsCorroboratedLive(run.metadata, "t1"), false);
    assert.equal(hasUnconfirmedLiveRun("t1", [run]), true);
    const reads: string[] = [];
    await confirmLiveRuns("t1", [run], (id) => {
      reads.push(id);
      return read() as Promise<string[]>;
    });
    assert.deepEqual(reads, ["t1"]);
    assert.equal(generationIsCorroboratedLive(run.metadata, "t1"), live);
  });
}

test("known, finished or never-read runs cost no extra read", async () => {
  const read = () => assert.fail("read again");
  await confirmLiveRuns("never-read", [reply("a")], read);
  syncServerActiveGenerationRuns("t1", ["b"]);
  await confirmLiveRuns("t1", [reply("b"), reply("c", "completed"), reply("d", "running", "user")], read);
});
