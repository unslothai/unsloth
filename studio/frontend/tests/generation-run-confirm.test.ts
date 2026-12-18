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

const placeholder = (runId: string, status = "running") => ({
  role: "assistant",
  metadata: { generationRunId: runId, generationStatus: status, generationSeq: 0 },
});

test("a run started after the last active-runs read is confirmed before it imports", async () => {
  syncServerActiveGenerationRuns("t1", []);
  const reply = placeholder("claw-1");
  assert.equal(generationIsCorroboratedLive(reply.metadata, "t1"), false);
  assert.equal(hasUnconfirmedLiveRun("t1", [reply]), true);

  const reads: string[] = [];
  await confirmLiveRuns("t1", [reply], async (id) => {
    reads.push(id);
    return ["claw-1"];
  });
  assert.deepEqual(reads, ["t1"]);
  assert.equal(generationIsCorroboratedLive(reply.metadata, "t1"), true);
});

test("a failed re-read leaves the run's status unknown, not interrupted", async () => {
  syncServerActiveGenerationRuns("t1", []);
  const reply = placeholder("claw-2");
  await confirmLiveRuns("t1", [reply], async () => {
    throw new Error("offline");
  });
  assert.equal(generationIsCorroboratedLive(reply.metadata, "t1"), true);
});

test("known, finished or never-read runs cost no extra read", async () => {
  let reads = 0;
  const read = async () => {
    reads += 1;
    return [];
  };
  await confirmLiveRuns("t2", [placeholder("a")], read);
  syncServerActiveGenerationRuns("t1", ["b"]);
  await confirmLiveRuns("t1", [placeholder("b"), placeholder("c", "completed")], read);
  await confirmLiveRuns("t1", [{ role: "user", metadata: { generationRunId: "d" } }], read);
  assert.equal(reads, 0);
});

test("a server run that ended meanwhile still reads as over", async () => {
  syncServerActiveGenerationRuns("t1", []);
  const reply = placeholder("claw-3");
  await confirmLiveRuns("t1", [reply], async () => []);
  assert.equal(generationIsCorroboratedLive(reply.metadata, "t1"), false);
});
