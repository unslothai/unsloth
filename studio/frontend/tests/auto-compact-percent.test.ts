// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  cloudCompactionTrigger,
  effectiveAutoCompactPercent,
  ggufCompactionRequestFields,
  localCompactionTrigger,
  promptTriggerTokens,
} from "../src/features/chat/utils/auto-compaction.ts";

test("a chat's own percent wins over its connection's and the default", () => {
  assert.equal(effectiveAutoCompactPercent(60, 80, 90), 60);
  assert.equal(effectiveAutoCompactPercent(null, 80, 90), 80);
  assert.equal(effectiveAutoCompactPercent(null, undefined, 90), 90);
  // 0 is the stored Auto default, so it falls through to the server's own trigger.
  assert.equal(effectiveAutoCompactPercent(null, undefined, 0), undefined);
});

test("the trigger is where the prompt compacts, capped so the reply keeps a tenth", () => {
  assert.equal(promptTriggerTokens(262_144, 75), 196_608);
  assert.equal(promptTriggerTokens(100_000, 100), 90_000);
  // #24626: a 256k remote window marks 75%, not the old reply-reserved 147k.
  assert.equal(cloudCompactionTrigger({ contextLength: 262_144, autoCompactPercent: 75 }), 196_608);
});

test("a local chat on Auto marks the server's window-minus-reply trigger", () => {
  assert.equal(localCompactionTrigger({ contextLength: 8_192 }), 6_144);
  assert.equal(localCompactionTrigger({ contextLength: 8_192, maxTokens: 512 }), 7_680);
  assert.equal(localCompactionTrigger({ contextLength: 8_192, percent: 50 }), 4_096);
  assert.equal(localCompactionTrigger({ contextLength: null, percent: 50 }), null);
});

test("a local percent rides with truncate_oldest, never with auto-compact off", () => {
  assert.deepEqual(
    ggufCompactionRequestFields({ isGguf: true, autoCompactEnabled: true, percent: 60 }),
    { context_overflow: "truncate_oldest", compaction_percent: 60 },
  );
  assert.deepEqual(
    ggufCompactionRequestFields({ isGguf: true, autoCompactEnabled: false, percent: 60 }),
    { context_overflow: "error" },
  );
  assert.deepEqual(
    ggufCompactionRequestFields({ isGguf: true, autoCompactEnabled: true }),
    { context_overflow: "truncate_oldest" },
  );
});

test("a model's own default sits between the chat's value and the Settings default", async () => {
  const { localAutoCompactPercent } = await import(
    "../src/features/chat/utils/auto-compaction.ts"
  );
  const state = {
    chatAutoCompactPercent: null,
    chatAutoCompactThreadId: "t1",
    activeThreadId: "t1",
    autoCompactPercent: 90,
    autoCompactPercentByModel: { "unsloth/Qwen3-0.6B-GGUF": 40 },
    params: { checkpoint: "unsloth/Qwen3-0.6B-GGUF" },
  } as unknown as Parameters<typeof localAutoCompactPercent>[0];
  assert.equal(localAutoCompactPercent(state, "t1"), 40);
  assert.equal(
    localAutoCompactPercent({ ...state, chatAutoCompactPercent: 60 }, "t1"),
    60,
  );
  // Another model never inherits it.
  assert.equal(
    localAutoCompactPercent({ ...state, params: { checkpoint: "other/model" } } as typeof state, "t1"),
    90,
  );
});

test("a cleared model default (stored as 0) falls through to the next level", async () => {
  const { modelAutoCompactPercent } = await import(
    "../src/features/chat/utils/auto-compaction.ts"
  );
  assert.equal(modelAutoCompactPercent({ autoCompactPercentByModel: { m: 0 } }, "m"), undefined);
  assert.equal(modelAutoCompactPercent({ autoCompactPercentByModel: { m: 40 } }, "m"), 40);
});
