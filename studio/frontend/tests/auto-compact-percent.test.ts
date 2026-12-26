// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  cloudCompactionTrigger,
  effectiveAutoCompactPercent,
  ggufCompactionRequestFields,
  localAutoCompactPercent,
  localCompactionTrigger,
  modelAutoCompactPercent,
} from "../src/features/chat/utils/auto-compaction.ts";

test("the trigger is where the prompt compacts, capped at 90%", () => {
  assert.equal(cloudCompactionTrigger({ contextLength: 262_144, autoCompactPercent: 75 }), 196_608);
  assert.equal(localCompactionTrigger({ contextLength: 100_000, percent: 100 }), 90_000);
  assert.equal(localCompactionTrigger({ contextLength: 8_192 }), 6_144);
  assert.equal(localCompactionTrigger({ contextLength: 8_192, maxTokens: 512 }), 7_680);
});

test("a local percent rides with truncate_oldest only", () => {
  assert.deepEqual(ggufCompactionRequestFields({ isGguf: true, autoCompactEnabled: true, percent: 60 }), {
    context_overflow: "truncate_oldest",
    compaction_percent: 60,
  });
  assert.deepEqual(ggufCompactionRequestFields({ isGguf: true, autoCompactEnabled: false, percent: 60 }), {
    context_overflow: "error",
  });
});

test("a chat with a transformers model says whether it may compact", () => {
  assert.deepEqual(ggufCompactionRequestFields({ isGguf: false, isTransformers: true, autoCompactEnabled: true }), {
    context_overflow: "truncate_oldest",
  });
  assert.deepEqual(ggufCompactionRequestFields({ isGguf: false, isTransformers: true, autoCompactEnabled: false }), {
    context_overflow: "error",
  });
  assert.deepEqual(ggufCompactionRequestFields({ isGguf: false, autoCompactEnabled: true }), {});
});

test("precedence: chat, then model, then the default; 0 is unset", () => {
  assert.equal(effectiveAutoCompactPercent(null, undefined, 0), undefined);
  assert.equal(modelAutoCompactPercent({ autoCompactPercentByModel: { m: 0 } }, "m"), undefined);
  const state = {
    chatAutoCompactPercent: null as number | null,
    chatAutoCompactThreadId: "t1",
    activeThreadId: "t1",
    autoCompactPercent: 90,
    autoCompactPercentByModel: { m: 40 },
    params: { checkpoint: "m" },
  };
  assert.equal(localAutoCompactPercent(state, "t1"), 40);
  assert.equal(localAutoCompactPercent({ ...state, chatAutoCompactPercent: 60 }, "t1"), 60);
  assert.equal(localAutoCompactPercent({ ...state, params: { checkpoint: "other" } }, "t1"), 90);
});

test("a run started in one chat keeps that chat's own percent after a switch", async () => {
  const { withRunThreadScopedSettings } = await import(
    "../src/features/chat/utils/thread-scoped-settings.ts"
  );
  const live = { params: {}, chatAutoCompactPercent: null as number | null, chatAutoCompactThreadId: "b" };
  const own = { params: {}, chatAutoCompactPercent: 50, chatAutoCompactThreadId: "a" };
  const run = withRunThreadScopedSettings(live, own);
  assert.equal(run.chatAutoCompactPercent, 50);
  assert.equal(run.chatAutoCompactThreadId, "a");
});
