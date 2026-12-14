// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  closestThinkingLevel,
  modelThinking,
} from "../src/features/chat/thinking-levels.ts";

test("a missing level runs at the nearest one below, else the lowest", () => {
  assert.equal(
    closestThinkingLevel("xhigh", ["low", "medium", "high"]),
    "high",
  );
  assert.equal(closestThinkingLevel("xhigh", ["low", "high", "max"]), "max");
  assert.equal(closestThinkingLevel("medium", ["low", "high"]), "low");
  assert.equal(closestThinkingLevel("minimal", ["low", "high"]), "low");
  assert.equal(closestThinkingLevel("high", []), "high");
});

test("the loaded model decides which levels and No thinking are offered", () => {
  const caps = {
    supportsReasoning: true,
    reasoningAlwaysOn: false,
    reasoningEffortLevels: ["none", "low", "high"],
  };
  assert.deepEqual(
    modelThinking({ ...caps, reasoningStyle: "enable_thinking_effort" }),
    {
      thinks: true,
      canTurnOff: true,
      levels: ["low", "high"],
    },
  );
  assert.equal(
    modelThinking({
      ...caps,
      reasoningStyle: "reasoning_effort",
      reasoningEffortLevels: ["low", "high"],
    }).canTurnOff,
    false,
  );
  assert.equal(
    modelThinking({ ...caps, reasoningStyle: "reasoning_effort" }).canTurnOff,
    true,
  );
  assert.equal(
    modelThinking({
      ...caps,
      reasoningStyle: "enable_thinking",
      reasoningAlwaysOn: true,
    }).canTurnOff,
    false,
  );
  assert.deepEqual(
    modelThinking({ ...caps, reasoningStyle: "enable_thinking" }).levels,
    [],
  );
});
