// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { closestThinkingLevel, modelThinking } from "../src/features/chat/thinking-levels.ts";

test("a missing level runs at the nearest one below, and No thinking follows the template", () => {
  assert.equal(closestThinkingLevel("xhigh", ["low", "medium", "high"]), "high");
  assert.equal(closestThinkingLevel("xhigh", ["low", "high", "max"]), "max");
  assert.equal(closestThinkingLevel("minimal", ["low", "high"]), "low");
  const caps = { supportsReasoning: true, reasoningAlwaysOn: false, reasoningEffortLevels: ["low", "high"] };
  assert.equal(modelThinking({ ...caps, reasoningStyle: "reasoning_effort" }).canTurnOff, false);
  assert.equal(modelThinking({ ...caps, reasoningStyle: "enable_thinking_effort" }).canTurnOff, true);
  assert.deepEqual(modelThinking({ ...caps, reasoningStyle: "enable_thinking" }).levels, []);
});
