// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const {
  MODEL_NOT_RECORDED,
  resolveResponseModelDisplay,
  shouldShowActionBarResponseModel,
  shouldShowFloatingResponseModel,
} = await import("../src/features/chat/utils/response-model-display.ts");

const THREAD = readSrc("components/assistant-ui/thread.tsx");

function component(name: string): string {
  const start = THREAD.search(new RegExp(`const ${name}: FC(?:<[^>]*>)? = \\(`));
  assert.notEqual(start, -1, `${name} is gone; this test needs rewriting`);
  return THREAD.slice(start, THREAD.indexOf("\n};", start));
}

test("resolves model label and provider from responseDetails", () => {
  const result = resolveResponseModelDisplay(
    {
      responseDetails: {
        modelId: "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive",
        modelLabel: "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive",
        providerName: "Local model",
        providerType: "local",
      },
    },
    [],
    [],
  );
  assert.equal(result.modelLabel, "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive");
  assert.equal(result.providerLabel, "Local model");
});

test("falls back to modelStamp when responseDetails is absent", () => {
  const result = resolveResponseModelDisplay(
    {
      modelStamp: {
        modelId: "external::openai::gpt-5",
        label: "gpt-5",
        providerType: "openai",
        providerName: "OpenAI",
      },
    },
    [],
    [],
  );
  assert.equal(result.modelLabel, "gpt-5");
  assert.equal(result.providerLabel, "OpenAI");
});

test("returns MODEL_NOT_RECORDED when no model metadata is present", () => {
  const result = resolveResponseModelDisplay({}, [], []);
  assert.equal(result.modelLabel, MODEL_NOT_RECORDED);
  assert.equal(result.providerLabel, null);
});

test("action bar model trigger shows on the last reply and avoids duplicating character name-line badge", () => {
  assert.equal(
    shouldShowActionBarResponseModel({
      isLast: true,
      modelLabel: "Qwen3.5-0.8B",
      inCharacterReply: false,
      showResponseModel: false,
    }),
    true,
  );
  assert.equal(
    shouldShowActionBarResponseModel({
      isLast: true,
      modelLabel: "Qwen3.5-0.8B",
      inCharacterReply: false,
      showResponseModel: true,
    }),
    true,
  );
  assert.equal(
    shouldShowActionBarResponseModel({
      isLast: false,
      modelLabel: "Qwen3.5-0.8B",
      inCharacterReply: false,
      showResponseModel: true,
    }),
    false,
  );
  assert.equal(
    shouldShowActionBarResponseModel({
      isLast: true,
      modelLabel: MODEL_NOT_RECORDED,
      inCharacterReply: false,
      showResponseModel: false,
    }),
    false,
  );
  assert.equal(
    shouldShowActionBarResponseModel({
      isLast: true,
      modelLabel: "Qwen3.5-0.8B",
      inCharacterReply: true,
      showResponseModel: false,
    }),
    true,
  );
  assert.equal(
    shouldShowActionBarResponseModel({
      isLast: true,
      modelLabel: "Qwen3.5-0.8B",
      inCharacterReply: true,
      showResponseModel: true,
    }),
    false,
  );
});

test("floating badge hands off to the action bar on the last reply when streaming ends", () => {
  // Streaming last reply: action bar is hidden, so the floating badge remains available.
  assert.equal(
    shouldShowFloatingResponseModel({
      isLast: true,
      isRunning: true,
      speaking: false,
      inCharacterReply: false,
    }),
    true,
  );
  // Finished last reply: action bar shows the model button, so the floating badge stays hidden.
  assert.equal(
    shouldShowFloatingResponseModel({
      isLast: true,
      isRunning: false,
      speaking: false,
      inCharacterReply: false,
    }),
    false,
  );
  // Speaking while running: action bar stays visible, so the floating badge stays hidden.
  assert.equal(
    shouldShowFloatingResponseModel({
      isLast: true,
      isRunning: true,
      speaking: true,
      inCharacterReply: false,
    }),
    false,
  );
  // Older replies keep the floating badge (controlled by showResponseModel).
  assert.equal(
    shouldShowFloatingResponseModel({
      isLast: false,
      isRunning: false,
      speaking: false,
      inCharacterReply: false,
    }),
    true,
  );
  // Character replies never render the floating badge.
  assert.equal(
    shouldShowFloatingResponseModel({
      isLast: false,
      isRunning: false,
      speaking: false,
      inCharacterReply: true,
    }),
    false,
  );
});

test("AssistantActionBar renders MessageResponseModelTrigger next to MessageTiming, exempts it from size-8, and restores focus", () => {
  const bar = component("AssistantActionBar");
  assert.match(
    bar,
    /not\(\[data-slot=message-timing-trigger\]\):not\(\[data-slot=message-model-trigger\]\)\]:size-8/,
  );
  assert.match(
    bar,
    /<MessageTiming[^>]*\/>\s*<MessageResponseModelTrigger[\s\S]*?buttonRef=\{modelTriggerRef\}/,
  );
  assert.match(
    bar,
    /<MessageResponseDetailsSheet[\s\S]*?returnFocusRef=\{detailsOpenedFromModel \? modelTriggerRef : undefined\}/,
  );
  const floating = component("FloatingResponseModelBadge");
  assert.match(floating, /shouldShowFloatingResponseModel/);
});
