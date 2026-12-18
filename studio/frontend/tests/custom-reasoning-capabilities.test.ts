// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { getExternalReasoningCapabilities } = await import(
  "../src/features/chat/provider-capabilities.ts"
);
const { providerLiveCatalogKey, setProviderModelCatalog } = await import(
  "../src/features/chat/model-catalog.ts"
);

const CUSTOM_CONNECTION = { id: "conn-1", baseUrl: "https://gateway.example/v1" };
const EFFORT_OPTIONS = {
  providerId: CUSTOM_CONNECTION.id,
  baseUrl: CUSTOM_CONNECTION.baseUrl,
  reasoningConfig: { enabled: true, style: "reasoning_effort" },
};

for (const style of [
  "reasoning_effort",
  "reasoning",
  "thinking",
  "chat_template_kwargs.enable_thinking",
]) {
  test(`Custom explicitly opts into ${style}, independently of model or URL`, () => {
    // Structural options keep the red control failing on behavior, not imports.
    const options = { reasoningConfig: { enabled: true, style } };
    const caps = getExternalReasoningCapabilities(
      "custom",
      "unlisted-model",
      options,
    );
    assert.equal(caps.supportsReasoning, true);
    assert.equal(caps.supportsReasoningOff, true);
    assert.equal(
      caps.reasoningStyle,
      ["reasoning_effort", "reasoning"].includes(style)
        ? "reasoning_effort"
        : "enable_thinking",
    );
    if (caps.reasoningStyle === "reasoning_effort") {
      assert.deepEqual(
        [...caps.reasoningEffortLevels],
        ["none", "low", "medium", "high"],
      );
    }
  });
}

test("unconfigured Custom keeps mandatory-reasoning routes always on", () => {
  const caps = getExternalReasoningCapabilities("custom", "deepseek/deepseek-r1", {});
  assert.equal(caps.supportsReasoning, true);
  assert.equal(caps.reasoningAlwaysOn, true);
  assert.equal(caps.supportsReasoningOff, false);
  assert.equal(
    getExternalReasoningCapabilities("custom", "unlisted-model", {}).supportsReasoning,
    false,
  );
});

// #21510: a Custom server publishing OpenRouter-shaped reasoning wins per model.
test("Custom live catalog narrows the ladder per model", () => {
  setProviderModelCatalog(
    providerLiveCatalogKey("custom", CUSTOM_CONNECTION),
    [
      {
        id: "model-b",
        reasoning: { supported_efforts: ["low", "high", "xhigh"], mandatory: false },
      },
      { id: "model-c", reasoning: { supported_efforts: ["none", "low"], mandatory: true } },
    ],
    1,
  );
  const capsB = getExternalReasoningCapabilities("custom", "model-b", EFFORT_OPTIONS);
  assert.equal(capsB.reasoningStyle, "reasoning_effort");
  assert.deepEqual([...capsB.reasoningEffortLevels], ["none", "low", "high", "xhigh"]);
  assert.equal(capsB.supportsReasoningOff, true);

  const capsC = getExternalReasoningCapabilities("custom", "model-c", EFFORT_OPTIONS);
  assert.equal(capsC.reasoningAlwaysOn, true);
  assert.equal(capsC.supportsReasoningOff, false);
  assert.deepEqual([...capsC.reasoningEffortLevels], ["low"]);

  // Unlisted models keep the connection's fixed ladder.
  const capsA = getExternalReasoningCapabilities("custom", "model-a", EFFORT_OPTIONS);
  assert.deepEqual([...capsA.reasoningEffortLevels], ["none", "low", "medium", "high"]);

  // Another connection (different id/url) sees none of this catalog.
  const other = getExternalReasoningCapabilities("custom", "model-b", {
    ...EFFORT_OPTIONS,
    providerId: "conn-2",
  });
  assert.deepEqual([...other.reasoningEffortLevels], ["none", "low", "medium", "high"]);
});
