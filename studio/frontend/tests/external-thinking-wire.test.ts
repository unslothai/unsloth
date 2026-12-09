// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type { CustomReasoningConfig } from "../src/features/chat/custom-reasoning.ts";

import { installLocalStorageFake, readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
installLocalStorageFake();

const { getExternalReasoningCapabilities } = await import(
  "../src/features/chat/provider-capabilities.ts"
);
const { requestParsesThinkTags } = await import(
  "../src/features/chat/utils/chat-generation-recovery.ts"
);

const { customReasoningRequestFields } = await import("../src/features/chat/custom-reasoning.ts");

type Caps = ReturnType<typeof getExternalReasoningCapabilities>;

// Runs the adapter's own external reasoning expressions, so the test follows the shipped code.
function externalReasoningFields(
  caps: Caps,
  reasoningEnabled: boolean,
  effort = "high",
  externalProvider?: { providerType: string; reasoningConfig?: CustomReasoningConfig },
): unknown {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const enabledAt = adapter.indexOf("const externalReasoningEnabled =");
  const fieldsAt = adapter.indexOf("const externalReasoningFields", enabledAt);
  assert.ok(enabledAt > 0 && fieldsAt > enabledAt, "the adapter's external reasoning fields moved");
  const enabled = adapter.slice(adapter.indexOf("=", enabledAt) + 1, adapter.indexOf(";", enabledAt));
  const fields = adapter.slice(adapter.indexOf("=", fieldsAt) + 1, adapter.indexOf(";", fieldsAt)).trim();
  const build = new Function(
    "externalReasoningCaps",
    "reasoningEnabled",
    "selectedExternalEffort",
    "fallbackExternalEffort",
    "externalProvider",
    "customReasoningRequestFields",
    `const externalReasoningEnabled = ${enabled};\nreturn ${fields};`,
  );
  return build(caps, reasoningEnabled, effort, "high", externalProvider, customReasoningRequestFields);
}

test("an always-on catalog model sends thinking on even when the chat stored it off", () => {
  const magistral = getExternalReasoningCapabilities("mistral", "magistral-small");
  assert.equal(magistral.reasoningStyle, "enable_thinking");
  assert.equal(magistral.supportsReasoningOff, false);
  assert.deepEqual(externalReasoningFields(magistral, false), { thinking: { type: "enabled" } });
});

test("every Thinking control resolves reasoning for the id the adapter sends, not the router's last pick", () => {
  const modelArguments = (relative: string): string[] => {
    const calls = [...readSrc(relative).matchAll(/getExternalReasoningCapabilities\(\s*[^,]+,\s*(?:\/\/[^\n]*\n\s*)?([^,]+),/g)];
    assert.ok(calls.length > 0, relative);
    return calls.map((match) => match[1].trim().replace("?.", "."));
  };
  assert.deepEqual(modelArguments("features/chat/api/chat-adapter.ts"), ["externalSelection.modelId"]);
  assert.deepEqual(
    modelArguments("components/assistant-ui/composer-model-picker/use-composer-reasoning.ts"),
    ["externalSelection.modelId"],
  );
  assert.doesNotMatch(readSrc("features/chat/shared-composer.tsx"), /getExternalReasoningCapabilities\(/);
  assert.equal(getExternalReasoningCapabilities("openrouter", "openrouter/free").reasoningStyle, "enable_thinking");
});

test("a toggleable catalog model still sends the stored choice", () => {
  const qwen = getExternalReasoningCapabilities("qwen", "qwen3.5-plus");
  assert.equal(qwen.reasoningStyle, "enable_thinking");
  assert.equal(qwen.supportsReasoningOff, true);
  assert.deepEqual(externalReasoningFields(qwen, false), { thinking: { type: "disabled" } });
  assert.deepEqual(externalReasoningFields(qwen, true), { thinking: { type: "enabled" } });
});

test("the shipped adapter sends Custom controls only for the selected connection's opt-in", () => {
  for (const style of ["reasoning_effort", "reasoning", "thinking", "chat_template_kwargs.enable_thinking"] as const) {
    const reasoningConfig = { enabled: true, style };
    const custom = { providerType: "custom", reasoningConfig };
    const caps = getExternalReasoningCapabilities("custom", "same-model", { reasoningConfig });
    const effort = style === "reasoning_effort" || style === "reasoning";
    assert.deepEqual(externalReasoningFields(caps, true, "low", custom),
      effort ? { reasoning_effort: "low" } : { thinking: { type: "enabled" } });
    assert.deepEqual(externalReasoningFields(caps, false, "high", custom),
      effort ? { reasoning_effort: "none" } : { thinking: { type: "disabled" } });
    const disabled = { providerType: "custom", reasoningConfig: { ...reasoningConfig, enabled: false } };
    assert.deepEqual(externalReasoningFields(caps, true, "high", disabled), {});
    assert.deepEqual(externalReasoningFields(caps, true, "high", { providerType: "custom" }), {});
  }
});

test("an external effort of none reads as thinking off", () => {
  const gpt = getExternalReasoningCapabilities("openai", "gpt-5.1");
  assert.equal(gpt.reasoningStyle, "reasoning_effort");
  assert.ok(gpt.reasoningEffortLevels.includes("none"));
  assert.equal(requestParsesThinkTags(externalReasoningFields(gpt, true, "none") as object), false);
  assert.equal(requestParsesThinkTags(externalReasoningFields(gpt, true, "high") as object), true);
});

test("a Remote Unsloth model gets the same thinking controls as on llama.cpp", () => {
  for (const model of ["unsloth/Qwen3.5-9B-GGUF", "unsloth/gpt-oss-20b-GGUF"]) {
    const remote = getExternalReasoningCapabilities("unsloth_studio", model);
    assert.equal(remote.supportsReasoning, true, model);
    assert.deepEqual(remote, getExternalReasoningCapabilities("llama_cpp", model));
  }
});

test("a Remote Unsloth connection offers Preserve thinking like llama.cpp", async () => {
  const { providerSupportsPreserveThinking } = await import(
    "../src/features/chat/provider-capabilities.ts"
  );
  assert.equal(providerSupportsPreserveThinking("unsloth_studio"), true);
  assert.equal(providerSupportsPreserveThinking("custom"), false);
});

test("a Remote Unsloth turn carries the id Stop posts, so the relay can be cancelled by it", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const body = adapter.slice(adapter.indexOf("model: externalSelection.modelId,"));
  const stream = body.indexOf("stream: true,");
  const remote = body.indexOf("REMOTE_UNSLOTH_PROVIDER_TYPE");
  assert.ok(remote > 0 && remote < stream, "the external request body no longer checks the provider");
  assert.match(body.slice(remote, stream), /\{ cancel_id: cancelId \}/);
});
