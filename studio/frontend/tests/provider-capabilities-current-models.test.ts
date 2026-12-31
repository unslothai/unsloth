// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const {
  clampReasoningEffortToLevels,
  reasoningEffortOnLoad,
  getExternalMaxOutputTokens,
  getExternalReasoningCapabilities,
  getProviderCapabilities,
  limitSamplingTemperature,
  kimiSearchExcludesThinking,
  providerHostsCodeExecution,
  providerModelReplaysReasoning,
  providerSupportsBuiltinCodeExecution,
  providerSupportsBuiltinImageGeneration,

  providerSupportsBuiltinWebSearch,
  providerSupportsFastMode,
  providerSupportsPreserveThinking,
  resolveExternalReasoningEffort,
} = await import("../src/features/chat/provider-capabilities.ts");

test("OpenRouter Mistral 5 offers only supported controls before the catalog loads", () => {
  for (const id of [
    "mistralai/mistral-5-nano-20261217",
    "mistralai/mistral-5-flash-20261217",
    "mistralai/mistral-5-nano",
    "mistralai/mistral-5-flash",
    "~mistralai/mistral-5-flash:floor",
  ]) {
    const caps = getExternalReasoningCapabilities("openrouter", id);
    assert.equal(caps.reasoningAlwaysOn, true, id);
    assert.equal(caps.supportsReasoningOff, false, id);
    assert.equal(caps.reasoningStyle, "reasoning_effort", id);
    assert.deepEqual(caps.reasoningEffortLevels, ["low", "high", "max"], id);
    assert.equal(caps.defaultEffort, "high", id);
    assert.deepEqual(getProviderCapabilities("openrouter", undefined, id), {
      temperature: false, topP: true, topK: false, minP: false,
      repetitionPenalty: false, presencePenalty: true,
    }, id);
  }
  assert.equal(getProviderCapabilities("openrouter", undefined, "mistralai/mistral-5-nano-custom")?.temperature, true);
  assert.equal(getProviderCapabilities("custom", undefined, "mistralai/mistral-5-nano")?.temperature, true);
});

test("Gemini image replies are enabled for the native Vertex endpoint", () => {
  const model = "gemini-3.1-flash-image";
  const vertex = "https://aiplatform.googleapis.com/v1/publishers/google/models";
  assert.equal(providerSupportsBuiltinImageGeneration("vertex", model, vertex), true);
  assert.equal(providerSupportsBuiltinImageGeneration("vertex", model, "https://aiplatform.googleapis.com/v1beta1/projects/demo/locations/global/endpoints/openapi"), false);
  assert.equal(providerSupportsBuiltinImageGeneration("gemini", model, "https://generativelanguage.googleapis.com"), true);
  assert.equal(providerSupportsBuiltinImageGeneration("gemini", model, "https://example.com"), false);
});

test("Gemini Lite image output stays within its published limit", () => {
  assert.equal(getExternalMaxOutputTokens("gemini", "gemini-3.1-flash-lite-image"), 4096);
});

test("Gemini 4 and 3.7/3.8 Flash omit presencePenalty and clamp reasoning to low..high", () => {
  for (const model of [
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
  ]) {
    const caps = getProviderCapabilities("gemini", undefined, model);
    assert.equal(caps?.presencePenalty, false, model);
    assert.equal(caps?.temperature, true, model);
    const reasoning = getExternalReasoningCapabilities("gemini", model);
    assert.equal(reasoning.supportsReasoning, true, model);
    assert.equal(reasoning.supportsReasoningOff, false, model);
    assert.deepEqual([...reasoning.reasoningEffortLevels], ["low", "medium", "high"], model);
    assert.equal(getExternalMaxOutputTokens("gemini", model), 65536, model);
  }
  assert.equal(getProviderCapabilities("gemini", undefined, "gemini-2.5-flash")?.presencePenalty, true);
  assert.equal(getProviderCapabilities("gemini", undefined, "gemini-3.5-flash")?.presencePenalty, true);
});

test("Gemini 3.6 Flash and 3.x Flash Lite omit presencePenalty but keep minimal", () => {
  for (const model of [
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
  ]) {
    assert.equal(
      getProviderCapabilities("gemini", undefined, model)?.presencePenalty,
      false,
      model,
    );
    const reasoning = getExternalReasoningCapabilities("gemini", model);
    assert.deepEqual(
      [...reasoning.reasoningEffortLevels],
      ["minimal", "low", "medium", "high"],
      model,
    );
  }
});

test("Gemini Nano Banana 2.1 supports Search grounding", () => {
  assert.equal(providerSupportsBuiltinWebSearch("gemini", "gemini-nano-banana-2.1"), true);
  assert.equal(providerSupportsBuiltinWebSearch("gemini", "gemini-2.5-flash-image"), false);
});

const {
  providerModelSupportsStudioTools,
  providerModelSupportsVision,
  setProviderModelCapabilities,
} = await import("../src/features/chat/external-providers.ts");

const { codeToolCanRun, selectCodeToolNames } = await import(
  "../src/features/chat/api/code-tool-placement.ts"
);

test("Claude 5 and Opus 4.8 expose the adaptive effort ladder", () => {
  for (const model of [
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
  ]) {
    const caps = getExternalReasoningCapabilities("anthropic", model);
    assert.equal(caps.supportsReasoning, true, model);
    assert.equal(caps.supportsReasoningOff, true, model);
    assert.deepEqual(
      [...caps.reasoningEffortLevels],
      ["none", "low", "medium", "high", "xhigh", "max"],
      model,
    );
  }
});

test("Fable 5 thinks always, so no off switch is offered", () => {
  // Fable/Mythos 5 reject `thinking.type: "disabled"` with HTTP 400
  const caps = getExternalReasoningCapabilities("anthropic", "claude-fable-5");
  assert.equal(caps.supportsReasoning, true);
  assert.equal(caps.supportsReasoningOff, false);
  assert.ok(![...caps.reasoningEffortLevels].includes("none"));
});

test("Opus 5.5 cannot turn thinking off, Sonnet 5.5 can", () => {
  const opus = getExternalReasoningCapabilities("anthropic", "claude-opus-5-5");
  assert.equal(opus.supportsReasoning, true);
  assert.equal(opus.supportsReasoningOff, false);
  assert.ok(![...opus.reasoningEffortLevels].includes("none"));
  const sonnet = getExternalReasoningCapabilities("anthropic", "claude-sonnet-5-5");
  assert.equal(sonnet.supportsReasoningOff, true);
});

test("Codex fast mode applies to subscription models only", () => {
  assert.equal(providerSupportsFastMode("openai_codex", "gpt-6-astra"), true);
  assert.equal(providerSupportsFastMode("openai_codex", "gpt-5.4-mini"), false);
  assert.equal(providerSupportsFastMode("openai_codex", null), false);
  assert.equal(providerSupportsFastMode("openai", "gpt-6-astra"), false);
});

test("Codex fast mode follows the plan catalog when it says", async () => {
  const { setProviderModelCapabilities } = await import("../src/features/chat/external-providers.ts");
  setProviderModelCapabilities("openai_codex", {
    "gpt-6-astra": { fast: false },
    "gpt-5.4-mini": { fast: true },
  });
  try {
    assert.equal(providerSupportsFastMode("openai_codex", "gpt-6-astra"), false);
    assert.equal(providerSupportsFastMode("openai_codex", "gpt-5.4-mini"), true);
    assert.equal(providerSupportsFastMode("openai_codex", "gpt-5.5"), true);
  } finally {
    setProviderModelCapabilities("openai_codex", undefined);
  }
});

test("Anthropic fast mode is offered on Opus 5 / 4.8 only", () => {
  for (const model of ["claude-opus-5", "claude-opus-4-8-2026-02-01"]) {
    assert.equal(providerSupportsFastMode("anthropic", model), true, model);
  }
  // 4.7 rejects `speed`; 4.6 accepts it without changing response speed
  for (const model of ["claude-opus-4-7", "claude-opus-4-6", "claude-sonnet-5"]) {
    assert.equal(providerSupportsFastMode("anthropic", model), false, model);
  }
});

test("the gpt-5.6 family gets the gpt-5.5 reasoning ladder", () => {
  for (const model of ["gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"]) {
    const caps = getExternalReasoningCapabilities("openai", model);
    assert.equal(caps.supportsReasoning, true, model);
    assert.equal(caps.supportsReasoningOff, true, model);
    // the API rejects "minimal" on this family
    assert.deepEqual(
      [...caps.reasoningEffortLevels],
      ["none", "low", "medium", "high", "xhigh"],
      model,
    );
    assert.equal(getExternalMaxOutputTokens("openai", model), 128000, model);
  }
});

test("Astra exposes mandatory reasoning with its full effort ladder", () => {
  const caps = getExternalReasoningCapabilities("openai_codex", "gpt-6-astra");
  assert.equal(caps.supportsReasoning, true);
  assert.equal(caps.reasoningStyle, "reasoning_effort");
  assert.equal(caps.supportsReasoningOff, false);
  assert.deepEqual(
    [...caps.reasoningEffortLevels],
    ["low", "medium", "high", "xhigh", "max"],
  );
  for (const effort of ["none", "minimal"] as const) {
    assert.equal(clampReasoningEffortToLevels(effort, caps.reasoningEffortLevels), "low");
  }
  assert.equal(clampReasoningEffortToLevels("max", caps.reasoningEffortLevels), "max");
});

test("a narrower local ladder clamps to the nearest rung, not to the weakest", () => {
  const qwen38 = ["low", "medium", "xhigh"] as const;

  assert.equal(clampReasoningEffortToLevels("high", qwen38), "medium");
  assert.equal(clampReasoningEffortToLevels("max", qwen38), "xhigh");
  for (const effort of qwen38) {
    assert.equal(clampReasoningEffortToLevels(effort, qwen38), effort);
  }
  assert.equal(clampReasoningEffortToLevels("none", qwen38), "low");
  assert.equal(clampReasoningEffortToLevels("minimal", qwen38), "low");
});

test("the xhigh -> max alias still wins over the neighbour search", () => {
  // Claude 4.6 renamed this rung, so it is not a clamp.
  assert.equal(
    clampReasoningEffortToLevels("xhigh", ["low", "medium", "high", "max"]),
    "max",
  );
});

test("clamping down never lands on thinking-off", () => {
  for (const effort of ["minimal", "low", "medium"] as const) {
    assert.equal(clampReasoningEffortToLevels(effort, ["none", "high"]), "high", effort);
  }
  assert.equal(
    clampReasoningEffortToLevels("minimal", ["none", "low", "medium", "high"]),
    "low",
  );
  assert.equal(clampReasoningEffortToLevels("none", ["none", "high"]), "none");
  assert.equal(clampReasoningEffortToLevels("high", ["none"]), "none");
});

test("the ladder order a caller passes does not change the clamp", () => {
  const ascending = ["low", "medium", "xhigh"] as const;
  const descending = ["xhigh", "medium", "low"] as const;
  for (const effort of ["none", "minimal", "low", "medium", "high", "xhigh", "max"] as const) {
    assert.equal(
      clampReasoningEffortToLevels(effort, descending),
      clampReasoningEffortToLevels(effort, ascending),
      effort,
    );
  }
});

test("every shipped effort ladder is ordered weakest first", () => {
  // The Think menu renders table order and fallbackExternalEffort reads levels[0] as weakest.
  const models: Array<[string, string]> = [
    ["anthropic", "claude-opus-5"],
    ["anthropic", "claude-opus-4-6"],
    ["anthropic", "claude-opus-4-5"],
    ["anthropic", "claude-fable-5"],
    ["openai", "gpt-5.6-sol"],
    ["openai", "gpt-5.5-pro"],
    ["openai", "gpt-5.1-codex-max"],
    ["openai", "gpt-5.1"],
    ["openai", "gpt-5"],
    ["openai", "o3"],
    ["openai_codex", "gpt-6-astra"],
    ["gemini", "gemini-2.5-flash-lite"],
    ["gemini", "gemini-2.5-pro"],
    ["gemini", "gemini-2.5-flash"],
    ["gemini", "gemini-3-pro"],
    ["gemini", "gemini-3-flash"],
    ["mistral", "magistral-medium-latest"],
    ["mistral", "mistral-small-latest"],
    ["openrouter", "openai/gpt-5.5"],
  ];
  const scale = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
  for (const [provider, model] of models) {
    const levels = [
      ...getExternalReasoningCapabilities(provider, model).reasoningEffortLevels,
    ];
    const ranks = levels.map((level) => scale.indexOf(level));
    assert.ok(!ranks.includes(-1), `${model} lists a level off the scale: ${levels}`);
    assert.deepEqual(
      ranks,
      [...ranks].sort((a, b) => a - b),
      `${model} ladder is not weakest first: ${levels}`,
    );
    assert.equal(new Set(levels).size, levels.length, `${model} repeats a level`);
  }
});

test("the effort scale matches the backend's _REASONING_EFFORT_SCALE", () => {
  // Frontend and backend ladders must stay in sync, or the clamp gets a level it cannot rank.
  const here = path.dirname(fileURLToPath(import.meta.url));
  const frontend = readFileSync(
    path.join(here, "../src/features/chat/model-catalog.ts"),
    "utf8",
  );
  const backend = readFileSync(
    path.join(here, "../../backend/core/inference/llama_cpp.py"),
    "utf8",
  );
  const frontendScale = frontend
    .match(/const REASONING_EFFORT_SCALE = \[([\s\S]*?)\] as const/)?.[1]
    .match(/"([a-z]+)"/g)
    ?.map((quoted) => quoted.slice(1, -1));
  const backendScale = backend
    .match(/^_REASONING_EFFORT_SCALE = \(([^)]*)\)/m)?.[1]
    .match(/"([a-z]+)"/g)
    ?.map((quoted) => quoted.slice(1, -1));
  assert.ok(frontendScale, "frontend REASONING_EFFORT_SCALE not found");
  assert.ok(backendScale, "backend _REASONING_EFFORT_SCALE not found");
  assert.deepEqual(frontendScale, backendScale);
});

test("Astra reasoning does not enable unrelated model families", () => {
  for (const model of ["gpt-6-other", "gpt-60-astra"]) {
    assert.equal(getExternalReasoningCapabilities("openai_codex", model).supportsReasoning, false);
  }
});

test("the gpt-5.1 and gpt-5.2 ladders drop minimal for none", () => {
  // From 5.1 on, offering "minimal" fails the turn.
  const ladders: Array<[string, readonly string[]]> = [
    ["gpt-5.2", ["none", "low", "medium", "high", "xhigh"]],
    ["gpt-5.1", ["none", "low", "medium", "high"]],
  ];
  for (const [model, levels] of ladders) {
    const caps = getExternalReasoningCapabilities("openai", model);
    assert.equal(caps.supportsReasoningOff, true, model);
    assert.deepEqual([...caps.reasoningEffortLevels], levels, model);
  }
  // Codex tunings keep reasoning mandatory; only codex-max has xhigh, so it sorts first.
  const codexLadders: Array<[string, readonly string[]]> = [
    ["gpt-5-codex", ["low", "medium", "high"]],
    ["gpt-5.1-codex", ["low", "medium", "high"]],
    ["gpt-5.1-codex-mini", ["low", "medium", "high"]],
    ["gpt-5.1-codex-max", ["low", "medium", "high", "xhigh"]],
  ];
  for (const [model, levels] of codexLadders) {
    const caps = getExternalReasoningCapabilities("openai", model);
    assert.equal(caps.supportsReasoningOff, false, model);
    assert.deepEqual([...caps.reasoningEffortLevels], levels, model);
  }
  const five = getExternalReasoningCapabilities("openai", "gpt-5");
  assert.equal(five.supportsReasoningOff, false);
  assert.deepEqual(
    [...five.reasoningEffortLevels],
    ["minimal", "low", "medium", "high"],
  );
});

test("the chat-latest aliases advertise no reasoning at all", () => {
  // Chat aliases are non-reasoning; advertising it makes the Responses API reject every turn.
  for (const model of [
    "gpt-5-chat-latest",
    "gpt-5.1-chat-latest",
    "gpt-5.2-chat-latest",
    "gpt-5.3-chat-latest",
    // Azure names its deployment without the `-latest` tail.
    "gpt-5-chat",
  ]) {
    const caps = getExternalReasoningCapabilities("openai", model);
    assert.equal(caps.supportsReasoning, false, model);
  }
  for (const model of ["gpt-5.1", "gpt-5.2", "gpt-5", "gpt-5.3-codex"]) {
    assert.equal(
      getExternalReasoningCapabilities("openai", model).supportsReasoning,
      true,
      model,
    );
  }
  assert.equal(
    getExternalReasoningCapabilities("openai", "chatgpt-4o-latest")
      .supportsReasoning,
    false,
  );
});

test("GPT-6 Sol and Luna subscription models use local Tools", () => {
  setProviderModelCapabilities("openai_codex", {
    "gpt-6-sol": { vision: true, studio_tools: true },
    "gpt-6-luna": { vision: true, studio_tools: true },
  });
  for (const model of ["gpt-6-sol", "gpt-6-luna"]) {
    assert.equal(providerModelSupportsStudioTools("openai_codex", model), true);
    assert.equal(providerModelSupportsVision("openai_codex", model), true);
    assert.deepEqual(selectCodeToolNames({
      codeToolsEnabled: true,
      hostedCodeExecutionForThisTurn: providerSupportsBuiltinCodeExecution("openai_codex", model),
      providerHostsCodeExecution: providerHostsCodeExecution("openai_codex"),
    }), { local: ["python", "terminal", "edit_file", "view_image", "present_file"], hosted: [] });
  }
});


test("ChatGPT subscription models expose Unsloth-owned search and local code tools", () => {

  setProviderModelCapabilities("openai_codex", {
    "gpt-5.3-codex-spark": { vision: false, studio_tools: true },
    "gpt-5.4": { vision: true, studio_tools: true },
    "gpt-5.6-sol": { vision: true, studio_tools: true },
    "gpt-6-astra": { vision: true, studio_tools: true },
  });
  for (const model of ["gpt-5.3-codex-spark", "gpt-5.4", "gpt-5.6-sol", "gpt-6-astra"]) {
    const caps = getExternalReasoningCapabilities("openai_codex", model);
    assert.equal(caps.supportsReasoning, true, model);
    assert.equal(caps.reasoningStyle, "reasoning_effort", model);
    assert.equal(getExternalMaxOutputTokens("openai_codex", model), 128000, model);
    assert.equal(providerSupportsBuiltinWebSearch("openai_codex", model), true, model);
    const hostedCodeExecutionForThisTurn = providerSupportsBuiltinCodeExecution(
      "openai_codex",
      model,
    );
    const sandbox = providerHostsCodeExecution("openai_codex");
    assert.deepEqual(
      selectCodeToolNames({
        codeToolsEnabled: true,
        hostedCodeExecutionForThisTurn,
        providerHostsCodeExecution: sandbox,
      }),
      { local: ["python", "terminal", "edit_file", "view_image", "present_file"], hosted: [] },
      model,
    );
    assert.equal(
      codeToolCanRun({
        hostedCodeExecutionForThisTurn,
        providerHostsCodeExecution: sandbox,
        supportsStudioTools: providerModelSupportsStudioTools("openai_codex", model) === true,
      }),
      true,
      model,
    );
  }
});


test("ChatGPT subscription vision gating follows the curated model", () => {

  setProviderModelCapabilities("openai_codex", {
    "gpt-5.3-codex-spark": { vision: false, studio_tools: true },
    "gpt-5.6-sol": { vision: true, studio_tools: true },
  });
  assert.equal(
    providerModelSupportsVision("openai_codex", "gpt-5.3-codex-spark"),
    false,
  );
  assert.equal(providerModelSupportsVision("openai_codex", "gpt-5.6-sol"), true);
});


test("Gemini 3.x minors keep the thinkingLevel ladder", () => {
  // gemini-3.6-flash must not fall through to the 2.5 integer-budget branch
  for (const model of ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3-flash-preview"]) {
    const caps = getExternalReasoningCapabilities("gemini", model);
    assert.equal(caps.reasoningStyle, "reasoning_effort", model);
    assert.deepEqual(
      [...caps.reasoningEffortLevels],
      ["minimal", "low", "medium", "high"],
      model,
    );
  }
  const pro = getExternalReasoningCapabilities("gemini", "gemini-3.1-pro-preview");
  assert.deepEqual([...pro.reasoningEffortLevels], ["low", "medium", "high"]);
});

test("new Anthropic and OpenAI ids keep their max-output cap and code pill", () => {
  for (const model of ["claude-opus-5", "claude-sonnet-5", "claude-opus-4-8"]) {
    assert.equal(getExternalMaxOutputTokens("anthropic", model), 128000, model);
    assert.equal(providerSupportsBuiltinCodeExecution("anthropic", model), true, model);
  }
  assert.equal(
    providerSupportsBuiltinCodeExecution("openai", "gpt-5.6-sol", "https://api.openai.com/v1"),
    true,
  );
});

test("custom Responses exposes OpenAI hosted tools only on managed cloud hosts", () => {
  const model = "gpt-5.5";
  for (const [baseUrl, apiType, expected] of [
    ["https://api.openai.com/v1", "responses", true],
    ["https://team.openai.azure.com/openai/v1", "responses", true],
    ["https://api.openai.com.attacker.example/v1", "responses", false],
    ["https://api.openai.com/v1", "chat_completions", false],
  ] as const) {
    assert.equal(providerSupportsBuiltinCodeExecution("custom", model, baseUrl, apiType), expected);
    assert.equal(providerSupportsBuiltinImageGeneration("custom", model, baseUrl, apiType), expected);
  }
});

test("generic Custom connections use only their explicit max-output override", () => {
  assert.equal(getExternalMaxOutputTokens("custom", "gpt-5.6-sol"), 32768);
  assert.equal(getExternalMaxOutputTokens("custom", "claude-opus-5"), 32768);

  assert.equal(
    getExternalMaxOutputTokens("custom", "any/provider-model", 131072),
    131072,
  );
  assert.equal(getExternalMaxOutputTokens("custom", null, 65536), 65536);

  assert.equal(getExternalMaxOutputTokens("custom", "model", 63), 32768);
  assert.equal(getExternalMaxOutputTokens("custom", "model", 65536.5), 32768);
  assert.equal(
    getExternalMaxOutputTokens("custom", "model", Number.MAX_SAFE_INTEGER + 1),
    32768,
  );

  // The override is provider-owned, so values above the context convention stay valid.
  assert.equal(getExternalMaxOutputTokens("custom", "model", 1048577), 1048577);
  assert.equal(
    getExternalMaxOutputTokens("custom", "model", Number.MAX_SAFE_INTEGER),
    Number.MAX_SAFE_INTEGER,
  );
});

test("a connection override cannot raise a documented per-model cap", () => {
  assert.equal(getExternalMaxOutputTokens("openai", "gpt-5.6-sol", 999999), 128000);
  assert.equal(getExternalMaxOutputTokens("anthropic", "claude-opus-5", 999999), 128000);
  assert.equal(getExternalMaxOutputTokens("openai", "gpt-5.6-sol", 8192), 8192);
  // A vLLM server hosting an id borrowed from OpenAI has no documented cap.
  assert.equal(getExternalMaxOutputTokens("vllm", "gpt-5.6-sol", 131072), 131072);
});

test("earlier Claude 4 and 3.7 Sonnet keep a Thinking control the backend can serve", () => {
  // models.dev has no entry for these, so the catalog alone gives no Thinking control.
  for (const id of [
    "claude-opus-4-1-20250805",
    "claude-opus-4-20250514",
    "claude-sonnet-4-20250514",
    "claude-3-7-sonnet-20250219",
  ]) {
    const caps = getExternalReasoningCapabilities("anthropic", id);
    assert.equal(caps.supportsReasoning, true, id);
    assert.equal(caps.reasoningStyle, "reasoning_effort", id);
    assert.deepEqual([...caps.reasoningEffortLevels], ["none", "low", "medium", "high"], id);
  }
  assert.deepEqual(
    [...getExternalReasoningCapabilities("anthropic", "claude-opus-4-5-20251101").reasoningEffortLevels],
    ["none", "low", "medium", "high"],
  );
  assert.deepEqual(
    [...getExternalReasoningCapabilities("anthropic", "claude-sonnet-4-6-20260219").reasoningEffortLevels],
    ["none", "low", "medium", "high", "max"],
  );
});

test("the Claude sampling panel offers only what the backend sends Anthropic", () => {
  for (const id of [
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
    "claude-3-5-sonnet-20241022",
    "claude-opus-4-20250514",
  ]) {
    const caps = getProviderCapabilities("anthropic", undefined, id);
    assert.equal(caps?.topP, false, id);
    assert.equal(caps?.temperature, true, id);
    assert.equal(caps?.topK, true, id);
  }
  for (const id of [
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-sonnet-5",
    "claude-fable-5",
    "claude-mythos-preview",
    " Claude-Opus-4.7-20260414 ",
  ]) {
    const caps = getProviderCapabilities("anthropic", undefined, id);
    assert.equal(caps?.temperature, false, id);
    assert.equal(caps?.topP, false, id);
    assert.equal(caps?.topK, false, id);
  }
  assert.equal(
    getProviderCapabilities("custom", "chat_completions", "claude-opus-4-7")?.temperature,
    true,
  );
});

// Claiming a sandbox the backend lacks sends code_execution where nothing runs it.
test("hosted Code is only claimed where the backend registry hosts code_execution", () => {
  const here = path.dirname(fileURLToPath(import.meta.url));
  const source = readFileSync(
    path.join(here, "../../backend/core/inference/providers.py"),
    "utf8",
  );
  const start = source.indexOf("PROVIDER_REGISTRY");
  const registry = source.slice(start, source.indexOf("\n}\n", start));
  const entries = [...registry.matchAll(/^ {4}"([a-z0-9_]+)": \{/gm)];
  assert.ok(entries.length > 5, "PROVIDER_REGISTRY moved");
  const backendSandboxes = new Set<string>();
  for (const [i, entry] of entries.entries()) {
    const body = registry.slice(entry.index, entries[i + 1]?.index);
    const hosted = /"hosted_tools":\s*\(([^)]*)\)/.exec(body)?.[1] ?? "";
    if (/"code_execution"/.test(hosted)) backendSandboxes.add(entry[1]);
  }
  assert.ok(backendSandboxes.size > 0, "no provider hosts code_execution");

  const models = [
    "gpt-6-astra",
    "gpt-5.6-sol",
    "gpt-5.5-pro",
    "gpt-5.5",
    "gpt-5.4",
    "claude-opus-4-8",
    "gemini-3-pro",
  ];
  for (const [, providerType] of entries) {
    setProviderModelCapabilities(
      providerType,
      Object.fromEntries(models.map((m) => [m, { studio_tools: true }])),
    );
    assert.equal(
      providerHostsCodeExecution(providerType),
      backendSandboxes.has(providerType),
      providerType,
    );
    for (const model of models) {
      if (providerSupportsBuiltinCodeExecution(providerType, model)) {
        assert.ok(backendSandboxes.has(providerType), `${providerType} ${model}`);
      }
    }
  }
});


test("preserve thinking is available only for explicit llama.cpp and vLLM connections", () => {
  assert.equal(providerSupportsPreserveThinking("llama_cpp"), true);
  assert.equal(providerSupportsPreserveThinking("vllm"), true);
  for (const provider of [undefined, null, "custom", "ollama", "openai", "anthropic", "openrouter"]) {
    assert.equal(providerSupportsPreserveThinking(provider), false);
  }
});

test("MiniMax M4 exposes five effort levels and its documented output limit", () => {
  const caps = getExternalReasoningCapabilities("minimax", "MiniMax-M4");
  assert.equal(caps.supportsReasoning, true);
  assert.equal(caps.reasoningStyle, "reasoning_effort");
  assert.equal(caps.supportsReasoningOff, false);
  assert.deepEqual(caps.reasoningEffortLevels, ["low", "medium", "high", "xhigh", "max"]);
  assert.equal(resolveExternalReasoningEffort({ caps, providerType: "minimax", current: "medium" }), "max");
  assert.equal(getExternalMaxOutputTokens("minimax", "MiniMax-M4"), 262144);
  assert.equal(getExternalMaxOutputTokens("minimax", "MiniMax-M4", 4096), 4096);
});

test("Kimi K3 always thinks at a low/high/max effort and leaves k2.x as they were (#8735)", () => {
  const k3 = getExternalReasoningCapabilities("kimi", "kimi-k3");
  assert.equal(k3.supportsReasoning, true);
  assert.equal(k3.reasoningStyle, "reasoning_effort");
  assert.equal(k3.supportsReasoningOff, false);
  assert.deepEqual([...k3.reasoningEffortLevels], ["low", "high", "max"]);
  assert.equal(clampReasoningEffortToLevels("xhigh", k3.reasoningEffortLevels), "max");
  assert.equal(getExternalMaxOutputTokens("kimi", "kimi-k3"), 1048576);
  assert.equal(getProviderCapabilities("kimi", undefined, "kimi-k3")?.presencePenalty, false);
  assert.equal(kimiSearchExcludesThinking("kimi", "kimi-k3"), false);
  // A fresh chat's medium would clamp down to low; K3's own default is max.
  assert.equal(
    resolveExternalReasoningEffort({ caps: k3, providerType: "kimi", current: "medium" }),
    "max",
  );
  assert.equal(providerModelReplaysReasoning("kimi", "kimi-k3"), true);

  assert.deepEqual(getExternalReasoningCapabilities("kimi", "kimi-k3.1-pro"), k3);
  assert.equal(getProviderCapabilities("kimi", undefined, "kimi-k3.1-pro")?.presencePenalty, false);
  assert.equal(kimiSearchExcludesThinking("kimi", "kimi-k3.1-pro"), false);
  assert.equal(providerModelReplaysReasoning("kimi", "kimi-k3.1-pro"), true);

  const k26 = getExternalReasoningCapabilities("kimi", "kimi-k2.6");
  assert.equal(k26.reasoningStyle, "enable_thinking");
  assert.equal(k26.supportsReasoningOff, true);
  assert.equal(getProviderCapabilities("kimi", undefined, "kimi-k2.6")?.presencePenalty, true);
  assert.equal(getExternalMaxOutputTokens("kimi", "kimi-k2.6"), 32768);
  assert.equal(kimiSearchExcludesThinking("kimi", "kimi-k2.6"), true);
  assert.equal(kimiSearchExcludesThinking("openai", "kimi-k3"), false);
  assert.equal(providerModelReplaysReasoning("kimi", "kimi-k2.6"), false);
});

test("a saved Search choice survives selecting or reloading Kimi K3", () => {
  const chat = path.join(path.dirname(fileURLToPath(import.meta.url)), "../src/features/chat");
  const page = readFileSync(path.join(chat, "chat-page.tsx"), "utf8");
  const capabilities = readFileSync(path.join(chat, "lib/external-model-capabilities.ts"), "utf8");
  assert.doesNotMatch(page, /isKimi|=== "kimi"/);
  assert.match(capabilities, /const isFreshKimiPick =\s*!keepsChoices && kimiSearchExcludesThinking\(/);
});

test("a fresh load starts at the model's own effort default when it is offered", () => {
  const qwen4 = ["low", "high", "xhigh"] as const;

  // Without a default, the global medium clamps down to low.
  assert.equal(reasoningEffortOnLoad("medium", qwen4, null, true), "low");
  assert.equal(reasoningEffortOnLoad("medium", qwen4, "high", true), "high");
  assert.equal(reasoningEffortOnLoad("low", qwen4, "high", true), "high");
  assert.equal(reasoningEffortOnLoad("low", qwen4, "high", false), "low");
  assert.equal(reasoningEffortOnLoad("medium", qwen4, "high", false), "high");
  assert.equal(reasoningEffortOnLoad("medium", ["low", "medium", "xhigh"], "high", true), "medium");
});

test("Run settings omit the sampling parameters removed by the connection", () => {
  for (const type of ["azure", "nvidia", "xai", "perplexity"]) {
    const caps = getProviderCapabilities(type);
    assert.equal(caps?.presencePenalty, false, type);
    assert.equal(caps?.temperature, type !== "azure", type);
    assert.equal(caps?.topP, type !== "azure", type);
  }
  assert.equal(getProviderCapabilities("vllm")?.presencePenalty, true);
});

test("NIM limits preset temperatures without changing them on other connections", () => {
  const nim = getProviderCapabilities("nvidia");
  assert.equal(nim?.maxTemperature, 1);
  assert.equal(limitSamplingTemperature(1.55, nim), 1);
  assert.equal(limitSamplingTemperature(0.7, nim), 0.7);
  for (const type of ["xai", "perplexity", "vllm", null]) {
    assert.equal(limitSamplingTemperature(1.55, getProviderCapabilities(type)), 1.55);
  }
});
