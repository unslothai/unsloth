// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");
const { tryAdoptServerActiveModel } = await import(
  "../src/features/chat/lib/apply-inference-status-to-store.ts"
);
const { buildResearchInferenceRequest } = await import("../src/features/chat/research-inference-request.ts");
const { buildLocalTokenCountReasoning: tokenCountReasoning } = await import("../src/features/chat/utils/token-count-reasoning.ts");
const caps = await import("../src/features/chat/provider-capabilities.ts");

const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");
const run = (code: string, names: Record<string, unknown>) =>
  new Function(
    ...Object.keys(names),
    ts.transpileModule(code, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } }).outputText,
  )(...Object.values(names));

function between(start: string, end: string): string {
  const from = ADAPTER.indexOf(start);
  const to = ADAPTER.indexOf(end, from);
  assert.ok(from >= 0 && to > from, start);
  return ADAPTER.slice(from, to);
}

function countFields(state: unknown): unknown {
  const body = between("export function buildLocalTokenCountReasoning", "// Never for a temporary chat").replace("export ", "");
  return run(`${body}; return buildLocalTokenCountReasoning(state);`, {
    state,
    useChatRuntimeStore,
    tokenCountReasoning,
    ...caps,
  });
}

function requestFields(runtime: ReturnType<typeof useChatRuntimeStore.getState>): unknown {
  const body = between("const localReasoningFields: ReasoningRequestFields =", "const contextReasoningKey").replace(": ReasoningRequestFields", "");
  const localReasoningEffort = caps.clampReasoningEffortToLevels(
    runtime.reasoningEffort, runtime.reasoningEffortLevels, runtime.reasoningEffortDefault);
  return run(`${body}; return localReasoningFields;`, { runtime, ...runtime, localReasoningEffort, ...caps });
}

function researchFields(file: string, state: ReturnType<typeof useChatRuntimeStore.getState>) {
  const call = readSrc(file).match(/reasoningRequested: (researchReasoningRequested\(runtime\)),/);
  assert.ok(call, file);
  const { enableThinking, reasoningEffort } = buildResearchInferenceRequest({
    checkpoint: "local", temperature: 1, topP: 1, maxTokens: 1,
    reasoningRequested: run(`return ${call[1]};`, { runtime: state, ...caps }) as boolean,
    reasoningStyle: state.reasoningStyle,
    reasoningEffort: state.reasoningEffort,
    reasoningEffortLevels: state.reasoningEffortLevels,
    clampReasoningEffort: (effort, levels) => caps.clampReasoningEffortToLevels(effort, levels, state.reasoningEffortDefault),
  });
  return { enableThinking, reasoningEffort };
}
const RESEARCH = ["features/chat/api/chat-adapter.ts", "features/chat/components/research-activity-panel.tsx"];

async function adopt(style: string, levels: string[], saved = {}) {
  useChatRuntimeStore.setState(useChatRuntimeStore.getInitialState(), true);
  await useChatRuntimeStore.getState().hydratePersistedSettings();
  assert.equal(await tryAdoptServerActiveModel({ status: {
    active_model: "unsloth/Some-Model-GGUF", is_gguf: true, is_vision: false, loading: [], loaded: [],
    supports_reasoning: true, reasoning_style: style, reasoning_effort_levels: levels, context_length: 8192,
  } } as Parameters<typeof tryAdoptServerActiveModel>[0]), true);
  const store = useChatRuntimeStore.getState();
  store.setActiveThreadId("old");
  store.applyThreadScopedSettings("old", { reasoningEnabled: false, ...saved });
  const state = useChatRuntimeStore.getState();
  assert.equal(state.reasoningEnabled, "reasoningEnabled" in saved);
  return state;
}

test("local counts leave an unanswered preserve-thinking switch to the server without auto-compaction", () => {
  const state = {
    ...useChatRuntimeStore.getState(),
    supportsReasoning: false,
    supportsPreserveThinking: true,
    preserveThinking: true,
    autoCompactEnabled: false,
  };
  assert.deepEqual(countFields(state), {});
  assert.deepEqual(countFields({ ...state, autoCompactEnabled: true }), { preserve_thinking: true });
  assert.deepEqual(countFields({ ...state, preserveThinking: false }), { preserve_thinking: false });
});

test("a model without an off level gets the level the picker shows in a chat saved with thinking off", async () => {
  const state = await adopt("reasoning_effort", ["low", "medium", "high", "xhigh"]);
  assert.equal(state.reasoningEffort, "medium");
  assert.deepEqual(requestFields(state), { reasoning_effort: "medium" });
  assert.deepEqual(countFields(state), { reasoning_effort: "medium" });
});

test("models with an off level keep thinking off", async () => {
  const gated = await adopt("enable_thinking_effort", ["low", "high"]);
  assert.deepEqual(requestFields(gated), { enable_thinking: false });
  assert.deepEqual(countFields(gated), { enable_thinking: false });
  const plain = await adopt("enable_thinking", []);
  assert.deepEqual(requestFields(plain), { thinking: { type: "disabled" } });
  assert.deepEqual(countFields(plain), { enable_thinking: false });
});

test("Deep Research sends the level the chat request sends", async () => {
  const cases = [
    { levels: ["low", "medium", "high"], saved: {}, sent: "medium" },
    { levels: ["low", "medium", "high"], saved: { reasoningEffort: "none" }, sent: "low" },
    { levels: ["none", "low", "high"], saved: { reasoningEffort: "none" }, sent: "none" },
    { levels: ["none", "low", "high"], saved: { reasoningEffort: "none", reasoningEnabled: true }, sent: "none" },
  ] as const;
  for (const { levels, saved, sent } of cases) {
    const state = await adopt("reasoning_effort", [...levels], saved);
    assert.deepEqual(requestFields(state), { reasoning_effort: sent });
    for (const file of RESEARCH) {
      assert.deepEqual(researchFields(file, state), { enableThinking: undefined, reasoningEffort: sent });
    }
  }
  const gated = await adopt("enable_thinking_effort", ["low", "high"]);
  for (const file of RESEARCH) {
    assert.deepEqual(researchFields(file, gated), { enableThinking: false, reasoningEffort: undefined });
  }
});

test("an effort provider with an off level stays off", () => {
  assert.equal(caps.reasoningIsOn({ reasoningEnabled: false, reasoningStyle: "reasoning_effort", supportsReasoningOff: true }), false);
});
