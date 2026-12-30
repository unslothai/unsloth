// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { useCompareReasoningStore, withComparePaneReasoning } = await import(
  "../src/features/chat/stores/compare-reasoning-store.ts"
);

const runtime = { reasoningEnabled: true, reasoningEffort: "medium" as const, other: 1 };

test("each compare pane sends its own thinking; an unset pane follows the global choice", () => {
  useCompareReasoningStore.setState({ byPair: {}, capsByPane: {} });
  assert.equal(withComparePaneReasoning(runtime, "model1", "pair"), runtime);
  const { setChoice } = useCompareReasoningStore.getState();
  setChoice("pair", "model1", { enabled: false });
  setChoice("pair", "model2", { effort: "high" });
  assert.deepEqual(withComparePaneReasoning(runtime, "model1", "pair"), {
    ...runtime,
    reasoningEnabled: false,
  });
  assert.deepEqual(withComparePaneReasoning(runtime, "model2", "pair"), {
    ...runtime,
    reasoningEffort: "high",
  });
  for (const modelType of [undefined, "base", "lora"]) {
    assert.equal(withComparePaneReasoning(runtime, modelType, "pair"), runtime);
  }
  setChoice("pair", "lora", { enabled: false });
  assert.equal(withComparePaneReasoning(runtime, "lora", "pair").reasoningEnabled, false);
  assert.equal(withComparePaneReasoning(runtime, "base", "pair"), runtime);
});

test("recording a pane's capabilities keeps its thinking choice", () => {
  useCompareReasoningStore.setState({ byPair: {}, capsByPane: {} });
  const { setChoice, setCaps } = useCompareReasoningStore.getState();
  setChoice("pair", "model1", { effort: "low" });
  setCaps("model1", {
    forId: "unsloth/Qwen3.8-27B-GGUF",
    supportsReasoning: true,
    reasoningAlwaysOn: false,
    reasoningStyle: "enable_thinking_effort",
    supportsReasoningOff: true,
    reasoningEffortLevels: ["low", "medium", "high"],
  });
  const pane = useCompareReasoningStore.getState();
  assert.equal(pane.byPair.pair?.model1?.effort, "low");
  assert.equal(pane.capsByPane.model1?.forId, "unsloth/Qwen3.8-27B-GGUF");
});

test("compare's composer has no Thinking pill; each pane sets and sends its own", () => {
  const composer = readSrc("features/chat/shared-composer.tsx");
  assert.doesNotMatch(composer, /unsloth-thinking-pill|showReasoningControl/);
  assert.match(composer, /ensureModelLoaded\(model1, "model1"\)/);
  assert.match(composer, /ensureModelLoaded\(model2, "model2"\)/);
  assert.match(
    composer,
    /withComparePaneReasoning\(\s*\{\s*\.\.\.paneState,\s*supportsReasoning: resp\.supports_reasoning \?\? false,\s*reasoningAlwaysOn: resp\.reasoning_always_on \?\? false,\s*\.\.\.reasoningCapsFromLoad\(resp\),\s*\},\s*pane,\s*draftId,\s*\)\.reasoningEnabled/,
  );
  assert.match(
    readSrc("features/chat/api/chat-adapter.ts"),
    /const comparePane = options\.pairId \? options\.modelType : undefined;\s*runtime = withComparePaneQwenSampling\(\s*withComparePaneReasoning\(runtime, comparePane, options\.pairId\),\s*comparePane,\s*\);/,
  );
  const hook = readSrc("components/assistant-ui/composer-model-picker/use-composer-reasoning.ts");
  assert.match(hook, /if \(pane\) \{\s*setCompareThinking\(pane\.pairId, pane\.key, \{\s*enabled: true,/);
  assert.match(hook, /if \(pane\) \{\s*setCompareThinking\(pane\.pairId, pane\.key, \{ enabled: false \}\);\s*return;/);
});

test("the compare composer strip takes the wallpaper wash, not an opaque background", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const shell = page.slice(page.indexOf("function CompareShell"), page.indexOf("function LoraCompareContent"));
  assert.match(shell, /data-wallpaper-reading-surface=""\s*className="shrink-0 bg-background/);
});

test("LoRA compare's pane headers carry each side's thinking", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const lora = page.slice(page.indexOf("const LoraCompareContent"), page.indexOf("composerModelChipShown"));
  assert.match(lora, /\{t\("chatCompare\.baseModel"\)\}\s*<\/span>\s*<ComparePaneThinking pairId=\{pairId\} pane="base" modelId=\{checkpoint\} align="start" \/>/);
  assert.match(lora, /\{t\("chatCompare\.fineTuned"\)\}\s*<\/span>\s*<ComparePaneThinking pairId=\{pairId\} pane="lora" modelId=\{checkpoint\} align="end" \/>/);
  const control = readSrc("features/chat/compare-pane-thinking.tsx");
  assert.match(control, /useComposerReasoning\(\{ key: pane, pairId, id: modelId \}\)/);
});

test("Kimi's Search and a pane's Thinking exclude each other, as the backend requires", () => {
  const hook = readSrc("components/assistant-ui/composer-model-picker/use-composer-reasoning.ts");
  assert.match(
    hook,
    /if \(pane\) \{\s*setCompareThinking\(pane\.pairId, pane\.key, \{\s*enabled: true,[\s\S]*?\}\);\s*if \(isKimiExternal && toolsEnabled\) setToolsEnabled\(false, \{ persist: false \}\);\s*return;/,
  );
  const composer = readSrc("features/chat/shared-composer.tsx");
  assert.equal(composer.match(/setToolsEnabled\(next\);\s*syncKimiPaneThinking\(next\);/g)?.length, 2);
  assert.match(
    composer,
    /kimiSearchExcludesThinking\(provider\?\.providerType, ext\.modelId\)\) \{\s*setCompareThinking\(draftId, pane, \{ enabled: !searchOn \}\);/,
  );
});

test("single chat, which also runs as base, never takes a LoRA compare pane's choice", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const single = page.slice(page.lastIndexOf("<ChatRuntimeProvider"));
  assert.match(single, /^<ChatRuntimeProvider\s+modelType="base"/);
  assert.doesNotMatch(single.slice(0, single.indexOf(">")), /pairId/);
  useCompareReasoningStore.setState({ byPair: {}, capsByPane: {} });
  useCompareReasoningStore.getState().setChoice("pair", "base", { enabled: false });
  assert.equal(withComparePaneReasoning(runtime, undefined, "pair"), runtime);
  useCompareReasoningStore.setState({ byPair: {}, capsByPane: {} });
});

test("a pane's old Off choice never turns off a model that always thinks", () => {
  useCompareReasoningStore.setState({ byPair: {}, capsByPane: {} });
  useCompareReasoningStore.getState().setChoice("pair", "model1", { enabled: false, effort: "high" });
  const gptOss = { ...runtime, supportsReasoning: true, reasoningAlwaysOn: false, supportsReasoningOff: false };
  const sent = withComparePaneReasoning(gptOss, "model1", "pair");
  assert.equal(sent.reasoningEnabled, true);
  assert.equal(sent.reasoningEffort, "high");
  const toggleable = { ...gptOss, supportsReasoningOff: true };
  assert.equal(withComparePaneReasoning(toggleable, "model1", "pair").reasoningEnabled, false);
  useCompareReasoningStore.setState({ byPair: {}, capsByPane: {} });
});

// An unloaded pane shows its own model's default (Qwen4 high), the level its re-run sends.
test("an unloaded compare pane clamps with its cached model default", () => {
  const hook = readSrc("components/assistant-ui/composer-model-picker/use-composer-reasoning.ts");
  assert.match(hook, /reasoningEffortLevels,\s*reasoningEffortDefault,\s*\}\);/);
  assert.match(
    hook,
    /caps \? caps\.fallbackEffort : localCaps \? \(localCaps\.reasoningEffortDefault \?\? null\) : reasoningEffortDefault/,
  );
});
