// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { getExternalReasoningCapabilities, providerModelReplaysReasoning, providerSupportsPreserveThinking, thinkingIsOff } = await import("../src/features/chat/provider-capabilities.ts");
const { providerLiveCatalogKey, resolveModelCatalogEntry, setProviderModelCatalog } = await import("../src/features/chat/model-catalog.ts");
const { reportsServedControls } = await import("../src/features/chat/served-model-catalog.ts");
const source = readFileSync(new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url), "utf8");
const tree = ts.createSourceFile("adapter.ts", source, ts.ScriptTarget.Latest, true);
let replayExpression = "";
let payloadExpression = "";
let thinkingOffStatement = "";
function visit(node: ts.Node): void {
  if (ts.isVariableDeclaration(node) && node.name.getText(tree) === "replayReasoning") {
    replayExpression = node.initializer!.getText(tree);
  }
  if (ts.isSpreadAssignment(node) && node.getText(tree).includes("providerSupportsPreserveThinking")) {
    payloadExpression = node.expression.getText(tree);
  }
  if (ts.isIfStatement(node) && node.expression.getText(tree).includes("thinkingIsOff")) {
    thinkingOffStatement = node.getText(tree);
  }
  ts.forEachChild(node, visit);
}
visit(tree);
assert.ok(replayExpression && payloadExpression && thinkingOffStatement);
// Evaluates the real send-path expressions rather than a copied policy.
const evaluateWithModel = new Function("providerSupportsPreserveThinking", "externalProvider", "runtime", "isExternalRequest",
  "providerModelReplaysReasoning", "externalSelection",
  `return { replay: ${replayExpression}, fields: ${payloadExpression} };`) as
  (supports: typeof providerSupportsPreserveThinking, provider: {providerType: string; baseUrl?: string}, runtime: {preserveThinking: boolean}, external: boolean,
    replays: typeof providerModelReplaysReasoning, selection: {modelId: string}) =>
    {replay: boolean; fields: {preserve_thinking?: boolean}};
const evaluate = (
  supports: typeof providerSupportsPreserveThinking,
  provider: {providerType: string; baseUrl?: string},
  runtime: {preserveThinking: boolean},
  external: boolean,
  modelId = "m",
) => evaluateWithModel(supports, provider, runtime, external, providerModelReplaysReasoning, {modelId});

test("llama.cpp and vLLM send the selected value and replay reasoning only when enabled", () => {
  for (const providerType of ["llama_cpp", "vllm"]) {
    for (const enabled of [true, false]) {
      const result = evaluate(providerSupportsPreserveThinking, {providerType}, {preserveThinking: enabled}, true);
      assert.deepEqual(result, {replay: enabled, fields: {preserve_thinking: enabled}});
    }
  }
  assert.match(source, /pruneOutboundHistory\(messages, replayReasoning\)/);
  // A character chat's messages are shaped first; reasoning replay is the same argument either way.
  assert.match(
    source,
    /outboundHistory = characterOutbound\(characterRun, renderedMessages\);[^]*?outboundMessages = outboundHistory\s*\.flatMap\(\(message, index\) => \{[^]{0,200}?const serialized = toOpenAIMessages\(\s*message,\s*replayReasoning,/,
  );
});

test("the switch of a connection starts at what its server said about the template", () => {
  const connection = {id: "c1", baseUrl: "http://localhost:8080/v1"};
  for (const providerType of ["llama_cpp", "vllm", "unsloth_studio"]) {
    assert.equal(reportsServedControls({...connection, providerType} as never), true);
    setProviderModelCatalog(providerLiveCatalogKey(providerType, connection), [
      {id: "keeps", reasoning: {preserve_thinking_default: true}}, {id: "drops", reasoning: {}},
    ]);
    const read = (id: string, from = connection) => resolveModelCatalogEntry(providerType, id, from)?.preserveThinking;
    assert.deepEqual([read("keeps"), read("drops")], [true, false]);
    assert.equal(read("keeps", {...connection, id: "c2"}), undefined);
  }
  for (const providerType of ["openai", "ollama", "openrouter"]) {
    assert.equal(reportsServedControls({...connection, providerType} as never), false);
  }
  const page = readFileSync(new URL("../src/features/chat/chat-page.tsx", import.meta.url), "utf8");
  assert.match(page, /preserve_thinking_default: resolveModelCatalogEntry\(/);
  // On both selection paths, and when the server's answer lands after the selection.
  assert.equal(page.match(/connectionPreserveThinking\(\w+, selec/g)?.length, 3);
});

test("a custom connection offers the switch only where its engine can keep thoughts", () => {
  const connection = {id: "c9", baseUrl: "http://localhost:8080/v1"};
  setProviderModelCatalog(providerLiveCatalogKey("custom", connection), [
    {id: "keeps", reasoning: {supports_preserve_thinking: true, preserve_thinking_default: true}},
    {id: "drops", reasoning: {supports_preserve_thinking: false}},
  ]);
  const reasoningConfig = {enabled: true, style: "chat_template_kwargs.enable_thinking"};
  const sent = (modelId: string, fields: object) => evaluate(providerSupportsPreserveThinking, {...connection, providerType: "custom", ...fields} as never, {preserveThinking: true}, true, modelId);
  assert.deepEqual(sent("keeps", {reasoningConfig}), {replay: true, fields: {preserve_thinking: true}});
  const not = {replay: false, fields: {}};
  assert.deepEqual([sent("drops", {reasoningConfig}), sent("unknown", {reasoningConfig})], [not, not]);
  for (const fields of [{}, {reasoningConfig: {...reasoningConfig, enabled: false}}, {reasoningConfig, apiType: "responses"}]) {
    assert.deepEqual(sent("keeps", fields), not);
  }
});

test("switching providers never leaks a retained enabled preference", () => {
  for (const providerType of ["custom", "openai", "ollama", "anthropic"]) {
    assert.deepEqual(evaluate(providerSupportsPreserveThinking, {providerType}, {preserveThinking: true}, true),
      {replay: false, fields: {}});
  }
  assert.equal(evaluate(providerSupportsPreserveThinking, {providerType: ""}, {preserveThinking: false}, false).replay, true);
});

test("kimi-k3 replays reasoning whatever the preserve toggle says; k2.6 does not", () => {
  for (const enabled of [true, false]) {
    assert.deepEqual(
      evaluate(providerSupportsPreserveThinking, {providerType: "kimi"}, {preserveThinking: enabled}, true, "kimi-k3"),
      {replay: true, fields: {}},
    );
    assert.equal(
      evaluate(providerSupportsPreserveThinking, {providerType: "kimi"}, {preserveThinking: enabled}, true, "kimi-k2.6").replay,
      false,
    );
  }
});

test("minimax replays reasoning whatever the preserve toggle says", () => {
  for (const enabled of [true, false]) {
    assert.deepEqual(
      evaluate(providerSupportsPreserveThinking, {providerType: "minimax"}, {preserveThinking: enabled}, true, "MiniMax-M3.1-Flash"),
      {replay: true, fields: {}},
    );
  }
});

test("deepseek replays reasoning whatever the preserve toggle says", () => {
  for (const enabled of [true, false]) {
    assert.deepEqual(
      evaluate(providerSupportsPreserveThinking, {providerType: "deepseek"}, {preserveThinking: enabled}, true, "deepseek-flash"),
      {replay: true, fields: {}},
    );
  }
});

test("a custom connection replays reasoning only when it points at DeepSeek's API", () => {
  const replays = (baseUrl: string) =>
    evaluate(providerSupportsPreserveThinking, {providerType: "custom", baseUrl}, {preserveThinking: false}, true, "deepseek-flash").replay;
  assert.equal(replays("https://api.deepseek.com"), true);
  assert.equal(replays("https://api.deepseek.com/v1"), true);
  assert.equal(replays("https://api.deepseek.com.example.com/v1"), false);
  assert.equal(replays("https://gateway.example.com/v1"), false);
});

test("a connection gets no earlier thoughts while its model's Thinking is off", () => {
  const send = new Function(
    "providerSupportsPreserveThinking", "providerModelReplaysReasoning", "thinkingIsOff",
    "externalReasoningCaps", "externalProvider", "externalSelection", "isExternalRequest", "runtime",
    `${thinkingOffStatement}\nreturn [${replayExpression}, ${payloadExpression}];`,
  );
  const sent = (modelId: string, reasoningEnabled: boolean) =>
    ["llama_cpp", "vllm", "unsloth_studio"].map((providerType) => {
      const caps = getExternalReasoningCapabilities(providerType, modelId);
      // The store can still hold what another model can do.
      const other = { supportsReasoning: false, supportsReasoningOff: false, reasoningEffort: "high", preserveThinking: true };
      const [replay, fields] = send(
        providerSupportsPreserveThinking, providerModelReplaysReasoning, thinkingIsOff,
        caps, { providerType }, { modelId }, true, { ...other, reasoningEnabled },
      );
      assert.deepEqual(fields, { preserve_thinking: replay });
      return replay;
    });
  const model = "unsloth/Qwen3.5-9B-GGUF";
  assert.deepEqual(sent(model, true), [true, true, true]);
  assert.deepEqual(sent(model, false), [false, false, false]);
  assert.deepEqual(sent("a-model-without-a-switch", false), [true, true, true]);
});
