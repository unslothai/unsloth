// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "@typescript/typescript6";
import {
  apiCompactionRequestFields,
  autoCompactPercentForModel,
  cloudCompactionTrigger,
  ggufCompactionRequestFields,
  normalizeAutoCompactPercentByModel,
  normalizeAutoCompactTokens,
  parseAutoCompactPercent,
  parseAutoCompactPercentByModel,
} from "../src/features/chat/utils/auto-compaction.ts";

import { readSrc } from "./helpers/kit.ts";

test("auto-compact on sends truncate_oldest and no policy of its own", () => {
  // the server applies UNSLOTH_CONTEXT_POLICY because Studio no longer exposes context_policy.
  assert.deepEqual(
    ggufCompactionRequestFields({ isGguf: true, autoCompactEnabled: true }),
    { context_overflow: "truncate_oldest" },
  );
});

test("a character chat compacts by dropping its oldest turns, without a checkpoint", () => {
  assert.deepEqual(
    ggufCompactionRequestFields({ isGguf: true, autoCompactEnabled: true, rolling: true }),
    { context_overflow: "truncate_oldest", context_policy: "rolling" },
  );
  // Off stays off, and /compact is still the user's own checkpoint.
  assert.deepEqual(
    ggufCompactionRequestFields({ isGguf: true, autoCompactEnabled: false, rolling: true }),
    { context_overflow: "error" },
  );
  assert.deepEqual(
    ggufCompactionRequestFields({ isGguf: true, autoCompactEnabled: true, rolling: true, compactNow: true }),
    { context_overflow: "truncate_oldest", compact_context: true },
  );
  // The reply and the context meter's count both send it, so the meter prices the same prompt.
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /rolling: characterRun != null/);
  // The meter's history reports whether it was built from a character run, and its extras pass that on.
  assert.match(adapter, /rolling: characterRun != null,\n  \};/);
  assert.match(adapter, /localCompactionFields\(state, rolling\)/);
});

test("auto-compact off sends an explicit error overflow policy", () => {
  assert.deepEqual(
    ggufCompactionRequestFields({ isGguf: true, autoCompactEnabled: false }),
    { context_overflow: "error" },
  );
});

test("external models never opt into GGUF compaction", () => {
  assert.deepEqual(
    ggufCompactionRequestFields({ isGguf: false, autoCompactEnabled: true }),
    {},
  );
});

test("a managed vLLM or SGLang model compacts like a local GGUF", () => {
  assert.deepEqual(
    ggufCompactionRequestFields({
      isGguf: false,
      isManagedEngine: true,
      autoCompactEnabled: true,
    }),
    { context_overflow: "truncate_oldest" },
  );
  assert.deepEqual(
    ggufCompactionRequestFields({
      isGguf: false,
      isManagedEngine: true,
      autoCompactEnabled: false,
    }),
    { context_overflow: "error" },
  );
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /runtime\.loadedEngine !== "auto"/);
  assert.match(readSrc("features/chat/utils/local-request-fields.ts"), /isManagedEngine: state\.loadedEngine !== "auto"/);
  // A queued turn keeps the engine it was queued against, like loadedIsGguf / loadedIsMlx.
  assert.match(readSrc("features/chat/utils/queued-chat-run-settings.ts"), /"loadedEngine",/);
  assert.match(adapter, /isManagedEngine: isManagedEngineForCompaction/);
});

test("an NPU model compacts like a local GGUF, and /compact reaches it", () => {
  const options = { isGguf: false, isNpu: true, autoCompactEnabled: true };
  assert.deepEqual(ggufCompactionRequestFields(options), {
    context_overflow: "truncate_oldest",
  });
  assert.deepEqual(
    ggufCompactionRequestFields({ ...options, autoCompactEnabled: false }),
    { context_overflow: "error" },
  );
  assert.deepEqual(
    ggufCompactionRequestFields({ ...options, autoCompactEnabled: false, compactNow: true }),
    { context_overflow: "truncate_oldest", compact_context: true },
  );
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(readSrc("features/chat/utils/local-request-fields.ts"), /isNpu: isNpuModelId\(state\.params\.checkpoint\)/);
  assert.match(adapter, /isNpuForCompaction = isNpuModelId\(params\.checkpoint\)/);
  assert.match(adapter, /isNpu: isNpuForCompaction/);
  assert.match(adapter, /isGgufForCompaction \|\| isMlxForCompaction \|\| isNpuForCompaction/);
});

test("nothing still offers the removed compaction style", () => {
  for (const file of [
    "features/settings/tabs/chat-tab.tsx",
    "features/chat/stores/chat-runtime-store.ts",
    "features/chat/utils/chat-settings-storage.ts",
    "features/chat/utils/queued-chat-run-settings.ts",
    "features/chat/api/chat-settings-api.ts",
    "features/chat/api/chat-adapter.ts",
    "features/chat/utils/auto-compaction.ts",
    "features/settings/settings-search.ts",
    "i18n/locales/en.ts",
  ]) {
    assert.doesNotMatch(
      readSrc(file),
      /contextPolicy|compactionHeadroomRatio|compactionStyle|compactionDescription/,
      `${file} still carries the removed compaction style`,
    );
  }
});

test("the chat adapter sends compaction fields through the shared helper", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /ggufCompactionRequestFields\(/);
  // Via isServedByLlamaCpp, not a catalog row: /api/models/list can replace the loaded row.
  assert.match(adapter, /isGguf: isGgufForCompaction/);
  assert.match(adapter, /loadedIsGguf: runtime\.loadedIsGguf/);
  assert.match(adapter, /isServedByLlamaCpp\(/);
  // The value must derive from THIS turn's messages only (durable-gate.ts).
  assert.match(adapter, /image_base64: findLatestUserImageBase64\(currentTurnMessages\)/);
});

test("a queued run keeps its own model's llama.cpp verdict after the picker moves on", async () => {
  const { registerBundlerResolver, installLocalStorageFake } = await import(
    "./helpers/kit.ts"
  );
  registerBundlerResolver();
  installLocalStorageFake();
  const { snapshotQueuedChatRunSettings } = await import(
    "../src/features/chat/utils/queued-chat-run-settings.ts"
  );
  const { isServedByLlamaCpp, loadedContextFields } = await import(
    "../src/features/model-picker/model-config/per-model-config.ts"
  );

  // An Ollama GGUF has no .gguf suffix and no quant, so loadedIsGguf is the only evidence.
  const resident = {
    params: { checkpoint: "ollama-manifest:%2Fhome%2Fu%2F.ollama%2Fmanifests%2Fq" },
    activeGgufVariant: null,
    activeNativePathToken: null,
    loadedIsGguf: true,
    loadedContextLength: 8192,
    autoCompactEnabled: true,
  };
  const queued = snapshotQueuedChatRunSettings(
    resident as unknown as Parameters<typeof snapshotQueuedChatRunSettings>[0],
  );

  const live = {
    ...resident,
    params: { checkpoint: "external::openai::gpt-5" },
    activeGgufVariant: null,
    activeNativePathToken: null,
    ...loadedContextFields(null),
  };
  const runtime = { ...live, ...queued };

  const isGguf = isServedByLlamaCpp({
    loadedIsGguf: runtime.loadedIsGguf,
    activeGgufVariant: runtime.activeGgufVariant,
    activeNativePathToken: runtime.activeNativePathToken,
    checkpoint: runtime.params.checkpoint,
  });
  assert.equal(isGguf, true);
  assert.deepEqual(
    ggufCompactionRequestFields({
      isGguf,
      autoCompactEnabled: runtime.autoCompactEnabled,
    }),
    { context_overflow: "truncate_oldest" },
  );
});

test("MLX chats opt in on the backend's own report and honor disabling auto compaction", () => {
  const options = { isGguf: false, isMlx: true, autoCompactEnabled: true };
  assert.deepEqual(ggufCompactionRequestFields(options), {
    context_overflow: "truncate_oldest",
  });
  assert.deepEqual(
    ggufCompactionRequestFields({ ...options, autoCompactEnabled: false }),
    { context_overflow: "error" },
  );
  // loadedIsMlx is authoritative because isGguf already uses isServedByLlamaCpp.
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /isMlx: isMlxForCompaction/);
  assert.match(
    adapter,
    /isMlxForCompaction =\s*!isExternalModelId\(params\.checkpoint\) && runtime\.loadedIsMlx === true/,
  );
});

test("an API model compacts a quarter short of its published window and sends that window", () => {
  assert.deepEqual(
    apiCompactionRequestFields({ autoCompactEnabled: true, contextLength: 200_000 }),
    {
      context_overflow: "truncate_oldest",
      compaction_threshold: 150_000,
      context_window: 200_000,
    },
  );
});

test("a window past the request ceiling still sends a threshold the server accepts", () => {
  assert.deepEqual(
    apiCompactionRequestFields({ autoCompactEnabled: true, contextLength: 10_000_000 }),
    {
      context_overflow: "truncate_oldest",
      compaction_threshold: 2_000_000,
      context_window: 10_000_000,
    },
  );
});

test("an API model sends nothing with auto-compact off", () => {
  assert.deepEqual(
    apiCompactionRequestFields({ autoCompactEnabled: false, contextLength: 200_000 }),
    {},
  );
  assert.deepEqual(
    apiCompactionRequestFields({ autoCompactEnabled: false, contextLength: null }),
    {},
  );
});

test("a self-hosted connection with no catalogued window still asks the server to compact", async () => {
  const { registerBundlerResolver, installLocalStorageFake } = await import(
    "./helpers/kit.ts"
  );
  registerBundlerResolver();
  installLocalStorageFake();
  const { resolveModelCatalogEntry } = await import(
    "../src/features/chat/model-catalog.ts"
  );
  for (const providerType of ["custom", "llama_cpp", "vllm"]) {
    const contextLength = resolveModelCatalogEntry(providerType, "qwen3-next")?.contextLength;
    assert.equal(contextLength ?? null, null, providerType);
    // the backend derives the threshold from the self-hosted server's reported window
    assert.deepEqual(
      apiCompactionRequestFields({ autoCompactEnabled: true, contextLength }),
      { context_overflow: "truncate_oldest" },
      providerType,
    );
  }
});

test("external requests carry their catalogued window and respect the subscription opt-in", async () => {
  const { registerBundlerResolver, installLocalStorageFake } = await import(
    "./helpers/kit.ts"
  );
  registerBundlerResolver();
  installLocalStorageFake();
  const { resolveModelCatalogEntry } = await import(
    "../src/features/chat/model-catalog.ts"
  );
  const window = resolveModelCatalogEntry("anthropic", "claude-haiku-4-5")?.contextLength;
  assert.equal(window, 200_000);

  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(
    adapter,
    /apiCompactionRequestFields\(\{\s*autoCompactEnabled: externalProvider\.providerType === "openai_codex"\s*\? externalProvider\.codexAutoCompact === true\s*:\s*runtime\.autoCompactEnabled,\s*contextLength: resolveModelCatalogEntry\(\s*externalProvider\.providerType,\s*externalModelId,\s*\)\?\.contextLength,/,
  );
});

test("a provider compaction is kept on the turn and replayed only to API models", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /toolEvent\.type === "compaction_block"/);
  assert.match(adapter, /providerCompaction,\n/);
  assert.match(
    adapter,
    /isExternalRequest\s*\?\s*withProviderCompaction\(message, serialized, \{[\s\S]*providerType: toExternalBackendProviderType\([\s\S]*externalProvider\?\.providerType,[\s\S]*modelId: externalSelection\?\.modelId,/,
  );
});

test("provider compaction persistence keeps summary and encrypted state together", async () => {
  const {
    providerCompactionConnectionKey,
    providerCompactionForTarget,
    providerCompactionPart,
  } =
    await import("../src/features/chat/utils/provider-compaction.ts");

  assert.deepEqual(
    providerCompactionPart({
      type: "compaction_block",
      content: "Earlier conversation summary",
      encrypted_content: "opaque-compaction",
    }),
    {
      type: "compaction",
      content: "Earlier conversation summary",
      encrypted_content: "opaque-compaction",
    },
  );
  const connectionKey = providerCompactionConnectionKey(
    "provider-a",
    "https://first.openai.azure.com/openai/v1",
    "responses",
  );
  assert.ok(connectionKey);
  const origin = {
    providerCompaction: {
      type: "compaction",
      content: "summary",
      encrypted_content: "opaque-compaction",
    },
    providerCompactionProviderType: "anthropic",
    providerCompactionModelId: "claude-opus-4-7",
    providerCompactionConnectionKey: connectionKey,
  };
  assert.deepEqual(
    providerCompactionForTarget(
      origin,
      "anthropic",
      "claude-opus-4-7",
      connectionKey,
    ),
    origin.providerCompaction,
  );
  assert.equal(
    providerCompactionForTarget(origin, "openai", "gpt-5.4", connectionKey),
    null,
  );
  assert.equal(
    providerCompactionForTarget(
      origin,
      "anthropic",
      "claude-sonnet-5",
      connectionKey,
    ),
    null,
  );
  assert.equal(
    providerCompactionForTarget(
      {},
      "anthropic",
      "claude-opus-4-7",
      connectionKey,
    ),
    null,
  );
  assert.equal(
    providerCompactionForTarget(
      origin,
      "anthropic",
      "claude-opus-4-7",
      providerCompactionConnectionKey(
        "provider-b",
        "https://first.openai.azure.com/openai/v1",
        "responses",
      ),
    ),
    null,
  );
  assert.equal(
    providerCompactionForTarget(
      origin,
      "anthropic",
      "claude-opus-4-7",
      providerCompactionConnectionKey(
        "provider-a",
        "https://second.openai.azure.com/openai/v1",
        "responses",
      ),
    ),
    null,
  );
});

test("provider compaction replay stays on the tool-loop subturn that produced it", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const start = adapter.indexOf("function providerCompactionAssistant(");
  assert.ok(start >= 0);
  const declaration = adapter.slice(start, adapter.indexOf("\n}", start) + 2);
  const providerCompactionAssistant = new Function(
    `${ts.transpileModule(declaration, {
      compilerOptions: { target: ts.ScriptTarget.ES2022 },
    }).outputText}; return providerCompactionAssistant;`,
  )() as (
    messages: Record<string, unknown>[],
    afterToolCalls: number,
  ) => Record<string, unknown> | undefined;

  const first = {
    role: "assistant",
    content: null,
    tool_calls: [{ id: "first" }],
  };
  const second = {
    role: "assistant",
    content: null,
    tool_calls: [{ id: "second" }],
  };
  const final = { role: "assistant", content: "done" };
  const replay = [
    first,
    { role: "tool", content: "one", tool_call_id: "first" },
    second,
    { role: "tool", content: "two", tool_call_id: "second" },
    final,
  ];

  assert.equal(providerCompactionAssistant(replay, 0), first);
  assert.equal(providerCompactionAssistant(replay, 1), second);
  assert.equal(providerCompactionAssistant(replay, 2), final);
  assert.match(
    adapter,
    /providerCompactionAfterToolCalls = toolCallParts\.filter\([\s\S]*toolCallPartSurvivesOpenAIReplay\(part\)[\s\S]*\)\.length/,
  );
});

test("Auto-compact at is a whole percent of the window, typed with or without %", () => {
  assert.equal(parseAutoCompactPercent(""), null);
  assert.equal(parseAutoCompactPercent("60"), 60);
  assert.equal(parseAutoCompactPercent(" 85 % "), 85);
  for (const bad of ["5", "101", "50.5", "lots", "-20"]) {
    assert.throws(() => parseAutoCompactPercent(bad), /Auto-compact at/);
  }
  assert.equal(normalizeAutoCompactTokens(2_000_000), 1_200_000);
});

test("a percent becomes that share of whichever window the model has", () => {
  for (const window of [128_000, 1_000_000]) {
    assert.deepEqual(
      apiCompactionRequestFields({
        autoCompactEnabled: true,
        contextLength: window,
        autoCompactPercent: 50,
      }),
      {
        context_overflow: "truncate_oldest",
        compaction_percent: 50,
        compaction_threshold: window / 2,
        compaction_uncapped: true,
        context_window: window,
      },
    );
  }
  assert.deepEqual(
    apiCompactionRequestFields({
      autoCompactEnabled: true,
      contextLength: null,
      autoCompactPercent: 60,
    }),
    { context_overflow: "truncate_oldest", compaction_percent: 60 },
  );
  assert.equal(
    cloudCompactionTrigger({
      contextLength: 200_000,
      autoCompactTokens: 30_000,
      autoCompactPercent: 90,
    }),
    180_000,
  );
});

test("a model's own percent wins over the connection's", () => {
  const provider = {
    autoCompactPercent: 80,
    autoCompactPercentByModel: { "qwen3:32b": 50 },
  };
  assert.equal(autoCompactPercentForModel(provider, "qwen3:32b"), 50);
  assert.equal(autoCompactPercentForModel(provider, "gpt-oss:20b"), 80);
  assert.equal(autoCompactPercentForModel({}, "qwen3:32b"), undefined);
});

test("per-model percent drafts save only listed models and skip blanks", () => {
  assert.deepEqual(
    parseAutoCompactPercentByModel({ a: "50%", b: "", gone: "60" }, ["a", "b"]),
    { a: 50 },
  );
  assert.throws(
    () => parseAutoCompactPercentByModel({ a: "5" }, ["a"]),
    /^Error: a: Auto-compact at must be/,
  );
  assert.deepEqual(normalizeAutoCompactPercentByModel({ a: 50, b: 5, c: "x" }), {
    a: 50,
  });
  assert.equal(normalizeAutoCompactPercentByModel({ b: 5 }), undefined);
});
