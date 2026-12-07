// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// PATCH /api/chat/threads/{id} is extra="forbid" with range limits; pin what may be sent.

import assert from "node:assert/strict";
import test from "node:test";

import {
  MAX_SKILL_OVERRIDES,
  THREAD_SCOPED_PARAM_KEYS,
  THREAD_SCOPED_SETTING_KEYS,
  hasThreadScopedSettings,
  isThreadOwnedSettingKey,
  isThreadScopedParamKey,
  isThreadScopedSettingKey,
  sanitizeThreadScopedSettings,
  withRunThreadScopedSettings,
} from "../src/features/chat/utils/thread-scoped-settings.ts";

test("a full snapshot survives the round trip", () => {
  const settings = sanitizeThreadScopedSettings({
    reasoningEnabled: true,
    reasoningEffort: "high",
    preserveThinking: true,
    fastMode: true,
    toolsEnabled: true,
    codeToolsEnabled: false,
    imageToolsEnabled: false,
    webFetchToolsEnabled: true,
    deepResearchEnabled: false,
    mcpEnabledForChat: false,
    permissionMode: "auto",
    sandboxLevel: "low",
    ragEnabled: true,
    ragSource: { type: "kb", kbId: "notes" },
    ragMode: "dense",
    ragTopK: 12,
    ragAutoInject: "on",
    ragAutoInjectMinScore: 0.42,
  });

  assert.deepEqual(settings, {
    reasoningEnabled: true,
    reasoningEffort: "high",
    preserveThinking: true,
    fastMode: true,
    toolsEnabled: true,
    codeToolsEnabled: false,
    imageToolsEnabled: false,
    webFetchToolsEnabled: true,
    deepResearchEnabled: false,
    mcpEnabledForChat: false,
    permissionMode: "auto",
    sandboxLevel: "low",
    ragEnabled: true,
    ragSource: { type: "kb", kbId: "notes" },
    ragMode: "dense",
    ragTopK: 12,
    ragAutoInject: "on",
    ragAutoInjectMinScore: 0.42,
  });
});

test("full access is dropped rather than stored on the thread", () => {
  // It disables the sandbox, so it is re-accepted through the warning dialog each session.
  assert.deepEqual(
    sanitizeThreadScopedSettings({ permissionMode: "full" }),
    {},
  );
});

test("out-of-contract values are dropped", () => {
  assert.deepEqual(
    sanitizeThreadScopedSettings({
      toolsEnabled: "yes",
      sandboxLevel: "off",
      ragMode: "vector",
      ragTopK: 51,
      ragAutoInjectMinScore: 1.5,
      ragSource: { type: "kb" },
      reasoningEffort: "extreme",
    }),
    {},
  );
});

test("settings that describe the installation stay out of the snapshot", () => {
  for (const key of [
    "showCanvasMenuItem",
    "collapseHtmlArtifacts",
    "allowArtifactNetworkAccess",
    "searchImages",
    "ragOcrScanned",
    "ragCaptionFigures",
    "researchWebsitePolicy",
    "researchModelTimeoutSeconds",
    "speculativeType",
    "gpuMemoryMode",
    "expandQuantizations",
    "showAllQuantizations",
    "fitOnDeviceOnly",
    "autoTitle",
  ]) {
    assert.equal(isThreadScopedSettingKey(key), false, key);
  }
  assert.deepEqual(
    sanitizeThreadScopedSettings({
      gpuMemoryMode: "manual",
      showCanvasMenuItem: true,
      // Canvas mode is gone; a chat saved with it on restores without it.
      artifactsEnabled: true,
      ragOcrScanned: true,
    }),
    {},
  );
});

test("every thread-scoped key is recognised and non-object input is safe", () => {
  for (const key of THREAD_SCOPED_SETTING_KEYS) {
    assert.equal(isThreadScopedSettingKey(key), true, key);
  }
  assert.deepEqual(sanitizeThreadScopedSettings(null), {});
  assert.deepEqual(sanitizeThreadScopedSettings("toolsEnabled"), {});
  assert.deepEqual(sanitizeThreadScopedSettings([1, 2]), {});
});

test("the legacy confirm toggle is owned by the chat but not stored on it", () => {
  // loadPermissionMode falls back to it, so a per-chat write would go global.
  assert.equal(isThreadOwnedSettingKey("confirmToolCalls"), true);
  assert.equal(isThreadScopedSettingKey("confirmToolCalls"), false);
  assert.deepEqual(
    sanitizeThreadScopedSettings({ confirmToolCalls: true }),
    {},
  );
  for (const key of THREAD_SCOPED_SETTING_KEYS) {
    assert.equal(isThreadOwnedSettingKey(key), true, key);
  }
  assert.equal(isThreadOwnedSettingKey("gpuMemoryMode"), false);
});

test("an empty snapshot reads as no snapshot", () => {
  assert.equal(hasThreadScopedSettings(null), false);
  assert.equal(hasThreadScopedSettings(undefined), false);
  assert.equal(hasThreadScopedSettings({}), false);
  assert.equal(hasThreadScopedSettings({ toolsEnabled: false }), true);
});

test("the sampling params and the system prompt travel with the chat", () => {
  const settings = sanitizeThreadScopedSettings({
    temperature: 0.2,
    topP: 0.85,
    topK: 40,
    minP: 0.02,
    repetitionPenalty: 1.1,
    presencePenalty: 0.5,
    systemPrompt: "You are a terse reviewer.",
    systemVariables: "name=Ada",
  });
  assert.deepEqual(settings, {
    temperature: 0.2,
    topP: 0.85,
    topK: 40,
    minP: 0.02,
    repetitionPenalty: 1.1,
    presencePenalty: 0.5,
    systemPrompt: "You are a terse reviewer.",
    systemVariables: "name=Ada",
  });
  for (const key of Object.keys(settings)) {
    assert.ok(isThreadScopedSettingKey(key), key);
    assert.ok(isThreadOwnedSettingKey(key), key);
  }
});

// extra="forbid" refuses the whole body on one bad field.
test("a sampling value outside the slider range is dropped", () => {
  assert.deepEqual(
    sanitizeThreadScopedSettings({
      temperature: 2.5,
      topP: -0.1,
      topK: 101,
      minP: 2,
      repetitionPenalty: 0.5,
      presencePenalty: 3,
    }),
    {},
  );
  assert.deepEqual(
    sanitizeThreadScopedSettings({ temperature: 2, topP: 0, topK: 100 }),
    { temperature: 2, topP: 0, topK: 100 },
  );
});

// -1 disables top-k and many defaults resolve to it, so it must be kept.
test("the disabled top-k value is kept, and it is the floor", () => {
  assert.deepEqual(sanitizeThreadScopedSettings({ topK: -1 }), { topK: -1 });
  assert.deepEqual(sanitizeThreadScopedSettings({ topK: -2 }), {});
});

test("a non-string prompt is dropped rather than coerced", () => {
  assert.deepEqual(
    sanitizeThreadScopedSettings({ systemPrompt: 12, systemVariables: null }),
    {},
  );
  assert.deepEqual(sanitizeThreadScopedSettings({ systemPrompt: "" }), {
    systemPrompt: "",
  });
});

// Context belongs to the loaded model, not the conversation.
test("the context and the model are not per-chat", () => {
  for (const key of ["maxSeqLength", "maxTokens", "checkpoint"]) {
    assert.equal(isThreadScopedSettingKey(key), false, key);
  }
  assert.deepEqual(
    sanitizeThreadScopedSettings({ maxTokens: 4096, checkpoint: "some/model" }),
    {},
  );
  assert.deepEqual(
    sanitizeThreadScopedSettings({ sandboxLevel: "medium", permissionMode: "full" }),
    {},
  );
  assert.deepEqual(sanitizeThreadScopedSettings({ sandboxLevel: "high" }), {
    sandboxLevel: "high",
  });
});

test("preserveThinking and fastMode are per-chat and validated strictly", () => {
  assert.equal(isThreadScopedSettingKey("preserveThinking"), true);
  assert.equal(isThreadScopedSettingKey("fastMode"), true);
  assert.equal(isThreadScopedParamKey("fastMode"), true);
  assert.equal(isThreadScopedParamKey("preserveThinking"), false);
  assert.ok(THREAD_SCOPED_PARAM_KEYS.includes("fastMode"));
  assert.deepEqual(
    sanitizeThreadScopedSettings({
      preserveThinking: "yes",
      fastMode: 1,
    }),
    {},
  );
  assert.deepEqual(
    sanitizeThreadScopedSettings({
      preserveThinking: false,
      fastMode: true,
    }),
    { preserveThinking: false, fastMode: true },
  );
  const merged = withRunThreadScopedSettings(
    {
      preserveThinking: false,
      params: { fastMode: false, checkpoint: "live-model" },
    },
    {
      preserveThinking: true,
      params: { fastMode: true, checkpoint: "stale-model" },
    },
  );
  assert.equal(merged.preserveThinking, true);
  assert.equal(merged.params.fastMode, true);
  assert.equal(merged.params.checkpoint, "live-model");
});

test("skillsOn and skillOverrides follow backend validation bounds and clone cleanly", () => {
  assert.equal(isThreadScopedSettingKey("skillsOn"), true);
  assert.equal(isThreadScopedSettingKey("skillOverrides"), true);
  assert.equal(isThreadOwnedSettingKey("skillsOn"), true);
  assert.equal(isThreadOwnedSettingKey("skillOverrides"), true);

  assert.deepEqual(
    sanitizeThreadScopedSettings({
      skillsOn: "yes",
      skillOverrides: "not-an-object",
    }),
    {},
  );
  assert.deepEqual(
    sanitizeThreadScopedSettings({
      skillsOn: null,
      skillOverrides: {
        "valid-skill": true,
        con: false,
        BadCase: true,
        "double--dash": true,
        "-leading": true,
        "trailing-": true,
        ["a".repeat(65)]: true,
        "non-bool": 1,
      },
    }),
    {
      skillsOn: null,
      skillOverrides: { "valid-skill": true },
    },
  );
  assert.equal(hasThreadScopedSettings({ skillsOn: null }), true);
  assert.equal(hasThreadScopedSettings({ skillOverrides: {} }), true);

  const oversized: Record<string, boolean> = {};
  for (let i = 0; i < MAX_SKILL_OVERRIDES + 5; i += 1) {
    oversized[`skill-${i}`] = i % 2 === 0;
  }
  const capped = sanitizeThreadScopedSettings({ skillOverrides: oversized });
  assert.equal(Object.keys(capped.skillOverrides ?? {}).length, MAX_SKILL_OVERRIDES);

  const ownedOverrides = { alpha: false };
  const merged = withRunThreadScopedSettings(
    {
      skillsOn: true,
      skillOverrides: { beta: true },
      params: { checkpoint: "live" },
    },
    {
      skillsOn: false,
      skillOverrides: ownedOverrides,
      params: { checkpoint: "stale" },
    },
  );
  assert.equal(merged.skillsOn, false);
  assert.deepEqual(merged.skillOverrides, { alpha: false });
  assert.notEqual(merged.skillOverrides, ownedOverrides);
});

test("a send keeps its own chat's state when another chat opens during its preflight", async () => {
  const { runStateAfterPreflight } = await import("../src/features/chat/utils/thread-scoped-settings.ts");
  const a = { activeThreadId: "a", threadScopedSettingsPending: false, sandboxLevel: "high", skillsOn: false };
  const b = { activeThreadId: "b", threadScopedSettingsPending: false, sandboxLevel: "low", skillsOn: true };
  assert.equal(runStateAfterPreflight(b, a, "a"), a, "switched away: the send uses chat A's snapshot");
  assert.equal(runStateAfterPreflight(a, a, "a"), a);
  const aLater = { ...a, sandboxLevel: "low" };
  assert.equal(runStateAfterPreflight(aLater, a, "a"), aLater, "still on A: its live edits count");
  assert.equal(runStateAfterPreflight(b, { ...a, threadScopedSettingsPending: true }, "a"), null);
  // A send for a chat that was not on screen at send keeps the live state, as before.
  assert.equal(runStateAfterPreflight(b, b, "a"), b);
  assert.equal(runStateAfterPreflight(b, a, undefined), b);

  const { readFileSync } = await import("node:fs");
  const adapter = readFileSync(new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url), "utf8");
  const before = adapter.indexOf("const stateBeforePreflight =");
  const hydrate = adapter.indexOf("await useChatRuntimeStore.getState().hydratePersistedSettings();");
  assert.ok(before >= 0 && before < hydrate, "snapshot taken before the first preflight await");
  assert.match(
    adapter,
    /let runtime = useChatRuntimeStore\.getState\(\);\s*(?:\/\/[^\n]*\n\s*)*const preflightRuntime = runStateAfterPreflight\(runtime, stateBeforePreflight, runThreadId\);/,
  );
  assert.match(adapter, /runtime = preflightRuntime;/);
  assert.match(
    adapter,
    /const stateBeforePreflight =\s*takeStateAtSend<ChatRuntimeState>\(unstable_threadId\) \?\? useChatRuntimeStore\.getState\(\);/,
  );
  // The history write the provider awaits comes first, so the provider takes the send-time state.
  const provider = readFileSync(new URL("../src/features/chat/runtime-provider.tsx", import.meta.url), "utf8");
  const record = provider.indexOf("rememberStateAtSend(options.unstable_threadId, useChatRuntimeStore.getState());");
  assert.ok(record > 0 && record < provider.indexOf("await waitForRunStartHistoryAppend("));
});

test("the send-time state is handed over once, per chat", async () => {
  const { rememberStateAtSend, takeStateAtSend } = await import("../src/features/chat/utils/thread-scoped-settings.ts");
  const a = { activeThreadId: "a" };
  rememberStateAtSend("a", a);
  rememberStateAtSend(undefined, { activeThreadId: "x" });
  assert.equal(takeStateAtSend("b"), undefined);
  assert.equal(takeStateAtSend("a"), a);
  assert.equal(takeStateAtSend("a"), undefined, "consumed");
  assert.equal(takeStateAtSend(undefined), undefined);
});
