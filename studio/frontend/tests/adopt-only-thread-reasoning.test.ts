// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: storage } = installLocalStorageFake();
storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { persistReasoningEnabled } = await import(
  "../src/features/model-picker/components/model-selector/reasoning-enabled-pin.ts"
);
const { resolvePreserveThinkingOnLoad, useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
const { applyActiveModelStatusToStore } = await import(
  "../src/features/chat/lib/apply-inference-status-to-store.ts"
);

const OTHER_MODEL = "external::demo::other-model";
const LOCAL_QWEN36 = "unsloth/Qwen3.6-4B";

test("async adoptOnly settling after applyThreadScopedSettings does not clobber paired thread reasoningEnabled, reasoningEffort, or preserveThinking", async () => {
  settingsHttp.settings = {
    preserveThinking: false,
    reasoningEnabled: false,
    reasoningEffort: "low",
  };
  await useChatRuntimeStore.getState().hydratePersistedSettings();
  useChatRuntimeStore.getState().setPreserveThinking(false);
  assert.equal(resolvePreserveThinkingOnLoad({ supports_preserve_thinking: true, preserve_thinking_default: false }), false);

  // Per-model pin disagrees with the target chat's saved reasoningEnabled.
  persistReasoningEnabled(LOCAL_QWEN36, false);

  const store = useChatRuntimeStore.getState();
  store.setCheckpoint(OTHER_MODEL, null);
  store.setActiveThreadId("paired-thread");
  store.applyThreadScopedSettings("paired-thread", {
    reasoningEnabled: true,
    reasoningEffort: "high",
    preserveThinking: true,
  });

  // Simulate selectModel(..., { adoptOnly: true }) settling AFTER ThreadScopedSettingsSync paired the thread.
  store.setCheckpoint(LOCAL_QWEN36, null);
  applyActiveModelStatusToStore(
    {
      active_model: LOCAL_QWEN36,
      model_identifier: LOCAL_QWEN36,
      supports_reasoning: true,
      reasoning_always_on: false,
      reasoning_style: "enable_thinking_effort",
      reasoning_effort_levels: ["low", "medium", "high"],
      reasoning_effort_default: "low",
      supports_preserve_thinking: true,
      preserve_thinking_default: false,
      supports_tools: true,
    } as never,
    {
      previousCheckpoint: OTHER_MODEL,
      previousGgufVariant: null,
      adoptOnly: true,
    },
  );

  const after = useChatRuntimeStore.getState();
  assert.equal(after.reasoningEnabled, true);
  assert.equal(after.reasoningEffort, "high");
  assert.equal(after.preserveThinking, true);
});

test("async adoptOnly with no reasoning pin still does not overwrite paired thread reasoningEnabled with heuristic default", () => {
  storage.delete(`unsloth_model_reasoning_enabled::${LOCAL_QWEN36}`);
  const store = useChatRuntimeStore.getState();
  store.setCheckpoint(OTHER_MODEL, null);
  store.setActiveThreadId("paired-thread-2");
  store.applyThreadScopedSettings("paired-thread-2", {
    reasoningEnabled: true,
    reasoningEffort: "medium",
    preserveThinking: false,
  });

  store.setCheckpoint(LOCAL_QWEN36, null);
  applyActiveModelStatusToStore(
    {
      active_model: LOCAL_QWEN36,
      model_identifier: LOCAL_QWEN36,
      supports_reasoning: true,
      reasoning_always_on: false,
      reasoning_style: "enable_thinking_effort",
      reasoning_effort_levels: ["low", "medium", "high"],
      reasoning_effort_default: "low",
      supports_preserve_thinking: true,
      preserve_thinking_default: true,
    } as never,
    {
      previousCheckpoint: OTHER_MODEL,
      previousGgufVariant: null,
      adoptOnly: true,
    },
  );

  const after = useChatRuntimeStore.getState();
  assert.equal(after.reasoningEnabled, true);
  assert.equal(after.reasoningEffort, "medium");
  assert.equal(after.preserveThinking, false);
});

test("use-chat-model-runtime and chat-page pass adoptOnly / threadScopedOverride protections on auto-switch", () => {
  const runtimeHook = readFileSync(
    new URL("../src/features/chat/hooks/use-chat-model-runtime.ts", import.meta.url),
    "utf8",
  );
  const page = readFileSync(
    new URL("../src/features/chat/chat-page.tsx", import.meta.url),
    "utf8",
  );
  assert.match(
    runtimeHook,
    /applyActiveModelStatusToStore\(confirmedStatus,\s*\{\s*previousCheckpoint:\s*selectedCheckpoint,\s*previousGgufVariant,\s*\.\.\.\(adoptOnly \? \{ adoptOnly: true \} : \{\}\),?\s*\}\)/,
  );
  assert.match(
    page,
    /const adoptedEffort = meta\?\.adoptOnly\s*\? threadScopedOverride\("reasoningEffort"\)\s*: undefined;/,
  );
  assert.match(
    page,
    /const adoptedPreserveThinking = meta\?\.adoptOnly\s*\? threadScopedOverride\("preserveThinking"\)\s*: undefined;/,
  );
});
