// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const { sanitizeChatSettings, isEmptyChatSettings, loadLegacyChatSettings } = await import(
  "../src/features/chat/utils/chat-settings-storage.ts"
);

test("settings are sent in one fixed order, whatever order they arrive in", () => {
  const saved = {
    inferenceParams: { temperature: 0.5 },
    rememberParamsPerModel: false,
    activePreset: "Mine",
    autoTitle: true,
    reasoningEffort: "low",
    autoCompactPercent: 0,
    maxToolCallsPerMessage: 0,
    toolCallTimeout: 5,
    toolsEnabled: true,
  };
  const reversed = Object.fromEntries(Object.entries(saved).reverse());
  assert.equal(JSON.stringify(sanitizeChatSettings(reversed)), JSON.stringify(saved));
  assert.deepEqual(sanitizeChatSettings({ activePreset: "  ", autoTitle: "yes", toolCallTimeout: 0 }), {});
});

test("edit instructions and empty sampling values alone are not settings", () => {
  assert.equal(isEmptyChatSettings({ inferenceParams: {} }), true);
  assert.equal(isEmptyChatSettings({ editCustomPresets: { Mine: null }, forgetInferenceParamsByModel: { m: ["seed"] } }), true);
  assert.equal(isEmptyChatSettings({ customPresets: [] }), false);
  assert.equal(isEmptyChatSettings({ toolsEnabled: false }), false);
});

test("settings from the browser-only days are read with the same checks", () => {
  localStorage.setItem("unsloth_chat_auto_title", "false");
  localStorage.setItem("unsloth_max_tool_calls_per_message", "0");
  localStorage.setItem("unsloth_tool_call_timeout", "0");
  localStorage.setItem("unsloth_reasoning_effort", "a lot");
  localStorage.setItem("unsloth_chat_active_preset_source", "modified");
  const { presetEditedKeys, ...rest } = loadLegacyChatSettings();
  assert.deepEqual(rest, { activePresetSource: "modified", autoTitle: false, maxToolCallsPerMessage: 0 });
  assert.ok(Object.values(presetEditedKeys ?? {}).every(Boolean) && presetEditedKeys?.temperature);
});
