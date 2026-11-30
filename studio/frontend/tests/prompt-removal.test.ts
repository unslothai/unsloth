// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { planPromptRemoval } from "../src/features/chat/utils/prompt-removal.ts";

const marker = "Old prompt";
const preset = (name: string, systemPrompt = marker) => ({ name, params: { systemPrompt } });
const deletion = { editCustomPresets: { P: null } };
const removal = { retiredPresetPrompts: { P: [marker] } };

test("a stale deletion keeps another window's replacement preset and default", () => {
  const newer = preset("P", "New prompt");
  const current = { inferenceParams: newer.params, customPresets: [newer] };
  const plan = planPromptRemoval(current, deletion, removal);
  assert.deepEqual(plan.expected.customPresets, [newer]);
  assert.deepEqual(plan.patch.editCustomPresets, {});
  assert.equal(plan.clearsDefaults, false);
});

test("saving then deleting before the queue flushes clears only observed matching defaults", () => {
  const plan = planPromptRemoval({
    inferenceParams: { systemPrompt: marker, topK: 4 },
    inferenceParamsByModel: { a: { systemPrompt: marker }, b: { systemPrompt: "Different" } },
  }, deletion, removal);
  assert.deepEqual(plan.expectedAbsent, ["customPresets"]);
  assert.deepEqual(plan.expected.inferenceParamsByModel, { a: { systemPrompt: marker } });
  assert.deepEqual(plan.patch, {
    ...deletion, inferenceParams: { systemPrompt: "" }, inferenceParamsByModel: { a: { systemPrompt: "" } },
  });
});

test("a second preset still referring to the text protects the default", () => {
  const current = { inferenceParams: { systemPrompt: marker }, customPresets: [preset("P"), preset("Other")] };
  const plan = planPromptRemoval(current, deletion, removal);
  assert.deepEqual(plan.patch, deletion);
  assert.deepEqual(plan.expected, { customPresets: current.customPresets });
});

test("explicit reset uses fields understood by the release and preserves a newer queued edit", () => {
  const current = { inferenceParams: { systemPrompt: marker }, inferenceParamsByModel: { a: { systemPrompt: marker } } };
  const reset = { forgetSystemPrompts: [marker] };
  assert.deepEqual(planPromptRemoval(current, {}, reset).patch, {
    inferenceParams: { systemPrompt: "" }, inferenceParamsByModel: { a: { systemPrompt: "" } },
  });
  const changed = { inferenceParams: { systemPrompt: "Later" }, forgetInferenceParamsByModel: { a: ["systemPrompt"] } };
  assert.deepEqual(planPromptRemoval(current, changed, reset).patch, changed);
});

test("a model discovered in the acknowledgement is cleared without reapplying the preset edit", () => {
  const current = { inferenceParams: { topK: 5 }, inferenceParamsByModel: { newModel: { systemPrompt: marker } } };
  const plan = planPromptRemoval(current, { ...deletion, inferenceParams: { topK: 13 } }, removal, true);
  assert.deepEqual(plan.patch, { inferenceParamsByModel: { newModel: { systemPrompt: "" } } });
  assert.deepEqual(plan.expectedAbsent, ["customPresets"]);
});

test("a successful final retry returns the saved settings to the caller", async () => {
  const { registerStoreStubResolver } = await import("./helpers/kit.ts");
  registerStoreStubResolver();
  const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");
  const { savePersistedChatSettingsPatch } = await import("../src/features/chat/utils/chat-settings-storage.ts");
  let attempts = 0;
  setAuthFetchHandler((url, init) => {
    const settings = { inferenceParams: { systemPrompt: marker } };
    if (init?.method !== "POST") return Response.json({ settings });
    assert.ok(String(url).endsWith("/compare-and-set"));
    attempts++;
    const { patch } = JSON.parse(String(init.body));
    assert.deepEqual(patch, { inferenceParams: { systemPrompt: "" } });
    return Response.json(attempts < 5
      ? { applied: false, settings }
      : { applied: true, settings: patch });
  });
  try {
    const saved = await savePersistedChatSettingsPatch({ forgetSystemPrompts: [marker] });
    assert.equal(attempts, 5);
    assert.equal(saved.inferenceParams?.systemPrompt, "");
  } finally {
    setAuthFetchHandler(null);
  }
});
