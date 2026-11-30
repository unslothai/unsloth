// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PersistedChatSettings } from "../api/chat-settings-api";

/** Local queue metadata. Only existing settings fields go over the wire. */
export interface PromptRemoval {
  forgetSystemPrompts?: string[];
  retiredPresetPrompts?: Record<string, string[]>;
}

/** Build one atomic compare-and-set from the server snapshot, including any coalesced edits. */
export function planPromptRemoval(
  current: PersistedChatSettings,
  changes: PersistedChatSettings,
  removal: PromptRemoval,
  editsApplied = false,
) {
  const expected: PersistedChatSettings = {};
  const expectedAbsent: Array<keyof PersistedChatSettings> = [];
  const patch: PersistedChatSettings = editsApplied ? {} : { ...changes };
  let clearsDefaults = false;
  const clear = new Set(removal.forgetSystemPrompts?.filter(Boolean));
  if (removal.retiredPresetPrompts && changes.editCustomPresets) {
    const presets = current.customPresets ?? [];
    if (current.customPresets === undefined) expectedAbsent.push("customPresets");
    else expected.customPresets = current.customPresets;
    const edits = editsApplied ? {} : { ...changes.editCustomPresets };
    const remaining = new Map(presets.map((preset) => [preset.name, preset.params.systemPrompt]));
    for (const [name, edit] of Object.entries(edits)) {
      const observed = Object.hasOwn(removal.retiredPresetPrompts, name)
        ? removal.retiredPresetPrompts[name] : undefined;
      if (!edit && observed && remaining.has(name) && !observed.includes(remaining.get(name) ?? "")) {
        // The other window replaced the preset after this window read it.
        delete edits[name];
      } else if (edit) {
        remaining.set(name, edit.params.systemPrompt);
      } else {
        remaining.delete(name);
      }
    }
    if (!editsApplied) patch.editCustomPresets = edits;
    const retained = new Set(remaining.values());
    for (const prompt of Object.values(removal.retiredPresetPrompts).flat()) {
      if (prompt && !retained.has(prompt)) clear.add(prompt);
    }
  }

  const global = current.inferenceParams?.systemPrompt;
  if (global && clear.has(global) && changes.inferenceParams?.systemPrompt === undefined) {
    clearsDefaults = true;
    expected.inferenceParams = { systemPrompt: global };
    patch.inferenceParams = { ...patch.inferenceParams, systemPrompt: "" };
  }
  const matchingModels = Object.entries(current.inferenceParamsByModel ?? {}).filter(([id, params]) => {
    return params?.systemPrompt && clear.has(params.systemPrompt) &&
      changes.inferenceParamsByModel?.[id]?.systemPrompt === undefined &&
      !changes.forgetInferenceParamsByModel?.[id]?.includes("systemPrompt");
  });
  if (matchingModels.length) {
    clearsDefaults = true;
    expected.inferenceParamsByModel = Object.fromEntries(
      matchingModels.map(([id, params]) => [id, { systemPrompt: params.systemPrompt }]),
    );
    patch.inferenceParamsByModel = {
      ...patch.inferenceParamsByModel,
      ...Object.fromEntries(matchingModels.map(([id]) => [
        id, { ...patch.inferenceParamsByModel?.[id], systemPrompt: "" },
      ])),
    };
  }
  return { expected, expectedAbsent, patch, clearsDefaults };
}
