// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");
const { applyPresetLoadConfig, capturePresetLoadConfig, EMPTY_PRESET_LOAD_CONFIG } = await import(
  "../src/features/chat/presets/preset-load-config.ts"
);
const { loadSettingsAwaitReload } = await import(
  "../src/features/model-picker/model-config/apply-per-model-config.ts"
);

/** A GGUF that runs with 168,192 tokens and three MTP drafts. */
function loaded(state: Record<string, unknown> = {}): void {
  const { params } = useChatRuntimeStore.getState();
  useChatRuntimeStore.setState({
    params: { ...params, checkpoint: "unsloth/Qwen4-35B-A3B-GGUF" },
    loadedIsGguf: true,
    activeGgufVariant: "UD-Q4_K_XL",
    loadedContextLength: 168192,
    customContextLength: null,
    speculativeType: "mtp",
    specDraftNMax: 3,
    gpuMemoryMode: "auto",
    gpuLayers: -1,
    ...state,
  } as never);
}

test("a preset saved with Auto context loads the next model with Auto context", () => {
  loaded();
  const preset = capturePresetLoadConfig();
  assert.equal(preset?.customContextLength, null);
  assert.equal(preset?.speculativeType, "mtp");
  assert.equal(preset?.specDraftNMax, 3);

  loaded({ customContextLength: 65536, speculativeType: "auto", specDraftNMax: null });
  applyPresetLoadConfig(preset);
  const state = useChatRuntimeStore.getState();
  assert.equal(state.customContextLength, null);
  assert.equal(state.speculativeType, "mtp");
});

test("a context set by hand and the one of a fixed layer count are saved", () => {
  loaded({ customContextLength: 65536 });
  assert.equal(capturePresetLoadConfig()?.customContextLength, 65536);
  loaded({ gpuMemoryMode: "manual", gpuLayers: 20 });
  assert.equal(capturePresetLoadConfig()?.customContextLength, 168192);
});

test("a picked preset leaves the running model with settings that wait for a reload", () => {
  const settled = { loadedCustomContextLength: null, loadedSpeculativeType: "mtp", loadedSpecDraftNMax: 3 };
  loaded(settled);
  assert.equal(loadSettingsAwaitReload(useChatRuntimeStore.getState()), false);
  applyPresetLoadConfig({ ...EMPTY_PRESET_LOAD_CONFIG, customContextLength: 65536, speculativeType: "mtp", specDraftNMax: 3 });
  assert.equal(loadSettingsAwaitReload(useChatRuntimeStore.getState()), true);
  loaded({ ...settled, customContextLength: 65536, loadedCustomContextLength: 65536 });
  assert.equal(loadSettingsAwaitReload(useChatRuntimeStore.getState()), false);
});
