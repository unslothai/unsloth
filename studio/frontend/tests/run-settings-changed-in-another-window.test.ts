// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: localStorageFake, fireWindowEvent } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { CROSS_WINDOW_EDIT_KEY, CHAT_TOOLS_ENABLED_KEY, useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);

const MODEL = "unsloth/Qwen3-0.6B-GGUF";

function deliver(newValue: string | null): void {
  fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue });
}

settingsHttp.settings = {};
useChatRuntimeStore.setState({
  params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6 },
});
await useChatRuntimeStore.getState().hydratePersistedSettings();

test("a sampling edit here is announced to other windows", () => {
  const state = useChatRuntimeStore.getState();
  state.setParams({ ...state.params, temperature: 1.3 });
  const edit = JSON.parse(localStorageFake.get(CROSS_WINDOW_EDIT_KEY) ?? "null");
  assert.equal(edit?.checkpoint, MODEL);
  assert.equal(JSON.parse(edit?.raw).temperature, 1.3);
});

test("a temperature set in another window is what this window sends next", () => {
  deliver(
    JSON.stringify({
      key: "inferenceParams",
      raw: JSON.stringify({ temperature: 0.2 }),
      checkpoint: MODEL,
      nonce: Math.random(),
    }),
  );
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.2);
});

test("an edit made for another model leaves this window's sampling alone", () => {
  deliver(
    JSON.stringify({
      key: "inferenceParams",
      raw: JSON.stringify({ temperature: 1.9 }),
      checkpoint: "some/other-model",
      nonce: Math.random(),
    }),
  );
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.2);
});

test("turning Search off in another window turns it off here", () => {
  useChatRuntimeStore.setState({ supportsTools: true, toolsEnabled: true });
  deliver(JSON.stringify({ key: CHAT_TOOLS_ENABLED_KEY, raw: "false", nonce: Math.random() }));
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, false);
});
