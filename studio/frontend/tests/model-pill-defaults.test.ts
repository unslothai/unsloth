// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A pill toggled inside a chat stays with that chat, and new chats on the same model start with
// it; other models keep the installation's defaults.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const browser = installLocalStorageFake();
browser.store.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);

const { threadRows } = await import(
  "./helpers/store-stubs/chat-history-storage.ts"
);
const STORE = new URL(
  "../src/features/chat/stores/chat-runtime-store.ts",
  import.meta.url,
).href;
const { sanitizeThreadScopedSettings } = await import(
  "../src/features/chat/utils/thread-scoped-settings.ts"
);
// biome-ignore format: a trailing comma inside typeof import() does not parse.
type Runtime = typeof import("../src/features/chat/stores/chat-runtime-store.ts");

const MODEL_A = "unsloth/model-a-GGUF";
const MODEL_B = "unsloth/model-b-GGUF";
const WEB_FETCH_KEY = "unsloth_chat_web_fetch_tools_enabled";

async function load(name: string) {
  const module = (await import(`${STORE}?scenario=${name}`)) as Runtime;
  const state = () => module.useChatRuntimeStore.getState();
  return Object.assign(state, {
    setModel(checkpoint: string) {
      module.useChatRuntimeStore.setState((s) => ({
        params: { ...s.params, checkpoint },
        supportsTools: true,
        supportsBuiltinWebFetch: true,
        modelLoading: false,
      }));
    },
    open(threadId: string | null) {
      state().setActiveThreadId(threadId);
      state().applyThreadScopedSettings(
        threadId,
        threadId === null
          ? null
          : sanitizeThreadScopedSettings(threadRows.rows.get(threadId) ?? {}),
      );
    },
  });
}

async function settle(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 900));
}

test("a pill toggled in a chat reaches new chats on that model only", async () => {
  threadRows.reset();
  browser.store.delete("unsloth_chat_pills_by_model");
  browser.store.set(WEB_FETCH_KEY, "false");
  threadRows.rows.set("chat-a", { webFetchToolsEnabled: false });
  const state = await load("pills-same-model");
  state.setModel(MODEL_A);
  state.open("chat-a");

  state().setWebFetchToolsEnabled(true);
  await settle();
  assert.equal(threadRows.rows.get("chat-a")?.webFetchToolsEnabled, true);
  assert.equal(
    browser.store.get(WEB_FETCH_KEY),
    "false",
    "the installation default stays",
  );

  state.open(null);
  assert.equal(
    state().webFetchToolsEnabled,
    true,
    "new chat on the same model",
  );

  state.setModel(MODEL_B);
  assert.equal(
    state().webFetchToolsEnabled,
    false,
    "another model keeps the default",
  );

  state.setModel(MODEL_A);
  assert.equal(state().webFetchToolsEnabled, true, "back on the model");

  const restarted = await load("pills-same-model-restart");
  restarted.setModel(MODEL_A);
  assert.equal(restarted().webFetchToolsEnabled, true, "after a restart");
});

test("a chat started from a model's remembered pills does not move the installation default", async () => {
  threadRows.reset();
  browser.store.delete("unsloth_chat_pills_by_model");
  browser.store.set(WEB_FETCH_KEY, "false");
  threadRows.rows.set("chat-a", { webFetchToolsEnabled: false });
  threadRows.rows.set("chat-new", {});
  const state = await load("pills-pairing");
  state.setModel(MODEL_A);
  state.open("chat-a");
  state().setWebFetchToolsEnabled(true);
  await settle();

  state.open(null);
  assert.equal(state().webFetchToolsEnabled, true);
  // The first send gives the new chat a row.
  state.open("chat-new");
  await settle();
  assert.equal(
    state().webFetchToolsEnabled,
    true,
    "the new chat keeps what it started with",
  );

  state.setModel(MODEL_B);
  state.open(null);
  assert.equal(state().webFetchToolsEnabled, false);
});

test("a toggle on a chat for one model leaves another model's memory alone", async () => {
  threadRows.reset();
  browser.store.delete("unsloth_chat_pills_by_model");
  browser.store.set(WEB_FETCH_KEY, "false");
  threadRows.rows.set("chat-a", { webFetchToolsEnabled: false });
  threadRows.rows.set("chat-b", { webFetchToolsEnabled: true });
  const state = await load("pills-isolated");
  state.setModel(MODEL_A);
  state.open("chat-a");
  state().setWebFetchToolsEnabled(true);
  await settle();

  state.setModel(MODEL_B);
  state.open("chat-b");
  state().setWebFetchToolsEnabled(false);
  await settle();

  state.open(null);
  assert.equal(state().webFetchToolsEnabled, false, "model B's pick");
  state.setModel(MODEL_A);
  assert.equal(state().webFetchToolsEnabled, true, "model A's pick");
});

test("a toggle on the New chat screen updates that model's memory too", async () => {
  threadRows.reset();
  browser.store.delete("unsloth_chat_pills_by_model");
  browser.store.set(WEB_FETCH_KEY, "false");
  threadRows.rows.set("chat-a", { webFetchToolsEnabled: false });
  const state = await load("pills-new-chat-edit");
  state.setModel(MODEL_A);
  state.open("chat-a");
  state().setWebFetchToolsEnabled(true);
  await settle();

  state.open(null);
  assert.equal(state().webFetchToolsEnabled, true);
  state().setWebFetchToolsEnabled(false);
  state.setModel(MODEL_B);
  state.setModel(MODEL_A);
  assert.equal(state().webFetchToolsEnabled, false, "the newer pick wins");
});
