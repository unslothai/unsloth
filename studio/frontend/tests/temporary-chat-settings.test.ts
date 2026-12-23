// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const browser = installLocalStorageFake();
browser.store.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);
const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { threadRows } = await import("./helpers/store-stubs/chat-history-storage.ts");
const STORE = new URL("../src/features/chat/stores/chat-runtime-store.ts", import.meta.url).href;

const PRIVATE = "private words";
const settle = () => new Promise((resolve) => setTimeout(resolve, 900));

async function open(scenario: string) {
  settingsHttp.settings = {
    rememberParamsPerModel: false,
    permissionMode: "auto",
    inferenceParams: { systemPrompt: "house rules", temperature: 0.6 },
  };
  settingsHttp.puts.length = 0;
  threadRows.reset();
  const mod = await import(`${STORE}?scenario=${scenario}`);
  const state = () => mod.useChatRuntimeStore.getState();
  await state().hydratePersistedSettings();
  settingsHttp.puts.length = 0;
  state().setIncognito(true);
  await settle();
  settingsHttp.puts.length = 0;
  const edit = () => {
    state().setParams({ ...state().params, systemPrompt: PRIVATE, temperature: 0.2 });
    state().setPermissionMode("ask");
    state().setReasoningEnabled(false);
  };
  const shown = () => [
    state().params.systemPrompt, state().params.temperature, state().permissionMode, state().reasoningEnabled,
  ];
  const send = (id: string) => {
    state().setActiveThreadId(id, { draftMaterialized: true, fromDraft: true });
    state().applyThreadScopedSettings(null, null);
    state().applyThreadScopedSettings(id, mod.takeTemporaryChatSettings?.(id) ?? null, { temporary: true });
  };
  const newChat = () => {
    state().setActiveThreadId(null);
    state().setIncognito(false);
    mod.forgetUnsentTemporaryChat?.();
    state().applyThreadScopedSettings(null, null);
  };
  return { mod, state, edit, shown, send, newChat };
}

const DEFAULTS = ["house rules", 0.6, "auto", true];
const OWN = [PRIVATE, 0.2, "ask", false];
const sent = () => JSON.stringify([settingsHttp.puts, threadRows.writes, [...browser.store]]);

test("settings changed before a temporary chat's first message stay in that chat", async () => {
  const chat = await open("temporary-before-first-message");
  chat.edit();
  await settle();
  assert.deepEqual(chat.shown(), OWN);
  assert.ok(!sent().includes(PRIVATE), "the defaults received a temporary chat's prompt");
  chat.send("t1");
  assert.deepEqual(chat.shown(), OWN);
  chat.newChat();
  await settle();
  assert.deepEqual(chat.shown(), DEFAULTS);
  assert.ok(!sent().includes(PRIVATE));
});

test("settings changed after a temporary chat's first message stay in that chat", async () => {
  const chat = await open("temporary-after-first-message");
  chat.send("t2");
  chat.edit();
  browser.fireWindowEvent("pagehide", {});
  await settle();
  assert.deepEqual(chat.shown(), OWN);
  chat.newChat();
  assert.deepEqual(chat.shown(), DEFAULTS);
  assert.ok(!sent().includes(PRIVATE), "a temporary chat's prompt left the page");
});

test("turning temporary chat off drops what was set for it", async () => {
  const chat = await open("temporary-turned-off");
  chat.edit();
  chat.newChat();
  await settle();
  assert.deepEqual(chat.shown(), DEFAULTS);
});

test("a new default permission level outlives an unsent temporary chat", async () => {
  const chat = await open("temporary-new-default");
  chat.state().setDefaultPermissionMode("ask");
  chat.newChat();
  assert.equal(chat.state().permissionMode, "ask");
});

test("a saved temporary chat takes its settings along, and later edits reach its row", async () => {
  const chat = await open("temporary-saved");
  chat.edit();
  chat.send("t3");
  chat.mod.saveTemporaryChatSettings("t3");
  chat.state().setParams({ ...chat.state().params, temperature: 0.9 });
  await settle();
  const row = threadRows.rows.get("t3");
  assert.deepEqual([row?.systemPrompt, row?.temperature, row?.permissionMode], [PRIVATE, 0.9, "ask"]);
  chat.newChat();
  assert.deepEqual(chat.shown(), DEFAULTS);
});

test("a character's own settings win over what was set for an unsent temporary chat", async () => {
  const chat = await open("temporary-character");
  chat.edit();
  chat.state().applyThreadScopedSettings(null, null);
  assert.deepEqual(chat.mod.takeTemporaryChatSettings("t4", { temperature: 1.1 }), { temperature: 1.1 });
  assert.equal(chat.mod.takeTemporaryChatSettings("t5"), undefined);
});
