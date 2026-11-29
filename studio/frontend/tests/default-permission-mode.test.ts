// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Settings > Sandbox > Permissions is the installation default: picking a level there with a
// chat open must still reach new chats and the next launch, not only that chat.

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

const MODE_KEY = "unsloth_chat_permission_mode";
const CHAT = "chat-open-in-settings";

async function load(name: string) {
  const module = (await import(`${STORE}?scenario=${name}`)) as Runtime;
  return Object.assign(() => module.useChatRuntimeStore.getState(), { module });
}

function open(
  state: Awaited<ReturnType<typeof load>>,
  threadId: string | null,
): void {
  state().setActiveThreadId(threadId);
  state().applyThreadScopedSettings(
    threadId,
    threadId === null
      ? null
      : sanitizeThreadScopedSettings(threadRows.rows.get(threadId) ?? {}),
  );
}

async function settle(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 900));
}

test("a level picked in Settings with a chat open becomes the default for new chats and restarts", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "off" });
  browser.store.set(MODE_KEY, "off");
  const state = await load("settings-default");
  open(state, CHAT);
  assert.equal(state().permissionMode, "off");

  state().setDefaultPermissionMode("auto");
  await settle();
  assert.equal(state().permissionMode, "auto", "applies to the open chat");
  assert.equal(threadRows.rows.get(CHAT)?.permissionMode, "auto");
  assert.equal(browser.store.get(MODE_KEY), "auto", "saved as the default");

  open(state, null);
  assert.equal(state().permissionMode, "auto", "a new chat starts with it");

  const restarted = await load("settings-default-restart");
  assert.equal(
    restarted().permissionMode,
    "auto",
    "the next launch starts with it",
  );
});

test("a level picked in the composer stays with its chat", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "off" });
  browser.store.set(MODE_KEY, "off");
  const state = await load("composer-pick");
  open(state, CHAT);

  state().setPermissionMode("ask");
  await settle();
  assert.equal(threadRows.rows.get(CHAT)?.permissionMode, "ask");
  assert.equal(browser.store.get(MODE_KEY), "off", "the default does not move");
});

test("Full access picked in Settings is never stored as the default", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, {});
  browser.store.set(MODE_KEY, "ask");
  const state = await load("settings-full");
  open(state, CHAT);

  state().setDefaultPermissionMode("full");
  await settle();
  assert.equal(state().permissionMode, "full");
  assert.equal(browser.store.get(MODE_KEY), "ask");
  const restarted = await load("settings-full-restart");
  assert.equal(restarted().permissionMode, "ask");
});

test("a Settings pick while a chat's settings are still loading is the default once they land", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "off" });
  browser.store.set(MODE_KEY, "off");
  const state = await load("settings-during-pairing");
  state().setActiveThreadId(CHAT);
  state.module.beginThreadScopedPairing(CHAT);

  state().setDefaultPermissionMode("ask");
  state().applyThreadScopedSettings(
    CHAT,
    sanitizeThreadScopedSettings(threadRows.rows.get(CHAT) ?? {}),
  );
  await settle();
  assert.equal(state().permissionMode, "ask", "the chat takes the pick");

  open(state, null);
  assert.equal(state().permissionMode, "ask", "and so does a new chat");
});
