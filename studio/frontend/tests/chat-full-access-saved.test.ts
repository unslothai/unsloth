// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const browser = installLocalStorageFake();
browser.store.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);

const { threadRows } = await import("./helpers/store-stubs/chat-history-storage.ts");
const { setLoginMode } = await import("../src/features/auth/login-client.ts");
const STORE = new URL("../src/features/chat/stores/chat-runtime-store.ts", import.meta.url).href;
const { sanitizeThreadScopedSettings } = await import("../src/features/chat/utils/thread-scoped-settings.ts");
type Runtime = typeof import("../src/features/chat/stores/chat-runtime-store.ts");

const CHAT = "chat-with-full-access";
const OTHER = "chat-without-full-access";

async function settle(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 900));
}

async function start(name: string) {
  const module = (await import(`${STORE}?scenario=${name}`)) as Runtime;
  const state = () => module.useChatRuntimeStore.getState();
  state().setPermissionMode("auto");
  return Object.assign(state, { module });
}

type State = Awaited<ReturnType<typeof start>>;

/** As runtime-provider opens a chat: its stored row, through the same sanitizer. */
function open(state: State, threadId: string): void {
  state().setActiveThreadId(threadId);
  state().applyThreadScopedSettings(threadId, sanitizeThreadScopedSettings(threadRows.rows.get(threadId) ?? {}));
}

function logOutAndBackIn(): void {
  browser.fireWindowEvent("unsloth:auth-session-cleared", {});
  browser.fireWindowEvent("unsloth:auth-session-stored", {});
}

async function grantChat(state: State, threadId: string): Promise<void> {
  open(state, threadId);
  state().grantChatFullAccess({ runId: `run-${threadId}`, threadId, sessionId: "session-1" });
  await settle();
}

test("a chat granted Full access keeps it after logging out and back in, and after a restart", async () => {
  threadRows.reset();
  threadRows.rows.set(OTHER, { permissionMode: "ask" });
  const state = await start("saved-grant");
  await grantChat(state, CHAT);
  assert.equal(state().permissionMode, "full");
  assert.equal(threadRows.rows.get(CHAT)?.fullAccess, true, "saved with the chat");

  logOutAndBackIn();
  open(state, CHAT);
  assert.equal(state().permissionMode, "full", "same chat after logging back in");

  open(state, OTHER);
  assert.equal(state().permissionMode, "ask", "another chat keeps its own level");
  assert.equal(state().bypassPermissions, false);
  open(state, CHAT);
  assert.equal(state().permissionMode, "full");

  const restarted = await start("saved-grant-restart");
  open(restarted, CHAT);
  assert.equal(restarted().permissionMode, "full", "same chat after a restart");
  assert.equal(restarted().bypassPermissions, true);
});

test("leaving Full access in that chat is saved too", async () => {
  threadRows.reset();
  const state = await start("saved-grant-leave");
  await grantChat(state, CHAT);
  state().setPermissionMode("ask");
  await settle();
  assert.equal(threadRows.rows.get(CHAT)?.fullAccess, false);
  assert.equal(threadRows.rows.get(CHAT)?.permissionMode, "ask");

  const restarted = await start("saved-grant-leave-restart");
  open(restarted, CHAT);
  assert.equal(restarted().permissionMode, "ask");
  assert.equal(restarted().bypassPermissions, false);
});

test("a saved chat Full access is not restored on an install with other accounts", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "auto", fullAccess: true });
  try {
    setLoginMode("multi");
    const state = await start("saved-grant-multi");
    open(state, CHAT);
    assert.equal(state().permissionMode, "auto");
    assert.equal(state().bypassPermissions, false);
    await settle();
    assert.equal(threadRows.rows.get(CHAT)?.fullAccess, false, "the saved copy is cleared");
  } finally {
    setLoginMode("single", true);
  }
});

test("leaving Full access while the chat's settings load is not overridden by the saved flag", async () => {
  const exits: Array<[string, (state: State) => void]> = [
    ["pick-ask", (state) => state().setPermissionMode("ask")],
    ["deep-research", (state) => state().setDeepResearchEnabled(true)],
  ];
  for (const [name, leave] of exits) {
    threadRows.reset();
    threadRows.rows.set(CHAT, { permissionMode: "auto", fullAccess: true });
    const state = await start(`saved-grant-leave-during-read-${name}`);
    state().setActiveThreadId(CHAT);
    state().applyThreadScopedSettings(null, null);
    state.module.beginThreadScopedPairing(CHAT);
    leave(state);
    state().applyThreadScopedSettings(CHAT, sanitizeThreadScopedSettings(threadRows.rows.get(CHAT)));
    assert.notEqual(state().permissionMode, "full", name);
    assert.equal(state().bypassPermissions, false, name);
    await settle();
    assert.notEqual(state().permissionMode, "full", name);
    assert.equal(threadRows.rows.get(CHAT)?.fullAccess, false, name);
  }
});

test("reopening a chat whose saved Full access was revoked elsewhere drops the restored grant", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "auto", fullAccess: true });
  const state = await start("saved-grant-revoked-elsewhere");
  open(state, CHAT);
  assert.equal(state().permissionMode, "full");
  threadRows.rows.set(CHAT, { permissionMode: "auto", fullAccess: false });
  open(state, OTHER);
  open(state, CHAT);
  assert.equal(state().permissionMode, "auto");
  assert.equal(state().bypassPermissions, false);
});

test("leaving Full access while loading, then leaving the chat, still saves the revocation", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "auto", fullAccess: true });
  const state = await start("saved-grant-leave-then-commit");
  state().setActiveThreadId(CHAT);
  state().applyThreadScopedSettings(null, null);
  state.module.beginThreadScopedPairing(CHAT);
  state().setPermissionMode("ask");
  await state.module.commitHeldThreadScopedEditsToTheirThread();
  await settle();
  assert.equal(threadRows.rows.get(CHAT)?.fullAccess, false);
});

test("a revocation saved elsewhere also drops a grant this tab made, and is not written back", async () => {
  threadRows.reset();
  const state = await start("live-grant-revoked-elsewhere");
  await grantChat(state, CHAT);
  threadRows.rows.set(CHAT, { permissionMode: "auto", fullAccess: false });
  open(state, OTHER);
  open(state, CHAT);
  assert.equal(state().permissionMode, "auto");
  assert.equal(state().bypassPermissions, false);
  await grantChat(state, OTHER);
  assert.equal(threadRows.rows.get(CHAT)?.fullAccess, false, "not written back by another chat's grant");
});

test("granting Full access keeps a settings edit still queued for that chat", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "auto", temperature: 0.5 });
  const state = await start("grant-keeps-queued-edit");
  open(state, CHAT);
  state().setParams({ ...state().params, temperature: 1.2 } as never);
  void state.module.awaitThreadScopedSettingsWrite(CHAT);
  state().grantChatFullAccess({ runId: "run-queued", threadId: CHAT, sessionId: "session-1" });
  await settle();
  assert.equal(threadRows.rows.get(CHAT)?.temperature, 1.2);
  assert.equal(threadRows.rows.get(CHAT)?.fullAccess, true);
});

test("a grant for another chat while one loads does not block that chat's saved revocation", async () => {
  threadRows.reset();
  const state = await start("other-grant-during-read");
  await grantChat(state, CHAT);
  threadRows.rows.set(CHAT, { permissionMode: "auto", fullAccess: false });
  open(state, OTHER);
  state().setActiveThreadId(CHAT);
  state().applyThreadScopedSettings(null, null);
  state.module.beginThreadScopedPairing(CHAT);
  state().grantChatFullAccess({ runId: "run-other", threadId: OTHER, sessionId: "session-1" });
  state().applyThreadScopedSettings(CHAT, sanitizeThreadScopedSettings(threadRows.rows.get(CHAT)));
  assert.equal(state().permissionMode, "auto");
  assert.equal(state().bypassPermissions, false);
  await settle();
});

test("leaving Full access while loading wins even when this tab last read it as off", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "auto", fullAccess: false });
  const state = await start("leave-when-cached-off");
  open(state, CHAT);
  threadRows.rows.set(CHAT, { permissionMode: "auto", fullAccess: true });
  open(state, OTHER);
  state().setActiveThreadId(CHAT);
  state().applyThreadScopedSettings(null, null);
  state.module.beginThreadScopedPairing(CHAT);
  state().setPermissionMode("ask");
  state().applyThreadScopedSettings(CHAT, sanitizeThreadScopedSettings(threadRows.rows.get(CHAT)));
  assert.equal(state().permissionMode, "ask");
  assert.equal(state().bypassPermissions, false);
  await settle();
  assert.equal(threadRows.rows.get(CHAT)?.fullAccess, false);
});

test("a grant arriving after switching away keeps the left chat's flushed edits", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "auto", temperature: 0.5 });
  const state = await start("background-grant-keeps-edits");
  open(state, CHAT);
  state().setParams({ ...state().params, temperature: 1.2 } as never);
  open(state, OTHER);
  state().grantChatFullAccess({ runId: "run-background", threadId: CHAT, sessionId: "session-1" });
  await settle();
  assert.equal(threadRows.rows.get(CHAT)?.temperature, 1.2);
  assert.equal(threadRows.rows.get(CHAT)?.fullAccess, true);
});

test("menu Full access on one chat stays off another, survives restart, and never writes global Full access", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "ask" });
  threadRows.rows.set(OTHER, { permissionMode: "off" });
  browser.store.set("unsloth_chat_permission_mode", "auto");
  browser.store.delete("unsloth_chat_full_access_saved");

  const state = await start("menu-full-access-saved");
  open(state, CHAT);
  state().setPermissionMode("full");
  await settle();

  assert.equal(state().permissionMode, "full");
  assert.equal(state().chatFullAccessPreviousMode, "ask");
  assert.equal(threadRows.rows.get(CHAT)?.fullAccess, true);
  assert.equal(threadRows.rows.get(CHAT)?.permissionMode, "ask");
  assert.equal(browser.store.get("unsloth_chat_full_access_saved"), undefined);

  open(state, OTHER);
  assert.equal(state().permissionMode, "off");
  assert.equal(state().bypassPermissions, false);

  const restarted = await start("menu-full-access-restarted");
  open(restarted, CHAT);
  assert.equal(restarted().permissionMode, "full");
  assert.equal(restarted().chatFullAccessPreviousMode, "ask");
  assert.equal(restarted().bypassPermissions, true);

  restarted().setPermissionMode("ask");
  await settle();
  assert.equal(threadRows.rows.get(CHAT)?.fullAccess, false);
  assert.equal(threadRows.rows.get(CHAT)?.permissionMode, "ask");
});

test("menu Full access in an unsent draft promotes on first message and never leaks on switch", async () => {
  threadRows.reset();
  threadRows.rows.set(OTHER, { permissionMode: "off" });
  browser.store.set("unsloth_chat_permission_mode", "ask");
  browser.store.delete("unsloth_chat_full_access_saved");

  const state = await start("draft-full-access-promote");
  state().setPermissionMode("ask");
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  state().setPermissionMode("full");
  await settle();

  assert.equal(state().permissionMode, "full");
  assert.equal(browser.store.get("unsloth_chat_full_access_saved"), undefined);

  state().adoptDefaultThreadRun("created-draft-thread");
  state().setActiveThreadId("created-draft-thread");
  state().applyThreadScopedSettings(
    "created-draft-thread",
    sanitizeThreadScopedSettings(threadRows.rows.get("created-draft-thread") ?? {}),
  );
  await settle();

  assert.equal(threadRows.rows.get("created-draft-thread")?.fullAccess, true);
  assert.equal(threadRows.rows.get("created-draft-thread")?.permissionMode, "ask");

  // Leaving a separate unsent Full access draft must not leak into OTHER or a subsequent new chat.
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  state().setPermissionMode("full");
  open(state, OTHER);
  assert.equal(state().permissionMode, "off");
  assert.equal(state().bypassPermissions, false);
  assert.equal(threadRows.rows.get(OTHER)?.fullAccess, undefined);

  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  assert.equal(state().permissionMode, "ask");
});

test("sandboxLevel persists per chat, survives switch and reload, and falls back on legacy threads", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "ask", sandboxLevel: "high" });
  threadRows.rows.set(OTHER, { permissionMode: "ask", sandboxLevel: "high" });
  threadRows.rows.set("legacy-chat", { permissionMode: "ask" });
  browser.store.set("unsloth_chat_sandbox_level", "high");

  const state = await start("per-chat-sandbox-level");
  open(state, CHAT);
  state().setSandboxLevel("low");
  await settle();

  assert.equal(threadRows.rows.get(CHAT)?.sandboxLevel, "low");
  assert.equal(browser.store.get("unsloth_chat_sandbox_level"), "high");

  open(state, OTHER);
  assert.equal(state().sandboxLevel, "high");

  open(state, "legacy-chat");
  assert.equal(state().sandboxLevel, "high");

  // New unsent chats initialize from the installation-wide default.
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  assert.equal(state().sandboxLevel, "high");

  const restarted = await start("per-chat-sandbox-level-restart");
  open(restarted, CHAT);
  assert.equal(restarted().sandboxLevel, "low");
  open(restarted, "legacy-chat");
  assert.equal(restarted().sandboxLevel, "high");
});

test("multi-account installs refuse and revoke menu-granted fullAccess back to the preserved mode", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "off", fullAccess: true });
  try {
    setLoginMode("multi");
    const state = await start("menu-grant-multi-revoke");
    open(state, CHAT);
    assert.equal(state().permissionMode, "off");
    assert.equal(state().bypassPermissions, false);
    await settle();
    assert.equal(threadRows.rows.get(CHAT)?.fullAccess, false);
  } finally {
    setLoginMode("single", true);
  }
});

test("multi-account installs refuse menu setPermissionMode('full') in memory on saved threads and drafts", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "ask" });
  browser.store.set("unsloth_chat_permission_mode", "ask");
  try {
    setLoginMode("multi");
    const state = await start("menu-grant-multi-in-memory-refusal");
    open(state, CHAT);
    state().setPermissionMode("full");
    assert.equal(state().permissionMode, "ask");
    assert.equal(state().bypassPermissions, false);
    assert.equal(state().chatFullAccessDraft, false);
    await settle();
    assert.equal(threadRows.rows.get(CHAT)?.fullAccess, undefined);

    state().setActiveThreadId(null);
    state().applyThreadScopedSettings(null, null);
    state().setPermissionMode("ask");
    state().setPermissionMode("full");
    assert.equal(state().permissionMode, "ask");
    assert.equal(state().bypassPermissions, false);
    assert.equal(state().chatFullAccessDraft, false);
  } finally {
    setLoginMode("single", true);
  }
});

test("a chat saved without Full access stays out of an installation-wide Full access, and others keep it", async () => {
  threadRows.reset();
  threadRows.rows.set(OTHER, { permissionMode: "ask", fullAccess: false });
  threadRows.rows.set(CHAT, { permissionMode: "auto" });
  const state = await start("install-full-opt-out");
  state().setDefaultPermissionMode("full");
  await settle();
  open(state, CHAT);
  assert.equal(state().permissionMode, "full");
  open(state, OTHER);
  assert.equal(state().permissionMode, "ask");
  assert.equal(state().bypassPermissions, false);
  assert.equal(state().confirmToolCalls, true);
  open(state, CHAT);
  assert.equal(state().permissionMode, "full", "the installation default applies again");
  assert.equal(state().bypassPermissions, true);

  open(state, OTHER);
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  assert.equal(state().permissionMode, "full", "New chat gets the installation default back too");

  const restarted = await start("install-full-opt-out-restart");
  open(restarted, OTHER);
  assert.equal(restarted().permissionMode, "ask", "after a restart too");
  assert.equal(restarted().bypassPermissions, false);
});

test("Full access picked before a chat's row is read keeps that row's own level", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "off" });
  threadRows.rows.set(OTHER, {});
  const state = await start("pairing-grant");
  state().setActiveThreadId(CHAT);
  state.module.beginThreadScopedPairing(CHAT);
  state().setPermissionMode("full");
  state().setActiveThreadId(OTHER);
  state.module.beginThreadScopedPairing(OTHER);
  state().setPermissionMode("full");
  await settle();
  assert.equal(threadRows.rows.get(CHAT)?.fullAccess, true);
  assert.equal(threadRows.rows.get(CHAT)?.permissionMode, "off");
  assert.equal(threadRows.rows.get(OTHER)?.permissionMode, "auto", "a row without one records the level underneath");
});

test("Full access on an unsent New Chat does not erase the default level other chats fall back to", async () => {
  threadRows.reset();
  threadRows.rows.set(OTHER, { permissionMode: "off" });
  const state = await start("draft-full-defaults");
  state().setActiveThreadId(null);
  state().setPermissionMode("full");
  assert.equal(state().permissionMode, "full");
  // The draft's first send creates its chat while Full access is still showing.
  state().adoptDefaultThreadRun("created-from-draft");
  state().setActiveThreadId("created-from-draft");
  state().applyThreadScopedSettings("created-from-draft", null);
  await settle();
  open(state, OTHER);
  assert.equal(state().permissionMode, "off");
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  assert.equal(state().permissionMode, "auto", "New Chat is back on the installation's level");
});

test("a chat that left installation-wide Full access without a saved level stays out of it", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { toolsEnabled: true, fullAccess: false });
  const state = await start("opted-out-no-level");
  state().setDefaultPermissionMode("full");
  assert.equal(state().permissionMode, "full");
  open(state, CHAT);
  assert.equal(state().permissionMode, "auto");
  assert.equal(state().bypassPermissions, false);
  state().setDefaultPermissionMode("auto");
});
