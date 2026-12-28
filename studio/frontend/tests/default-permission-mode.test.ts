// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";
import { mockElapsedTime } from "./helpers/mock-timer-drain.ts";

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
const FULL_KEY = "unsloth_chat_full_access_saved";
const ALWAYS_PREFIX = "unsloth_chat_always_allow:";
const savedKeys = () => [...browser.store.keys()].filter(key => key.startsWith(ALWAYS_PREFIX));
test.beforeEach(() => {
  for (const key of savedKeys()) browser.store.delete(key);
});
const CHAT = "chat-open-in-settings";

async function load(name: string) {
  const module = (await import(`${STORE}?scenario=${name}`)) as Runtime;
  runtimes.push(module);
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

const runtimes: Runtime[] = [];
// A chat's settings are written through an import, which no timer covers.
const elapse = mockElapsedTime(() =>
  Promise.all(runtimes.map((runtime) => runtime.awaitStartedThreadScopedSettingsWrites())),
);
const settle = () => elapse(900);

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

test("Full access is kept for the next launch as a local flag over the mirrored level", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, {});
  browser.store.set(MODE_KEY, "ask");
  browser.store.delete(FULL_KEY);
  const state = await load("settings-full");
  open(state, CHAT);

  state().setDefaultPermissionMode("full");
  await settle();
  assert.equal(state().permissionMode, "full");
  assert.equal(
    browser.store.get(MODE_KEY),
    "ask",
    "the mirrored level stays ask/auto/off",
  );
  assert.equal(browser.store.get(FULL_KEY), "true");

  const restarted = await load("settings-full-restart");
  assert.equal(restarted().permissionMode, "full");
  assert.equal(restarted().bypassPermissions, true);
  assert.equal(restarted().confirmToolCalls, false);
  assert.equal(restarted().deepResearchEnabled, false);
});

test("Full access picked in the composer is also where the next launch starts", async () => {
  threadRows.reset();
  browser.store.set(MODE_KEY, "auto");
  browser.store.delete(FULL_KEY);
  const state = await load("composer-full");
  open(state, null);

  state().setPermissionMode("full");
  await settle();
  const restarted = await load("composer-full-restart");
  assert.equal(restarted().permissionMode, "full");
});

test("leaving Full access, by a pick or by Deep Research, starts the next launch on the level beneath", async () => {
  threadRows.reset();
  browser.store.set(MODE_KEY, "ask");
  browser.store.set(FULL_KEY, "true");
  const picked = await load("leave-by-pick");
  assert.equal(picked().permissionMode, "full");
  picked().setPermissionMode("auto");
  await settle();
  assert.equal(browser.store.get(FULL_KEY), undefined);
  assert.equal((await load("leave-by-pick-restart"))().permissionMode, "auto");

  browser.store.set(MODE_KEY, "ask");
  browser.store.set(FULL_KEY, "true");
  const research = await load("leave-by-research");
  research().setDeepResearchEnabled(true);
  await settle();
  assert.equal(browser.store.get(FULL_KEY), undefined);
  assert.equal(
    (await load("leave-by-research-restart"))().permissionMode,
    "ask",
  );
});

test("an install that turns multi-user forgets the saved Full access", async () => {
  const { resetFullAccessForMultiUser } = await import(
    "../src/lib/account-transition.ts"
  );
  browser.store.set(FULL_KEY, "true");
  resetFullAccessForMultiUser(globalThis.localStorage);
  assert.equal(browser.store.get(FULL_KEY), undefined);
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

test("the store's copy of the login hint key matches login-client's", async () => {
  const { LOGIN_MODE_HINT_KEY } = await import(
    "../src/features/auth/login-client.ts"
  );
  const { FULL_ACCESS_LOGIN_HINT_KEY } = (await load("hint-key")).module;
  assert.equal(FULL_ACCESS_LOGIN_HINT_KEY, LOGIN_MODE_HINT_KEY);
});

test("a restricted or multi-user hint keeps a saved Full access from being restored", async () => {
  browser.store.set(MODE_KEY, "ask");
  browser.store.set(FULL_KEY, "true");
  browser.store.set("unsloth.auth-login-mode.v1", "restricted");
  const state = await load("restricted-restart");
  assert.equal(state().permissionMode, "ask");
  browser.store.delete("unsloth.auth-login-mode.v1");
  browser.store.delete(FULL_KEY);
});

test("Reset preferences forgets a saved Full access and its banner choice", async () => {
  const { readSrcAsync } = await import("./helpers/kit.ts");
  const source = await readSrcAsync("features/settings/tabs/general-tab.tsx");
  const start = source.indexOf("const PREFS_KEYS");
  const list = source.slice(start, source.indexOf("];", start));
  const { CHAT_FULL_ACCESS_SAVED_KEY, FULL_ACCESS_BANNER_HIDDEN_KEY } = (
    await load("reset-keys")
  ).module;
  assert.ok(
    list.includes(`"${CHAT_FULL_ACCESS_SAVED_KEY}"`),
    "saved Full access survives a reset",
  );
  assert.ok(
    list.includes(`"${FULL_ACCESS_BANNER_HIDDEN_KEY}"`),
    "banner choice survives a reset",
  );
  assert.match(source, /forgetAlwaysAllowed\(\)/);
});

test("Settings shows the saved default, and can save the open chat's own level as the default", async () => {
  threadRows.reset();
  threadRows.rows.set(CHAT, { permissionMode: "off" });
  browser.store.set(MODE_KEY, "ask");
  browser.store.delete(FULL_KEY);
  const state = await load("settings-shows-default");
  open(state, CHAT);
  assert.equal(state().permissionMode, "off", "the chat holds its own level");
  assert.equal(
    state.module.loadDefaultPermissionMode(),
    "ask",
    "Settings shows the default",
  );

  let seenOnNotify: string | undefined;
  const stop = state.module.useChatRuntimeStore.subscribe(() => {
    seenOnNotify ??= state.module.loadDefaultPermissionMode();
  });
  state().setDefaultPermissionMode("off");
  stop();
  assert.equal(seenOnNotify, "off", "saved before the store notifies Settings");
  await settle();
  assert.equal(browser.store.get(MODE_KEY), "off");
  open(state, null);
  assert.equal(state().permissionMode, "off", "a new chat starts with it");
});

test("Settings shows a live Full access even where it is not saved, and never where it is not allowed", async () => {
  const { settingsPermissionMode } = (await load("settings-shown")).module;
  assert.equal(
    settingsPermissionMode("full", "ask", true),
    "full",
    "a multi-user owner's unsaved Full access",
  );
  assert.equal(
    settingsPermissionMode("off", "ask", true),
    "ask",
    "otherwise the saved default",
  );
  assert.equal(
    settingsPermissionMode("ask", "full", true),
    "full",
    "a saved Full access",
  );
  assert.equal(
    settingsPermissionMode("full", "full", false),
    "auto",
    "not offered where it is not allowed",
  );
});

test("the Full access banner shows above the composer of a conversation, not on the new chat page", async () => {
  const { readSrcAsync } = await import("./helpers/kit.ts");
  const source = await readSrcAsync("components/assistant-ui/thread.tsx");
  const uses = [...source.matchAll(/<FullAccessBanner\b/g)].map((m) => m.index);
  assert.equal(uses.length, 1);
  const dock = source.indexOf("const ThreadComposerDock");
  const welcome = source.indexOf("const ThreadWelcome");
  assert.ok(uses[0] > dock && uses[0] < welcome, "inside the composer dock");
  assert.match(
    source.slice(uses[0] - 300, uses[0]),
    /\{!threadIsEmpty && showPermissions && \(/,
    "only once the chat has messages",
  );
});

test("the Full access banner's Learn more opens the sandboxing docs", async () => {
  const { readSrcAsync } = await import("./helpers/kit.ts");
  const banner = await readSrcAsync("features/chat/full-access-banner.tsx");
  assert.match(banner, /onClick=\{\(\) => openExternalLink\(SANDBOX_DOCS_URL\)\}/);
  const { SANDBOX_DOCS_URL } = await import(
    "../src/features/chat/sandbox-level.ts"
  );
  assert.equal(
    SANDBOX_DOCS_URL,
    "https://unsloth.ai/docs/new/studio/sandboxing-in-unsloth",
  );
});

test("asking again takes back Always allow", async () => {
  const state = await load("ask-forgets-always-allow");
  const remembered = () => [...state().alwaysAllowToolsBySession.keys()].sort();
  const allow = () => {
    state().setPermissionMode("auto");
    for (const scope of ["_default:chat-a", "project:chat-a", "_default:chat-b"]) {
      state().allowToolAlways(scope, "terminal");
    }
  };
  open(state, "chat-a");
  for (const ask of [() => state().setPermissionMode("ask"), () => state().setConfirmToolCalls(true)]) {
    allow();
    ask();
    assert.equal(state().permissionMode, "ask");
    assert.deepEqual(remembered(), ["_default:chat-b"], "only the open chat asks again");
  }
  allow();
  state().setDefaultPermissionMode("ask");
  assert.deepEqual(remembered(), [], "a new default covers every chat");

  allow();
  open(state, null);
  state().setPermissionMode("ask");
  assert.deepEqual(remembered(), [], "Compare has no open chat, so its panes ask again too");

  allow();
  state().setActiveThreadId("draft");
  state().applyThreadScopedSettings(null, null);
  state().setPermissionMode("ask");
  assert.deepEqual(remembered(), [], "an unsent chat's level is the default");
});

test("Always allow holds when pressed while asking, and through every looser level", async () => {
  const state = await load("always-allow-holds");
  open(state, "chat-a");
  state().setPermissionMode("ask");
  state().allowToolAlways("_default:chat-a", "terminal");
  for (const level of ["auto", "off"] as const) state().setPermissionMode(level);
  state().setConfirmToolCalls(false);
  assert.deepEqual([...state().alwaysAllowToolsBySession.keys()], ["_default:chat-a"]);
});

test("Ask takes back Always allow in the open chat and its side chats together, and in no other chat", async () => {
  const state = await load("ask-with-side-chats");
  open(state, "main");
  const shared = ["side-1", "side-2", undefined].map((id) => state.module.shareLevelWithSideChat(() => id));
  const allow = (...chats: string[]) => {
    for (const chat of chats) state().allowToolAlways(`_default:${chat}`, "terminal");
  };
  const remembered = () => [...state().alwaysAllowToolsBySession.keys()].map((scope) => scope.split(":")[1]).sort();
  for (const ask of [() => state().setPermissionMode("ask"), () => state().setConfirmToolCalls(true)]) {
    state().setPermissionMode("auto");
    allow("main", "side-1", "side-2", "other", "side-of-other");
    ask();
    assert.deepEqual(remembered(), ["other", "side-of-other"]);
    allow("side-1");
    open(state, "other");
    open(state, "main");
    state().setDeepResearchEnabled(true);
    assert.deepEqual(remembered(), ["other", "side-1", "side-of-other"], "pressed while asking, it holds");
  }
  for (const closed of shared) closed();
  state().setPermissionMode("auto");
  state().setPermissionMode("ask");
  assert.deepEqual(remembered(), ["other", "side-1", "side-of-other"], "a closed side chat is no longer asked for");
});

test("a level picked for the open chat ends its side chat's own Full access, and no other chat's", async () => {
  const state = await load("side-chat-full-access");
  open(state, "main");
  const close = state.module.shareLevelWithSideChat(() => "side");
  const grant = () => {
    for (const threadId of ["side", "other"]) {
      state().grantChatFullAccess({ runId: `run-${threadId}`, threadId, sessionId: "s" });
    }
  };
  const granted = () => Object.keys(state().chatFullAccessGrants).sort();
  for (const pick of [() => state().setPermissionMode("ask"), () => state().setPermissionMode("auto"), () => state().setConfirmToolCalls(true)]) {
    grant();
    pick();
    assert.deepEqual(granted(), ["run-other"]);
  }
  grant();
  state().setDeepResearchEnabled(true);
  assert.deepEqual(granted(), ["run-other", "run-side"], "Deep research is no level");
  close();
});

test("a side chat started in a used tab is allowed nothing the last one was", async () => {
  const state = await load("side-chat-reused-tab");
  open(state, "main");
  for (const threadId of ["side", "main"]) {
    state().allowToolAlways(`_default:${threadId}`, "terminal");
    state().grantChatFullAccess({ runId: `run-${threadId}`, threadId, sessionId: "s" });
  }
  const version = state().chatPermissionChoiceVersion;
  state.module.forgetChatPermissions("side");
  assert.equal(state().chatPermissionChoiceVersion, version + 1, "a late answer grants nothing");
  assert.deepEqual([...state().alwaysAllowToolsBySession.keys()], ["_default:main"]);
  assert.deepEqual(Object.keys(state().chatFullAccessGrants), ["run-main"]);
  assert.equal(state().permissionMode, "full");
});

test("picking Ask while already on Ask reaches the store", async () => {
  const { readSrcAsync } = await import("./helpers/kit.ts");
  assert.match(
    await readSrcAsync("features/chat/permission-mode-select.tsx"),
    /if \(option\.value === permissionMode && option\.value !== "ask"\) return;/,
  );
});

test("Always allow for a built-in tool holds in its chat after a restart, and Ask still takes it back", async () => {
  const state = await load("always-allow-saved");
  state().allowToolAlways("project:chat-a", "read_file");
  state().allowToolAlways("_default:chat-b", "terminal");

  const restarted = await load("always-allow-restarted");
  assert.deepEqual(
    [...restarted().alwaysAllowToolsBySession].map(([scope, tools]) => [scope, [...tools]]),
    [["project:chat-a", [["read_file", ""]]], ["_default:chat-b", [["terminal", ""]]]],
  );
  open(restarted, "chat-a");
  restarted().setPermissionMode("ask");
  restarted.module.forgetChatPermissions("chat-b");
  assert.deepEqual(savedKeys(), []);
  assert.equal((await load("always-allow-taken-back"))().alwaysAllowToolsBySession.size, 0);
});

test("app tools, chats with no id yet and temporary chats are allowed only until Studio closes", async () => {
  const state = await load("always-allow-unsaved");
  state().allowToolAlways("_default:saved", "read_file");
  state().setActiveThreadId("temp");
  state().applyThreadScopedSettings("temp", null, { temporary: true });
  state().allowToolAlways("_default:temp", "terminal");
  state().allowToolAlways("_default", "terminal");
  state().allowToolAlways("project-1", "terminal");
  state().allowToolAlways("_default:chat-a", "mcp__cafe__send", "conn-a");
  state().allowToolAlways("_default:chat-a", "mcp__cafe__list");
  assert.equal(state().alwaysAllowToolsBySession.size, 5);
  assert.deepEqual([...(await load("saved-only"))().alwaysAllowToolsBySession.keys()], ["_default:saved"]);
});

test("an overlapping write in a second window cannot restore a revoked choice", async () => {
  const first = await load("revoke-during-write");
  first().allowToolAlways("_default:a", "read_file");
  const second = await load("concurrent-write");
  const write = browser.storage.setItem;
  browser.storage.setItem = (key, value) => {
    browser.storage.setItem = write;
    first.module.forgetChatPermissions("a");
    write(key, value);
  };
  try {
    second().allowToolAlways("_default:b", "read_file");
  } finally {
    browser.storage.setItem = write;
  }
  assert.deepEqual([...(await load("after-overlap"))().alwaysAllowToolsBySession.keys()], ["_default:b"]);
});

test("a window editing before the storage event keeps the other window's choices", async () => {
  const first = await load("first-window");
  first().allowToolAlways("_default:a", "read_file");
  const second = await load("second-window");
  first.module.forgetChatPermissions("a");
  first().allowToolAlways("_default:b", "read_file");
  second().allowToolAlways("_default:c", "read_file");
  const restarted = await load("after-window-edits");
  assert.deepEqual([...restarted().alwaysAllowToolsBySession.keys()], ["_default:b", "_default:c"]);
});

test("a grant taken back in another window is not written back, and unreadable storage allows nothing", async () => {
  const state = await load("always-allow-windows");
  state().allowToolAlways("_default:chat-a", "terminal");
  state().allowToolAlways("_default:chat-a", "mcp__cafe__send", "conn-a");
  const [key] = savedKeys();
  assert.ok(key);
  browser.store.delete(key);
  browser.fireWindowEvent("storage", { key, newValue: null });
  assert.deepEqual(
    [...(state().alwaysAllowToolsBySession.get("_default:chat-a") ?? [])],
    [["mcp__cafe__send", "conn-a"]],
  );
  state().allowToolAlways("_default:chat-b", "python");
  assert.deepEqual([...(await load("reopened-b"))().alwaysAllowToolsBySession.keys()], ["_default:chat-b"]);
});

test("invalid saved choices allow nothing", async () => {
  for (const bad of ["{", "{}", '["_default","terminal"]', '["a:b",1]', '["a:b","mcp__x__y"]']) {
    browser.store.set(ALWAYS_PREFIX + bad, "1");
  }
  browser.store.set(ALWAYS_PREFIX + '["a:b","terminal"]', "broken");
  browser.store.set(ALWAYS_PREFIX + '["a:b","python"]', "Infinity");
  browser.store.set(ALWAYS_PREFIX + '["a:b","read_file"]', "1.5");
  assert.equal((await load("always-allow-bad"))().alwaysAllowToolsBySession.size, 0);
});

test("a delayed storage event neither revives a revoked tool nor rescans an already synced window", async () => {
  const state = await load("approval-events");
  state().allowToolAlways("_default:a", "terminal");
  state().allowToolAlways("_default:b", "terminal");
  const [a, b] = savedKeys();
  browser.store.delete(a);
  browser.store.delete(b);
  browser.fireWindowEvent("storage", { key: a, newValue: null });
  const cleared = state().alwaysAllowToolsBySession;
  assert.equal(cleared.size, 0);
  browser.fireWindowEvent("storage", { key: b, newValue: "1" });
  assert.equal(state().alwaysAllowToolsBySession, cleared);
  browser.store.set(b, "2");
  browser.fireWindowEvent("storage", { key: b, newValue: null });
  assert.deepEqual([...state().alwaysAllowToolsBySession.keys()], ["_default:b"]);
});

test("the saving window drops evicted grants but keeps memory-only choices", async () => {
  for (let i = 0; i < 500; i++) {
    browser.store.set(ALWAYS_PREFIX + JSON.stringify([`p:${i}`, "terminal"]), String(i + 1));
  }
  const state = await load("approval-limit");
  state().allowToolAlways("p:0", "mcp__app__send", "conn");
  state().allowToolAlways("p:500", "terminal");
  assert.equal(savedKeys().length, 500);
  assert.deepEqual([...state().alwaysAllowToolsBySession.get("p:0")!], [["mcp__app__send", "conn"]]);
  assert.equal(state().alwaysAllowToolsBySession.get("p:500")?.get("terminal"), "");
  browser.store.set(ALWAYS_PREFIX + '["p:0","terminal"]', "1");
  const reopened = (await load("approval-limit-on-open"))().alwaysAllowToolsBySession;
  assert.equal(reopened.size, 500);
  assert.equal(reopened.has("p:0"), false);
});
