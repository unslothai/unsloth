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

const MODEL_A = "unsloth/model-a-GGUF";
const MODEL_B = "unsloth/model-b-GGUF";
const WEB_FETCH_KEY = "unsloth_chat_web_fetch_tools_enabled";

async function load(name: string) {
  const module = (await import(`${STORE}?scenario=${name}`)) as Runtime;
  runtimes.push(module);
  const state = () => module.useChatRuntimeStore.getState();
  return Object.assign(state, {
    module,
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

const runtimes: Runtime[] = [];
// A chat's settings are written through an import, which no timer covers.
const elapse = mockElapsedTime(() =>
  Promise.all(runtimes.map((runtime) => runtime.awaitStartedThreadScopedSettingsWrites())),
);
const settle = () => elapse(900);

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

test("a pill the next model never remembered goes back to the installation's", async () => {
  threadRows.reset();
  browser.store.set(WEB_FETCH_KEY, "false");
  browser.store.set(
    "unsloth_chat_pills_by_model",
    JSON.stringify({
      [MODEL_A]: { webFetchToolsEnabled: true },
      [MODEL_B]: { mcpEnabledForChat: true },
    }),
  );
  const state = await load("pills-partial-records");
  state.setModel(MODEL_A);
  state.open(null);
  assert.equal(state().webFetchToolsEnabled, true);

  state.setModel(MODEL_B);
  assert.equal(state().mcpEnabledForChat, true, "model B's own pick");
  assert.equal(state().webFetchToolsEnabled, false, "not model A's Fetch");
});

test("the external-model pill reads see a model's pills on New chat only", async () => {
  threadRows.reset();
  browser.store.set(
    "unsloth_chat_pills_by_model",
    JSON.stringify({ [MODEL_A]: { toolsEnabled: false } }),
  );
  threadRows.rows.set("chat-a", { toolsEnabled: true });
  const state = await load("pills-external-reads");
  const { rememberedModelPill } = state.module;
  state.setModel(MODEL_A);
  state.open(null);
  assert.equal(rememberedModelPill("toolsEnabled", MODEL_A), false);
  assert.equal(rememberedModelPill("toolsEnabled", MODEL_B), undefined);
  state.open("chat-a");
  await settle();
  assert.equal(
    rememberedModelPill("toolsEnabled", MODEL_A),
    undefined,
    "a chat's own pills win",
  );
});

test("Full access and incognito turning Research off do not rewrite the model's pick", async () => {
  threadRows.reset();
  browser.store.set(
    "unsloth_chat_pills_by_model",
    JSON.stringify({ [MODEL_A]: { deepResearchEnabled: true } }),
  );
  threadRows.rows.set("chat-a", {});
  const state = await load("pills-side-effects");
  state.setModel(MODEL_A);
  state.open("chat-a");
  state().setPermissionMode("full");
  state.open(null);
  assert.equal(state().deepResearchEnabled, false, "not on under Full access");
  state().setPermissionMode("auto");
  state().setIncognito(true);
  state().setIncognito(false);
  const remembered = JSON.parse(
    browser.store.get("unsloth_chat_pills_by_model") ?? "{}",
  );
  assert.equal(remembered[MODEL_A]?.deepResearchEnabled, true);
  state.setModel(MODEL_B);
  state.setModel(MODEL_A);
  assert.equal(
    state().deepResearchEnabled,
    true,
    "back once Full access is off",
  );
});

test("a status refresh under Full access does not re-arm a remembered Research", async () => {
  threadRows.reset();
  browser.store.set(
    "unsloth_chat_pills_by_model",
    JSON.stringify({ [MODEL_A]: { deepResearchEnabled: true } }),
  );
  const state = await load("pills-full-access-load");
  state.setModel(MODEL_A);
  state.open(null);
  state().setPermissionMode("full");
  assert.equal(
    state.module.resolveToolsEnabledOnLoad(true, MODEL_A).deepResearchEnabled,
    false,
  );
  state().setPermissionMode("auto");
  assert.equal(
    state.module.resolveToolsEnabledOnLoad(true, MODEL_A).deepResearchEnabled,
    true,
  );
});

test("starting a chat from remembered pills keeps the screen's other pills as they were", async () => {
  threadRows.reset();
  browser.store.delete("unsloth_chat_code_tools_enabled");
  browser.store.set(
    "unsloth_chat_pills_by_model",
    JSON.stringify({ [MODEL_A]: { toolsEnabled: false } }),
  );
  threadRows.rows.set("chat-new", {});
  const state = await load("pills-provider-defaults");
  state.setModel(MODEL_A);
  state.module.useChatRuntimeStore.setState({ codeToolsEnabled: false });
  state.open(null);
  assert.equal(state().toolsEnabled, false);
  state.open("chat-new");
  await settle();
  state.open(null);
  assert.equal(
    state().codeToolsEnabled,
    false,
    "Code stays off without an opt-in",
  );
});

test("a New chat toggle over remembered pills is what later chats on other models get", async () => {
  threadRows.reset();
  browser.store.set(WEB_FETCH_KEY, "true");
  browser.store.set(
    "unsloth_chat_pills_by_model",
    JSON.stringify({ [MODEL_A]: { webFetchToolsEnabled: true } }),
  );
  threadRows.rows.set("chat-new", {});
  const state = await load("pills-new-chat-toggle-underneath");
  state.setModel(MODEL_A);
  browser.store.set(
    "unsloth_chat_pills_by_model",
    JSON.stringify({ [MODEL_A]: { webFetchToolsEnabled: false } }),
  );
  state.setModel(MODEL_B);
  state.setModel(MODEL_A);
  assert.equal(state().webFetchToolsEnabled, false);
  state().setWebFetchToolsEnabled(true);
  state().setWebFetchToolsEnabled(false);
  state.open("chat-new");
  await settle();
  state.setModel(MODEL_B);
  state.open(null);
  assert.equal(
    state().webFetchToolsEnabled,
    false,
    "the installation default the toggle set",
  );
});

test("memory applied by the load-time resolver still leaves the defaults alone", async () => {
  threadRows.reset();
  browser.store.set("unsloth_chat_tools_enabled", "true");
  browser.store.set(
    "unsloth_chat_pills_by_model",
    JSON.stringify({ [MODEL_A]: { toolsEnabled: false } }),
  );
  threadRows.rows.set("chat-new", {});
  const state = await load("pills-resolver-first");
  const store = state.module.useChatRuntimeStore;
  store.setState((s) => ({
    params: { ...s.params, checkpoint: MODEL_A },
    supportsTools: false,
  }));
  state.open(null);
  store.setState({
    supportsTools: true,
    ...state.module.resolveToolsEnabledOnLoad(true, MODEL_A),
  });
  assert.equal(state().toolsEnabled, false);
  state.open("chat-new");
  await settle();
  state.setModel(MODEL_B);
  state.open(null);
  assert.equal(
    state().toolsEnabled,
    true,
    "model B gets the installation's Search",
  );
});

test("Research switching itself off after a run does not rewrite the model's pick", async () => {
  threadRows.reset();
  browser.store.set(
    "unsloth_chat_pills_by_model",
    JSON.stringify({ [MODEL_A]: { deepResearchEnabled: true } }),
  );
  threadRows.rows.set("chat-a", { deepResearchEnabled: true });
  const state = await load("pills-research-spent");
  state.setModel(MODEL_A);
  state.open("chat-a");
  state().setDeepResearchEnabled(false, { remember: false });
  await settle();
  assert.equal(threadRows.rows.get("chat-a")?.deepResearchEnabled, false);
  state.open(null);
  assert.equal(state().deepResearchEnabled, true, "New chat keeps the pick");
});

test("Reset preferences forgets the pills a model remembered", async () => {
  threadRows.reset();
  browser.store.delete("unsloth_chat_pills_by_model");
  browser.store.set("unsloth_chat_tools_enabled", "true");
  threadRows.rows.set("chat-a", { toolsEnabled: true });
  const state = await load("pills-reset");
  state.setModel(MODEL_A);
  state.open("chat-a");
  state().setToolsEnabled(false);
  await settle();
  assert.equal(browser.store.get("unsloth_chat_tools_enabled"), "true");
  state.open(null);
  assert.equal(state().toolsEnabled, false, "remembered before the reset");

  const { readSrcAsync } = await import("./helpers/kit.ts");
  const source = await readSrcAsync("features/settings/tabs/general-tab.tsx");
  const start = source.indexOf("const PREFS_KEYS");
  const list = source.slice(start, source.indexOf("];", start));
  for (const [, key] of list.matchAll(/"([^"]+)"/g)) browser.store.delete(key);

  const reloaded = await load("pills-reset-reload");
  reloaded.setModel(MODEL_A);
  reloaded.open(null);
  assert.equal(reloaded().toolsEnabled, true, "Search is back to the default");
});
