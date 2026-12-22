// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";
import {
  drainMockedTimers,
  enableCountedTimers,
} from "./helpers/mock-timer-drain.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);

const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { threadRows } = await import(
  "./helpers/store-stubs/chat-history-storage.ts"
);
const { useExternalProvidersStore } = await import(
  "../src/features/chat/stores/external-providers-store.ts"
);

const STORE_URL = new URL(
  "../src/features/chat/stores/chat-runtime-store.ts",
  import.meta.url,
).href;
const CODE_KEY = "unsloth_chat_code_tools_enabled";
const LOCAL = "unsloth/Qwen3-1.7B-GGUF";
const EXTERNAL = "external::anthropic::claude-opus-5";

type Store = Record<string, (...args: never[]) => unknown> & {
  params: { checkpoint: string };
  codeToolsEnabled: boolean;
  permissionMode: string;
};

interface StoreModule {
  useChatRuntimeStore: {
    getState: () => Store;
    setState: (patch: Record<string, unknown>) => void;
  };
  codeToolsOn: (state: Store) => boolean;
  beginThreadScopedPairing: (threadId: string) => void;
  awaitStartedThreadScopedSettingsWrites: () => Promise<void>;
}

let scenario = 0;

async function freshStore(codeOn: boolean, checkpoint = LOCAL) {
  scenario += 1;
  localStorageFake.set(CODE_KEY, String(codeOn));
  localStorageFake.delete("unsloth_chat_pills_by_model");
  settingsHttp.settings = { codeToolsEnabled: codeOn };
  settingsHttp.puts.length = 0;
  threadRows.reset();
  const mod: StoreModule = await import(
    `${STORE_URL}?scenario=fullaccess${scenario}`
  );
  const store = mod.useChatRuntimeStore;
  store.setState({
    params: { ...store.getState().params, checkpoint },
    supportsTools: true,
  });
  const on = () => mod.codeToolsOn(store.getState());
  return { mod, store, on, state: () => store.getState() };
}

function pick(state: Store, mode: string) {
  (state.setPermissionMode as (mode: string) => void)(mode);
}

function clickCode(state: Store, next: boolean) {
  (state.setCodeToolsEnabled as (enabled: boolean) => void)(next);
}

test("picking Full access turns Code on, and leaving it turns Code back off", async () => {
  const { on, state } = await freshStore(false);
  assert.equal(on(), false);
  pick(state(), "full");
  assert.equal(on(), true);
  assert.equal(state().codeToolsEnabled, false);
  assert.equal(localStorageFake.get(CODE_KEY), "false");
  for (const mode of ["auto", "ask", "off"]) {
    pick(state(), "full");
    assert.equal(on(), true);
    pick(state(), mode);
    assert.equal(on(), false, `leaving Full access for ${mode}`);
  }
});

test("the legacy bypass toggle behaves the same way", async () => {
  const { on, state } = await freshStore(false);
  (state().setBypassPermissions as (on: boolean) => void)(true);
  assert.equal(on(), true);
  (state().setBypassPermissions as (on: boolean) => void)(false);
  assert.equal(on(), false);
});

test("Code the user already had on stays on after Full access", async () => {
  const { on, state } = await freshStore(true);
  pick(state(), "full");
  assert.equal(on(), true);
  pick(state(), "auto");
  assert.equal(on(), true);
  assert.equal(localStorageFake.get(CODE_KEY), "true");
});

test("a Code click under Full access is the user's and survives leaving it", async () => {
  const off = await freshStore(false);
  pick(off.state(), "full");
  clickCode(off.state(), !off.on());
  assert.equal(off.on(), false, "the click turns the pill off");
  pick(off.state(), "full");
  assert.equal(off.on(), false);
  pick(off.state(), "auto");
  assert.equal(off.on(), false);

  const offThenOn = await freshStore(false);
  pick(offThenOn.state(), "full");
  clickCode(offThenOn.state(), false);
  clickCode(offThenOn.state(), true);
  pick(offThenOn.state(), "auto");
  assert.equal(offThenOn.on(), true);
  assert.equal(localStorageFake.get(CODE_KEY), "true");
});

function connect(
  id: string,
  providerType: string,
  baseUrl: string,
  apiType?: "chat_completions" | "responses",
) {
  useExternalProvidersStore.setState({
    providers: [
      { id, providerType, name: id, baseUrl, apiType, models: [], createdAt: 0, updatedAt: 0 },
    ],
  });
}

test("Full access does not turn on an external provider's code sandbox", async () => {
  for (const [type, baseUrl, apiType] of [
    ["anthropic", "https://api.anthropic.com"],
    ["openai", "https://api.openai.com/v1"],
    ["custom", "https://api.openai.com/v1", "responses"],
  ] as const) {
    connect("anthropic", type, baseUrl, apiType);
    const { on, state } = await freshStore(false, EXTERNAL);
    pick(state(), "full");
    assert.equal(on(), false, type);
  }
});

test("Full access turns Code on for a self-hosted endpoint, which has no sandbox of its own", async () => {
  for (const type of ["custom", "vllm", "ollama", "llama_cpp"]) {
    connect("basalt", type, "http://127.0.0.1:8080/v1");
    const { on, state } = await freshStore(false, "external::basalt::Qwen4-35B-A3B");
    pick(state(), "full");
    assert.equal(on(), true, type);
    pick(state(), "auto");
    assert.equal(on(), false, type);
  }
});

test("Full access grants nothing to a connection that is not loaded yet", async () => {
  useExternalProvidersStore.setState({ providers: [] });
  const { on, state } = await freshStore(false, "external::basalt::Qwen4-35B-A3B");
  pick(state(), "full");
  assert.equal(on(), false);
});

test("the turn-on reaches neither the installation nor the open chat's snapshot", async (t) => {
  enableCountedTimers(t);
  const tick = (ms: number) => t.mock.timers.tick(ms);
  const { mod, on, state } = await freshStore(false);
  const drain = () =>
    drainMockedTimers(tick, {
      label: "full access drain",
      barrier: () => mod.awaitStartedThreadScopedSettingsWrites(),
    });
  await (state().hydratePersistedSettings as () => Promise<void>)();
  await drain();
  (state().setActiveThreadId as (id: string) => void)("A");
  mod.beginThreadScopedPairing("A");
  (state().applyThreadScopedSettings as (id: string, s: null) => void)(
    "A",
    null,
  );
  pick(state(), "full");
  assert.equal(on(), true);
  (state().setToolsEnabled as (on: boolean) => void)(true);
  await drain();
  const row = threadRows.rows.get("A") as Record<string, unknown> | undefined;
  assert.ok(row, "the edit wrote chat A's snapshot");
  assert.notEqual(row.codeToolsEnabled, true);
  assert.equal(localStorageFake.get(CODE_KEY), "false");
  for (const put of settingsHttp.puts) {
    assert.notEqual(put.codeToolsEnabled, true);
  }
});

test("a chat opened after Full access was picked still gets the code tools", async (t) => {
  enableCountedTimers(t);
  const tick = (ms: number) => t.mock.timers.tick(ms);
  const { mod, store, on, state } = await freshStore(true);
  const drain = () =>
    drainMockedTimers(tick, {
      label: "cross-chat drain",
      barrier: () => mod.awaitStartedThreadScopedSettingsWrites(),
    });
  await (state().hydratePersistedSettings as () => Promise<void>)();
  await drain();
  (state().setActiveThreadId as (id: string) => void)("A");
  mod.beginThreadScopedPairing("A");
  (state().applyThreadScopedSettings as (id: string, s: null) => void)("A", null);
  pick(state(), "full");
  assert.equal(on(), true);

  (state().setActiveThreadId as (id: string) => void)("B");
  mod.beginThreadScopedPairing("B");
  (
    state().applyThreadScopedSettings as (
      id: string,
      s: Record<string, unknown>,
    ) => void
  )("B", { codeToolsEnabled: false, permissionMode: "auto" });
  await drain();
  assert.equal(state().permissionMode, "full", "Full access survives the switch");
  assert.equal(store.getState().params.checkpoint, LOCAL);
  assert.equal(on(), true, "so the code tools come with it");
});

test("a Code click under Full access survives a chat switch too", async (t) => {
  enableCountedTimers(t);
  const tick = (ms: number) => t.mock.timers.tick(ms);
  const { mod, on, state } = await freshStore(false);
  const drain = () =>
    drainMockedTimers(tick, {
      label: "cross-chat decline drain",
      barrier: () => mod.awaitStartedThreadScopedSettingsWrites(),
    });
  await (state().hydratePersistedSettings as () => Promise<void>)();
  await drain();
  (state().setActiveThreadId as (id: string) => void)("A");
  mod.beginThreadScopedPairing("A");
  (state().applyThreadScopedSettings as (id: string, s: null) => void)("A", null);
  pick(state(), "full");
  clickCode(state(), false);
  assert.equal(on(), false);

  (state().setActiveThreadId as (id: string) => void)("B");
  mod.beginThreadScopedPairing("B");
  (
    state().applyThreadScopedSettings as (
      id: string,
      s: Record<string, unknown>,
    ) => void
  )("B", { codeToolsEnabled: false, permissionMode: "auto" });
  await drain();
  assert.equal(on(), false, "a switch does not undo it");
});
