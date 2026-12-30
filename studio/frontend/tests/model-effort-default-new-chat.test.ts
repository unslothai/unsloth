// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { type TestContext } from "node:test";
import type * as chatRuntime from "../src/features/chat/stores/chat-runtime-store.ts";
import type * as applyStatus from "../src/features/chat/lib/apply-inference-status-to-store.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: storage } = installLocalStorageFake();
register("./thread-sampling-resolver.mjs", import.meta.url);
const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { threadRows } = await import("./helpers/store-stubs/chat-history-storage.ts");
const { clampReasoningEffortToLevels } = await import(
  "../src/features/chat/provider-capabilities.ts"
);
const { snapshotQueuedChatRunSettings } = await import(
  "../src/features/chat/utils/queued-chat-run-settings.ts"
);
const runtimeUrl = new URL(
  "../src/features/chat/stores/chat-runtime-store.ts",
  import.meta.url,
).href;
const applyUrl = new URL(
  "../src/features/chat/lib/apply-inference-status-to-store.ts",
  import.meta.url,
).href;

const QWEN3 = "unsloth/Qwen3-8B";
const QWEN4 = "unsloth/Qwen4-35B-A3B-GGUF";
const KIMI = "unsloth/Kimi-K3-GGUF";
const ladder = ["low", "high", "xhigh"];

function effortStatus(model: string, modelDefault: string | null, levels = ladder) {
  return {
    active_model: model,
    model_identifier: model,
    supports_reasoning: true,
    reasoning_style: "enable_thinking_effort",
    reasoning_effort_levels: levels,
    reasoning_effort_default: modelDefault,
  } as never;
}

async function freshStudio(t: TestContext, saved: Record<string, unknown> = {}) {
  storage.clear();
  storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
  settingsHttp.settings = { rememberParamsPerModel: false, ...saved };
  threadRows.reset();
  const scenario = `?scenario=${encodeURIComponent(t.name)}`;
  const runtime = (await import(runtimeUrl + scenario)) as typeof chatRuntime;
  const { applyActiveModelStatusToStore } = (await import(
    applyUrl + scenario
  )) as typeof applyStatus;
  t.after(async () => {
    await runtime.flushPendingChatSettings();
    await runtime.awaitStartedThreadScopedSettingsWrites();
  });
  const store = runtime.useChatRuntimeStore;
  await store.getState().hydratePersistedSettings();
  const sent = () => {
    const s = store.getState();
    return clampReasoningEffortToLevels(
      s.reasoningEffort,
      s.reasoningEffortLevels,
      s.reasoningEffortDefault,
    );
  };
  const openChat = async (id: string | null) => {
    store.getState().setActiveThreadId(id);
    store.getState().applyThreadScopedSettings(id, null);
    if (id !== null) await runtime.awaitThreadScopedSettingsWrite(id);
  };
  return { store, applyActiveModelStatusToStore, sent, openChat };
}

async function loadInsideChat(t: TestContext, modelDefault: string | null) {
  const studio = await freshStudio(t);
  studio.store.getState().setCheckpoint(QWEN3, null);
  await studio.openChat("old-chat");
  studio.store.getState().setCheckpoint(QWEN4, null);
  studio.applyActiveModelStatusToStore(effortStatus(QWEN4, modelDefault), {
    previousCheckpoint: QWEN3,
  });
  return studio;
}

test("new chats keep the model's own effort level after loading it inside a chat", async (t) => {
  const { sent, openChat } = await loadInsideChat(t, "high");
  assert.equal(sent(), "high");
  await openChat(null);
  assert.equal(sent(), "high");
  await openChat("chat-2");
  assert.equal(sent(), "high");
});

test("a page reload with the model already loaded starts at the model's own effort level", async (t) => {
  const { store, applyActiveModelStatusToStore, sent } = await freshStudio(t);
  store.getState().setCheckpoint(QWEN4, null);
  applyActiveModelStatusToStore(effortStatus(QWEN4, "high"), {
    previousCheckpoint: "",
    adoptingExistingServerModel: true,
  });
  assert.equal(sent(), "high");
});

test("a saved effort level the model offers is kept on reload and in new chats", async (t) => {
  const { store, applyActiveModelStatusToStore, sent, openChat } = await freshStudio(t, {
    reasoningEffort: "low",
  });
  store.getState().setCheckpoint(QWEN4, null);
  applyActiveModelStatusToStore(effortStatus(QWEN4, "high"), {
    previousCheckpoint: "",
    adoptingExistingServerModel: true,
  });
  assert.equal(sent(), "low");
  await openChat("chat-1");
  assert.equal(sent(), "low");
  await openChat(null);
  assert.equal(sent(), "low");
});

test("a level picked by hand on the new chat screen carries into new chats", async (t) => {
  const { store, sent, openChat } = await loadInsideChat(t, "high");
  await openChat(null);
  store.getState().setReasoningEffort("xhigh");
  await openChat("chat-2");
  assert.equal(sent(), "xhigh");
  await openChat(null);
  assert.equal(sent(), "xhigh");
});

test("a model without its own default still steps down to the nearest offered level", async (t) => {
  const { sent, openChat } = await loadInsideChat(t, null);
  await openChat(null);
  assert.equal(sent(), "low");
});

test("a queued turn keeps its own model's default after another resident model is picked", async (t) => {
  const { store, applyActiveModelStatusToStore } = await freshStudio(t);
  store.getState().setCheckpoint(KIMI, null);
  applyActiveModelStatusToStore(effortStatus(KIMI, "low", ["low", "high"]), {
    previousCheckpoint: "",
  });
  store.setState({ reasoningEffort: "medium" });
  const queued = snapshotQueuedChatRunSettings(store.getState());
  store.getState().setCheckpoint(QWEN4, null);
  applyActiveModelStatusToStore(effortStatus(QWEN4, "high"), {
    previousCheckpoint: KIMI,
  });
  const runtime = { ...store.getState(), ...queued };
  assert.equal(
    clampReasoningEffortToLevels(
      runtime.reasoningEffort,
      runtime.reasoningEffortLevels,
      runtime.reasoningEffortDefault,
    ),
    "low",
  );
});

const QWEN38 = "unsloth/Qwen3.8-27B-GGUF";
const MUSE = "unsloth/Muse-Glimmer-1.5-30B-GGUF";
const LEVELS = ["low", "medium", "high"];

/** Load, unload and chat switches of one user, who picks levels in between. */
async function user(t: TestContext) {
  const studio = await freshStudio(t);
  const { store, applyActiveModelStatusToStore } = studio;
  const load = (model: string, modelDefault: string | null) => {
    store.getState().clearCheckpoint();
    store.getState().setCheckpoint(model, null);
    applyActiveModelStatusToStore(effortStatus(model, modelDefault, LEVELS), {
      previousCheckpoint: QWEN3,
    });
  };
  return { ...studio, load, pick: store.getState().setReasoningEffort };
}

test("a level picked for a model survives an unload and another model and new chats", async (t) => {
  const { load, pick, sent, openChat } = await user(t);
  await openChat(null);
  load(QWEN38, "high");
  assert.equal(sent(), "high");
  pick("low");
  load(QWEN38, "high");
  assert.equal(sent(), "low");
  await openChat("chat-1");
  assert.equal(sent(), "low");
  await openChat(null);
  load(MUSE, null);
  pick("medium");
  load(QWEN38, "high");
  assert.equal(sent(), "low");
  pick("high");
  load(QWEN38, "high");
  assert.equal(sent(), "high");
  load(MUSE, null);
  assert.equal(sent(), "medium");
});

test("a level picked for one model does not reach a model with its own default", async (t) => {
  const { load, pick, sent, openChat } = await user(t);
  await openChat(null);
  load(MUSE, null);
  pick("low");
  load(QWEN38, "high");
  assert.equal(sent(), "high");
  await openChat("chat-1");
  assert.equal(sent(), "high");
  await openChat(null);
  assert.equal(sent(), "high");
});

test("a chat with its own level keeps it when the page finds the model already loaded", async (t) => {
  const { store, load, pick, sent, openChat, applyActiveModelStatusToStore } = await user(t);
  await openChat("chat-1");
  load(QWEN38, "high");
  pick("medium");
  await openChat(null);
  pick("low");
  store.getState().setActiveThreadId("chat-1");
  store.getState().applyThreadScopedSettings("chat-1", { reasoningEffort: "medium" });
  applyActiveModelStatusToStore(effortStatus(QWEN38, "high", LEVELS), {
    previousCheckpoint: QWEN3,
    adoptingExistingServerModel: true,
  });
  assert.equal(sent(), "medium");
});
