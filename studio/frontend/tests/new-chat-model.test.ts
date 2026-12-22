// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A model change in a saved chat or Compare stays there; New chat keeps its own model.

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { beforeEach } from "node:test";

import { installLocalStorageFake, readText } from "./helpers/kit.ts";

const { store: storage } = installLocalStorageFake();
storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const {
  clearDeletedProviderSelection,
  forgetNewChatModel,
  useChatRuntimeStore,
} = await import("../src/features/chat/stores/chat-runtime-store.ts");

const LOCAL = "unsloth/Qwen3-0.6B-GGUF";
const OTHER_LOCAL = "unsloth/gemma-3-270m-it-GGUF";
const CLOUD = "external::openai::gpt-6-luna";
const OTHER_CLOUD = "external::anthropic::claude-haiku-5-5";
const REMEMBERED = "unsloth_chat_last_external_checkpoint";
const NONE = { modelId: "", ggufVariant: null };

const store = () => useChatRuntimeStore.getState();
const openSavedChat = () =>
  useChatRuntimeStore.setState({ chatOwnsModel: true });
const leaveSavedChat = () =>
  useChatRuntimeStore.setState({ chatOwnsModel: false });

beforeEach(() => {
  leaveSavedChat();
  store().clearCheckpoint();
  forgetNewChatModel();
  storage.delete(REMEMBERED);
});

test("opening a cloud chat leaves New chat on the loaded local model", () => {
  store().setCheckpoint(LOCAL, "Q4_K_M");
  openSavedChat();
  store().setCheckpoint(CLOUD, null);

  assert.equal(store().params.checkpoint, CLOUD);
  assert.deepEqual(store().newChatModel, {
    modelId: LOCAL,
    ggufVariant: "Q4_K_M",
  });
  // Reloading the page must not bring the cloud model back into New chat either.
  assert.equal(storage.has(REMEMBERED), false);
});

test("a pick in New chat is what the next New chat opens on", () => {
  store().setCheckpoint(LOCAL, "Q4_K_M");
  store().setCheckpoint(CLOUD, null);

  assert.deepEqual(store().newChatModel, { modelId: CLOUD, ggufVariant: null });
  assert.equal(storage.get(REMEMBERED), CLOUD);
});

test("a local model in a saved chat does not forget New chat's cloud model", () => {
  store().setCheckpoint(CLOUD, null);
  openSavedChat();
  store().setCheckpoint(LOCAL, "Q4_K_M");
  // Off the chat page, a status re-read repeats the open chat's model.
  leaveSavedChat();
  store().setCheckpoint(LOCAL, "Q4_K_M");

  assert.equal(store().newChatModel.modelId, CLOUD);
  assert.equal(storage.get(REMEMBERED), CLOUD);
});

test("with no model of its own, New chat takes a local one but never a cloud one", () => {
  openSavedChat();
  store().setCheckpoint(CLOUD, null);
  assert.deepEqual(store().newChatModel, NONE);

  store().setCheckpoint(LOCAL, "Q4_K_M");
  assert.deepEqual(store().newChatModel, {
    modelId: LOCAL,
    ggufVariant: "Q4_K_M",
  });
  store().setCheckpoint(OTHER_LOCAL, "Q8_0");
  assert.equal(store().newChatModel.modelId, LOCAL);
});

test("ejecting drops New chat's model only when it is the one ejected", () => {
  store().setCheckpoint(CLOUD, null);
  openSavedChat();
  store().setCheckpoint(LOCAL, "Q4_K_M");
  store().clearCheckpoint();
  assert.equal(store().newChatModel.modelId, CLOUD);
  assert.equal(storage.get(REMEMBERED), CLOUD);

  store().setCheckpoint(CLOUD, null);
  store().clearCheckpoint();
  assert.deepEqual(store().newChatModel, NONE);
  assert.equal(storage.has(REMEMBERED), false);
});

test("removing a connection drops New chat's model while another chat is open", () => {
  store().setCheckpoint(CLOUD, null);
  openSavedChat();
  store().setCheckpoint(OTHER_CLOUD, null);
  clearDeletedProviderSelection("openai");

  assert.deepEqual(store().newChatModel, NONE);
  assert.equal(storage.has(REMEMBERED), false);
  assert.equal(store().params.checkpoint, OTHER_CLOUD);
});

test("the chat page scopes the model before any effect and restores without loading", () => {
  const page = readText("../src/features/chat/chat-page.tsx");
  assert.match(
    page,
    /useLayoutEffect\(\(\) => \{\s*useChatRuntimeStore\.setState\(\{ chatOwnsModel \}\);/,
  );
  const restore = page.slice(
    page.indexOf("const restoreNewChatModel = useCallback("),
    page.indexOf("const newChatModelKey ="),
  );
  assert.match(
    restore,
    /handleCheckpointChange\(modelId, \{ source: "external", adoptOnly: true \}\)/,
  );
  assert.doesNotMatch(restore, /selectModel|stageOrLoad/);
});
