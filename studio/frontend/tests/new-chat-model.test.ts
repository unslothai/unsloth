// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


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
  isOnNewChatModel,
  noteLoadedModelForNewChat,
  readLoadedStatus,
  trackNewChatModelEject,
  useChatRuntimeStore,
} = await import("../src/features/chat/stores/chat-runtime-store.ts");

const LOCAL = "unsloth/Qwen3-0.6B-GGUF";
const OTHER_LOCAL = "unsloth/gemma-3-270m-it-GGUF";
const CLOUD = "external::openai::gpt-6-luna";
const OTHER_CLOUD = "external::anthropic::claude-haiku-5-5";
const REMEMBERED = "unsloth_chat_last_external_checkpoint";
const model = (modelId: string, ggufVariant: string | null = null) => ({
  modelId,
  ggufVariant,
  loadId: null,
  nativePathToken: null,
  nativePathExpiresAtMs: null,
});
const NONE = model("");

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
  assert.deepEqual(store().newChatModel, model(LOCAL, "Q4_K_M"));
  assert.equal(storage.has(REMEMBERED), false);
});

test("a pick in New chat is what the next New chat opens on", () => {
  store().setCheckpoint(LOCAL, "Q4_K_M");
  store().setCheckpoint(CLOUD, null);

  assert.deepEqual(store().newChatModel, model(CLOUD));
  assert.equal(storage.get(REMEMBERED), CLOUD);
});

test("a local model in a saved chat does not forget New chat's cloud model", () => {
  store().setCheckpoint(CLOUD, null);
  openSavedChat();
  store().setCheckpoint(LOCAL, "Q4_K_M");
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
  assert.deepEqual(store().newChatModel, model(LOCAL, "Q4_K_M"));
  store().setCheckpoint(OTHER_LOCAL, "Q8_0");
  assert.equal(store().newChatModel.modelId, LOCAL);
});

function finishLoad(pickedInChat: boolean) {
  const loaded = {
    ...model(LOCAL, "Q4_K_M"),
    nativePathToken: "grant",
    nativePathExpiresAtMs: 9,
  };
  store().setParams(
    { ...store().params, checkpoint: LOCAL },
    { fromModelDefaults: true },
  );
  noteLoadedModelForNewChat(loaded, pickedInChat);
  store().setCheckpoint(LOCAL, "Q4_K_M");
  return loaded;
}

test("a model loaded from New chat replaces its cloud model, even if a chat was opened meanwhile", () => {
  store().setCheckpoint(CLOUD, null);
  openSavedChat();
  const loaded = finishLoad(false);

  assert.deepEqual(store().newChatModel, loaded);
  assert.equal(storage.has(REMEMBERED), false);
});

test("a model loaded from a saved chat stays there, even if New chat was opened meanwhile", () => {
  store().setCheckpoint(CLOUD, null);
  finishLoad(true);

  assert.deepEqual(store().newChatModel, model(CLOUD));
  assert.equal(storage.get(REMEMBERED), CLOUD);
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

test("a saved chat's other quant of the same model does not replace New chat's quant", () => {
  store().setCheckpoint(LOCAL, "Q4_K_M");
  openSavedChat();
  store().setCheckpoint(LOCAL, "Q8_0");
  leaveSavedChat();
  store().setCheckpoint(LOCAL, "Q8_0");
  assert.equal(store().newChatModel.ggufVariant, "Q4_K_M");

  store().setCheckpoint(LOCAL, "Q4_K_M");
  store().setCheckpoint(LOCAL, "Q8_0");
  assert.equal(store().newChatModel.ggufVariant, "Q8_0");
});

test("another quant loaded from a saved chat does not reach a New chat opened meanwhile", async () => {
  for (const [pickedInChat, expected] of [
    [true, "Q4_K_M"],
    [false, "Q8_0"],
  ] as const) {
    leaveSavedChat();
    store().setCheckpoint(LOCAL, "Q4_K_M");
    noteLoadedModelForNewChat(model(LOCAL, "Q8_0"), pickedInChat);
    await readLoadedStatus(
      async () => store().setCheckpoint(LOCAL, "Q8_0"),
      pickedInChat,
    );
    assert.equal(store().activeGgufVariant, "Q8_0");
    assert.equal(store().newChatModel.ggufVariant, expected);
    store().clearCheckpoint();
    forgetNewChatModel();
  }
});

test("an NPU load belongs to the chat it was picked in, whichever is open when it finishes", () => {
  const npu = "npu/Qwen3-4B";
  store().setCheckpoint(CLOUD, null);
  store().setCheckpoint(npu, null, { pickedInChat: true });
  assert.deepEqual(store().newChatModel, model(CLOUD));
  assert.equal(storage.get(REMEMBERED), CLOUD);

  store().setCheckpoint(CLOUD, null);
  openSavedChat();
  store().setCheckpoint(npu, null, { pickedInChat: false });
  assert.deepEqual(store().newChatModel, model(npu));
  assert.equal(storage.has(REMEMBERED), false);
});

test("a saved chat's pick that lands in New chat leaves it off its own model until restored", () => {
  store().setCheckpoint(CLOUD, null);
  assert.equal(isOnNewChatModel(store()), true);
  store().setCheckpoint(LOCAL, "Q4_K_M", { pickedInChat: true });
  assert.equal(isOnNewChatModel(store()), false);
  store().setCheckpoint(CLOUD, null);
  assert.equal(isOnNewChatModel(store()), true);

  store().setCheckpoint(LOCAL, "Q4_K_M");
  store().setCheckpoint(LOCAL, "Q8_0");
  assert.equal(isOnNewChatModel(store()), true);
});

test("ejecting one quant leaves New chat on the other", () => {
  const loaded = (...quants: string[]) =>
    useChatRuntimeStore.setState({
      loadedModels: quants.map((quant) => ({
        id: LOCAL,
        quant,
        checkpoint: quants.length > 1 ? `${LOCAL}:${quant}` : LOCAL,
      })) as ReturnType<typeof store>["loadedModels"],
    });
  store().setCheckpoint(LOCAL, "Q4_K_M");
  openSavedChat();
  store().setCheckpoint(CLOUD, null);

  loaded("Q4_K_M", "Q8_0");
  let ejected = trackNewChatModelEject();
  loaded("Q4_K_M");
  ejected([`${LOCAL}:Q8_0`, LOCAL]);
  assert.deepEqual(store().newChatModel, model(LOCAL, "Q4_K_M"));

  loaded("Q4_K_M", "Q8_0");
  ejected = trackNewChatModelEject();
  ejected([`${LOCAL}:Q4_K_M`, LOCAL]);
  assert.deepEqual(store().newChatModel, NONE);

  leaveSavedChat();
  store().setCheckpoint(LOCAL, "Q4_K_M");
  loaded("Q4_K_M");
  trackNewChatModelEject()([LOCAL]);
  assert.deepEqual(store().newChatModel, NONE);
  useChatRuntimeStore.setState({ loadedModels: [] });
});

test("ejecting a saved chat's quant leaves New chat on its own", () => {
  store().setCheckpoint(LOCAL, "Q4_K_M");
  openSavedChat();
  store().setCheckpoint(LOCAL, "Q8_0");
  store().clearCheckpoint();
  assert.deepEqual(store().newChatModel, model(LOCAL, "Q4_K_M"));

  store().setCheckpoint(LOCAL, "Q4_K_M");
  store().clearCheckpoint();
  assert.deepEqual(store().newChatModel, NONE);
});

test("a local model does not keep the cloud model's hosted tools", () => {
  const hosted = {
    supportsBuiltinWebSearch: true,
    supportsBuiltinCodeExecution: true,
    supportsBuiltinImageGeneration: true,
    supportsBuiltinWebFetch: true,
  };
  store().setCheckpoint(CLOUD, null);
  useChatRuntimeStore.setState(hosted);
  store().setCheckpoint(LOCAL, "Q4_K_M");

  for (const key of Object.keys(hosted) as (keyof typeof hosted)[]) {
    assert.equal(store()[key], false, key);
  }
});

test("a saved chat's or Compare's late write does not become New chat's model", () => {
  store().setCheckpoint(LOCAL, "Q4_K_M");
  store().setCheckpoint(CLOUD, null, { pickedInChat: true });
  assert.deepEqual(store().newChatModel, model(LOCAL, "Q4_K_M"));
  assert.equal(storage.has(REMEMBERED), false);

  const page = readText("../src/features/chat/chat-page.tsx");
  const compare = readText("../src/features/chat/shared-composer.tsx");
  assert.match(page, /live\.setCheckpoint\(value, null, \{ pickedInChat: store\.chatOwnsModel \}\)/);
  assert.match(page, /setCheckpoint\(sel\.id, null, \{ pickedInChat: true \}\)/);
  assert.match(compare, /setCheckpoint\(selectedId, null, \{ pickedInChat: true \}\)/);
  assert.match(compare, /maxTokensCap: paneMaxTokensCap, pickedInChat: true/);
});

test("the chat page scopes the model before any effect and restores without loading", () => {
  const page = readText("../src/features/chat/chat-page.tsx");
  assert.match(
    page,
    /useLayoutEffect\(\(\) => \{\s*useChatRuntimeStore\.setState\(\{ chatOwnsModel \}\);/,
  );
  assert.match(page, /pickedInChat: store\.chatOwnsModel,/);
  const restore = page.slice(
    page.indexOf("const restoreNewChatModel = useCallback("),
    page.indexOf("const onNewChatModel ="),
  );
  assert.match(
    restore,
    /handleCheckpointChange\(modelId, \{ source: "external", adoptOnly: true \}\)/,
  );
  assert.doesNotMatch(restore, /selectModel|stageOrLoad/);
  assert.match(restore, /void refresh\(\{[^}]*previous \}\)/);
  assert.match(
    readText("../src/features/chat/hooks/use-chat-model-runtime.ts"),
    /\(wasResident \|\| options\?\.previous \|\| isSpeechOnlyStatus\(statusRes\)\) &&\s*selectedCheckpoint/,
  );
});
