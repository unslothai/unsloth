// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test, { type TestContext } from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";
import { drainMockedTimers, enableCountedTimers } from "./helpers/mock-timer-drain.ts";

const { store: localStorageFake, fireWindowEvent } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);

const { deepMerge, settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { threadRows } = await import("./helpers/store-stubs/chat-history-storage.ts");
const {
  applyPresetForProvider,
  BUILTIN_PRESETS,
  editedSamplingKey,
  mergeBackendRecommendedInference,
} = await import("../src/features/chat/presets/preset-policy.ts");
const { copyChatEditedSamplingKeys } = await import(
  "../src/features/chat/utils/chat-edited-sampling-keys.ts"
);
const { resolveQwenThinkingParams } = await import("../src/features/chat/utils/qwen-sampling-table.ts");
const { sanitizeThreadScopedSettings, withRunThreadScopedSettings } = await import(
  "../src/features/chat/utils/thread-scoped-settings.ts"
);

const STORE_URL = new URL(
  "../src/features/chat/stores/chat-runtime-store.ts",
  import.meta.url,
).href;
const QWEN_PARAMS_URL = new URL(
  "../src/features/chat/utils/qwen-params.ts",
  import.meta.url,
).href;

const GEMMA = "unsloth/gemma-4-E2B-it-GGUF";
const LLAMA = "unsloth/Llama-3.2-1B-Instruct-GGUF";
const QWEN = "unsloth/Qwen3.5-9B-GGUF";
const CONNECTED = "external::provider::model";
const CONTEXT = 8192;
const RECOMMENDED: Record<string, Record<string, number>> = {
  [GEMMA]: { temperature: 1, top_p: 0.95, top_k: 64, min_p: 0, presence_penalty: 0 },
  [QWEN]: { temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0, presence_penalty: 1.5 },
  [LLAMA]: { temperature: 1.5, top_p: 0.95, top_k: -1, min_p: 0.1, presence_penalty: 0 },
};

type State = Record<string, (...args: never[]) => unknown> & {
  params: Record<string, unknown>;
  activePresetSource: string;
  presetEditedKeys: string[];
};

interface Store {
  useChatRuntimeStore: { getState: () => State };
  CROSS_WINDOW_EDIT_KEY: string;
  withChatOwnedSettings: (state: State) => State;
  withLoadedModelOverrides: (run: State, live: State) => State;
  takeTemporaryChatSettings: (threadId: string) => unknown;
  beginThreadScopedPairing: (threadId: string) => void;
  awaitStartedThreadScopedSettingsWrites: () => Promise<void>;
}

let scenario = 0;

async function world(
  t: TestContext,
  { reload = false, tick = enableCountedTimers(t) }: { reload?: boolean; tick?: (ms: number) => void } = {},
) {
  scenario += 1;
  if (!reload) {
    settingsHttp.settings = {};
    settingsHttp.puts.length = 0;
    threadRows.reset();
    localStorageFake.delete("unsloth_chat_edited_sampling_keys");
  } else {
    for (const put of settingsHttp.puts.splice(0)) {
      settingsHttp.settings = deepMerge(settingsHttp.settings, put);
    }
  }
  const mod = (await import(`${STORE_URL}?scenario=edit-scope-${scenario}`)) as Store;
  const qwen = (await import(`${QWEN_PARAMS_URL}?scenario=edit-scope-${scenario}`)) as {
    applyQwenThinkingParams: (on: boolean, applyMode?: () => void) => void;
  };
  const state = () => mod.useChatRuntimeStore.getState();
  const drain = () =>
    drainMockedTimers(tick, {
      label: "edit-scope drain",
      barrier: () => mod.awaitStartedThreadScopedSettingsWrites(),
    });
  await state().hydratePersistedSettings();
  return {
    mod,
    tick,
    state,
    drain,
    think: qwen.applyQwenThinkingParams,
    open(threadId: string) {
      state().setActiveThreadId(threadId as never);
      mod.beginThreadScopedPairing(threadId);
      const row = threadRows.rows.get(threadId);
      state().applyThreadScopedSettings(
        threadId as never,
        (row ? sanitizeThreadScopedSettings(row) : null) as never,
      );
    },
    newChat() {
      state().setActiveThreadId(null as never);
      state().applyThreadScopedSettings(null as never, null as never);
    },
    load(modelId: string) {
      const live = state();
      live.setParams(
        mergeBackendRecommendedInference({
          current: live.params as never,
          response: { inference: RECOMMENDED[modelId], is_gguf: true, context_length: CONTEXT },
          modelId,
          presetSource: live.activePresetSource as never,
          presetEditedKeys: live.presetEditedKeys as never,
          loadedContextLength: CONTEXT,
        }) as never,
        { fromModelDefaults: true, maxTokensCap: CONTEXT } as never,
      );
    },
    moveTemperature(value: number) {
      this.move("temperature", value);
    },
    move(key: string, value: number) {
      state().setActivePresetSource("modified" as never, editedSamplingKey(key as never) as never);
      state().setParams({ ...state().params, [key]: value } as never);
    },
  };
}

test("a temperature set in one chat leaves the next chat's model on its own recommendation", async (t) => {
  const w = await world(t);
  w.open("A");
  w.load(GEMMA);
  await w.drain();
  w.moveTemperature(0);
  await w.drain();
  assert.equal(w.state().params.temperature, 0);

  w.newChat();
  w.load(LLAMA);
  await w.drain();
  assert.equal(w.state().params.temperature, 1.5);

  w.open("A");
  await w.drain();
  assert.equal(w.state().params.temperature, 0);
  assert.equal(threadRows.rows.get("A")?.temperature, 0);
});

test("a temperature set in a chat still holds when that chat switches model", async (t) => {
  const w = await world(t);
  w.open("A");
  w.load(GEMMA);
  await w.drain();
  w.moveTemperature(0.2);
  await w.drain();
  w.load(LLAMA);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.2);
});

test("committing the displayed sampling value still pins it to the chat", async (t) => {
  const w = await world(t);
  w.open("A");
  w.load(GEMMA);
  await w.drain();
  w.move("topK", 40);
  w.move("presencePenalty", 0);
  await w.drain();

  w.load(QWEN);
  await w.drain();
  assert.equal(w.state().params.presencePenalty, 0);
  assert.equal(threadRows.rows.get("A")?.presencePenalty, 0);
});

test("a temperature set with no chat open still carries over to the next model", async (t) => {
  const w = await world(t);
  w.newChat();
  w.load(GEMMA);
  w.moveTemperature(0.2);
  await w.drain();
  w.load(LLAMA);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.2);
  assert.deepEqual(w.state().presetEditedKeys, ["temperature"]);
});

for (const startup of [true, false]) {
  test(`a slider edited before sending in ${startup ? "the startup draft" : "New chat"} stays with that chat`, async (t) => {
    const w = await world(t);
    w.load(QWEN);
    if (startup) w.state().setActiveThreadId("A" as never);
    const value = startup ? 0 : 0.7;
    w.moveTemperature(value);
    if (!startup) {
      w.state().setActiveThreadId("A" as never, { fromDraft: true, draftMaterialized: true } as never);
    }
    w.open("A");
    await w.drain();

    const saved = threadRows.rows.get("A");
    assert.equal(saved?.temperature, value);
    assert.equal(saved?.temperatureEdited, true);
    assert.equal(saved?.topP, undefined);
    assert.equal(saved?.topPEdited, undefined);

    w.newChat();
    assert.equal(w.state().params.temperature, value);
    w.moveTemperature(1.75);
    await w.drain();
    w.open("A");
    assert.equal(w.state().params.temperature, value);
    w.think(false);
    await w.drain();
    assert.equal(w.state().params.temperature, value);
    assert.equal(w.state().params.topP, 0.8);
    w.newChat();
    assert.equal(w.state().params.temperature, 1.75);
  });
}

type World = Awaited<ReturnType<typeof world>>;

function sendUnread(w: World, id = "A") {
  w.state().setActiveThreadId(id as never, { fromDraft: true, draftMaterialized: true } as never);
  w.mod.beginThreadScopedPairing(id);
}

function sendFirst(w: World, id = "A") {
  sendUnread(w, id);
  w.open(id);
}

function moveBack(w: World) {
  w.moveTemperature(0.2);
  w.state().setActivePresetSource("builtin-default" as never, "temperature" as never);
  w.state().setParams({ ...w.state().params, temperature: 1 } as never);
}

function startLoading(w: World, id: string) {
  const pick = { id, ggufVariant: null, nativePathToken: null };
  const lease = w.state().beginModelLoading("load" as never);
  assert.ok(lease);
  w.state().setLoadingModelPick(pick as never);
  return ({ stopped = false } = {}) => {
    if (!stopped) w.load(id);
    w.state().clearLoadingModelPick(pick as never);
    w.state().endModelLoading(lease as never);
  };
}

test("every slider moved in the draft is saved, and a released one is not", async (t) => {
  const w = await world(t);
  w.load(QWEN);
  const moved = { temperature: 0.2, topP: 0.5, topK: 30, minP: 0.05, presencePenalty: 0.4 };
  for (const [key, value] of Object.entries(moved)) w.move(key, value);
  w.state().releasePresetEditedKeys(["topK"] as never);
  sendFirst(w);
  await w.drain();
  const { topK, ...kept } = moved;
  const saved = threadRows.rows.get("A") as Record<string, unknown>;
  for (const [key, value] of Object.entries(kept)) {
    assert.equal(saved[key], value, key);
    assert.equal(saved[`${key}Edited`], true, key);
  }
  assert.equal(saved.topK, undefined);
});

function rememberFor(w: World, id = QWEN) {
  if (id === QWEN) w.load(id);
  else w.state().setCheckpoint(id as never);
  w.moveTemperature(0.8);
  w.load(GEMMA);
  w.state().resetDraftChatSettings();
}

const DRAFTS: Record<string, { run: (w: World) => void; saved: number | undefined; edited?: boolean }> = {
  "moved, then another model picked": {
    run: (w) => { w.load(GEMMA); w.moveTemperature(0.2); w.load(QWEN); sendFirst(w); },
    saved: 0.2,
  },
  "moved, then a model with its own value tried and left again": {
    run: (w) => { rememberFor(w); w.moveTemperature(0.2); w.load(QWEN); w.load(GEMMA); sendFirst(w); },
    saved: 0.2,
  },
  "moved before any model is loaded": {
    run: (w) => { w.moveTemperature(0.2); w.load(QWEN); sendFirst(w); },
    saved: 0.2,
  },
  "moved and sent with no model, before one with its own value loads": {
    run: (w) => { rememberFor(w); w.state().clearCheckpoint(); w.moveTemperature(0.2); sendFirst(w); w.load(QWEN); },
    saved: 0.2,
  },
  "moved during a load and sent after it": {
    run: (w) => { w.load(GEMMA); const end = startLoading(w, QWEN); w.moveTemperature(0.2); end(); sendFirst(w); },
    saved: 0.2,
  },
  "moved and sent during a load": {
    run: (w) => { w.load(GEMMA); const end = startLoading(w, QWEN); w.moveTemperature(0.2); sendFirst(w); end(); },
    saved: 0.2,
  },
  "moved and sent during a load that is then stopped": {
    run: (w) => { w.load(GEMMA); const end = startLoading(w, QWEN); w.moveTemperature(0.2); sendFirst(w); end({ stopped: true }); },
    saved: 0.2,
  },
  "moved and sent during a load, then left before it ends": {
    run: (w) => {
      w.load(GEMMA);
      const end = startLoading(w, QWEN);
      w.moveTemperature(0.2);
      sendFirst(w);
      w.newChat();
      end();
    },
    saved: 0.2,
  },
  "moved, then a connected model picked": {
    run: (w) => { w.load(GEMMA); w.moveTemperature(0.2); w.state().setCheckpoint(CONNECTED as never); sendFirst(w); },
    saved: 0.2,
  },
  "moved back, then moved again before the chat's settings are read": {
    run: (w) => {
      w.load(GEMMA);
      moveBack(w);
      sendUnread(w);
      w.moveTemperature(0.5);
      w.open("A");
    },
    saved: 0.5,
  },
  "moved in the startup draft, then another page visited": {
    run: (w) => {
      w.load(GEMMA);
      w.state().setActiveThreadId("A" as never);
      w.moveTemperature(0.2);
      w.newChat();
      w.open("A");
    },
    saved: 0.2,
  },
  "moved back to where it was": {
    run: (w) => { w.load(GEMMA); moveBack(w); sendFirst(w); },
    saved: 1,
    edited: false,
  },
  "moved back, then moved there again before the chat's settings are read": {
    run: (w) => {
      w.load(GEMMA);
      moveBack(w);
      sendUnread(w);
      w.moveTemperature(0.5);
      w.moveTemperature(1);
      w.open("A");
    },
    saved: 1,
  },
  "moved back and sent while another model loads": {
    run: (w) => {
      w.load(GEMMA);
      moveBack(w);
      const end = startLoading(w, QWEN);
      sendFirst(w);
      end();
      assert.equal(w.state().params.temperature, 0.6);
    },
    saved: undefined,
  },
  "moved during a load that was stopped": {
    run: (w) => { w.load(GEMMA); const end = startLoading(w, QWEN); w.moveTemperature(0.2); end({ stopped: true }); sendFirst(w); },
    saved: undefined,
  },
  "moved back and sent with no model loaded": {
    run: (w) => {
      w.load(GEMMA);
      w.state().clearCheckpoint();
      moveBack(w);
      sendFirst(w);
      w.load(QWEN);
      assert.equal(w.state().params.temperature, 0.6);
    },
    saved: undefined,
  },
  "replaced by the next model's own value": {
    run: (w) => { rememberFor(w); w.moveTemperature(0.2); w.load(QWEN); sendFirst(w); },
    saved: undefined,
  },
  "replaced by a connected model's own value": {
    run: (w) => {
      rememberFor(w, CONNECTED);
      w.moveTemperature(0.2);
      w.state().setCheckpoint(CONNECTED as never);
      assert.equal(w.state().params.temperature, 0.8);
      sendFirst(w);
    },
    saved: undefined,
  },
  "sent during a load, then replaced by that model's own value": {
    run: (w) => { rememberFor(w); w.moveTemperature(0.2); const end = startLoading(w, QWEN); sendFirst(w); end(); },
    saved: undefined,
  },
  "replaced by the thinking switch": {
    run: (w) => {
      w.load(QWEN);
      w.moveTemperature(0.2);
      w.state().setActivePresetSource("builtin-default" as never, "temperature" as never);
      w.state().setParams({ ...w.state().params, temperature: 0.6 } as never);
      w.think(false);
      assert.notEqual(w.state().params.temperature, 0.6);
      sendFirst(w);
    },
    saved: undefined,
  },
  "left for another chat before sending": {
    run: (w) => { w.load(GEMMA); w.moveTemperature(0.2); w.open("B"); w.newChat(); sendFirst(w); },
    saved: undefined,
  },
  "then changed in another window": {
    run: (w) => {
      w.load(GEMMA);
      w.moveTemperature(0.2);
      const newValue = JSON.stringify({
        key: "inferenceParams", raw: JSON.stringify({ temperature: 0.9 }), checkpoint: GEMMA, at: Date.now() + 1000, by: "other",
      });
      localStorageFake.set(w.mod.CROSS_WINDOW_EDIT_KEY, newValue);
      fireWindowEvent("storage", { key: w.mod.CROSS_WINDOW_EDIT_KEY, newValue });
      assert.equal(w.state().params.temperature, 0.9);
      sendFirst(w);
    },
    saved: undefined,
  },
};
for (const [name, { run, saved, edited = saved === undefined ? undefined : true }] of Object.entries(DRAFTS)) {
  test(`a draft's temperature ${name}: the chat ${saved === undefined ? "follows the defaults" : "keeps it"}`, async (t) => {
    const w = await world(t);
    run(w);
    await w.drain();
    assert.equal(threadRows.rows.get("A")?.temperature, saved);
    assert.equal(threadRows.rows.get("A")?.temperatureEdited, edited);
    // B is the other chat one of the drafts opens.
    assert.equal(threadRows.rows.get("B")?.temperature, undefined);
    w.newChat();
    sendFirst(w, "C");
    await w.drain();
    assert.equal(threadRows.rows.get("C")?.temperature, undefined);
    assert.equal(threadRows.rows.get("C")?.temperatureEdited, undefined);
  });
}

for (const [when, start] of [
  ["while a model loads", (w: World) => { const end = startLoading(w, QWEN); w.moveTemperature(0.2); return end; }],
  ["with no model loaded", (w: World) => { w.state().clearCheckpoint(); w.moveTemperature(0.2); return () => w.load(QWEN); }],
] as const) {
  test(`the first request sent ${when} carries the draft's temperature`, async (t) => {
    const w = await world(t);
    w.load(GEMMA);
    rememberFor(w);
    const arrive = start(w);
    sendFirst(w);
    const atSend = w.mod.withChatOwnedSettings(w.state());
    arrive();
    const run = withRunThreadScopedSettings(w.state() as never, atSend as never) as unknown as State;
    assert.equal(w.mod.withLoadedModelOverrides(run, w.state()).params.temperature, 0.2);
  });
}

test("a slider moved back and one left moved are marked separately, and only a replaced one is dropped", async (t) => {
  const w = await world(t);
  w.load(GEMMA);
  const end = startLoading(w, QWEN);
  w.move("topK", 30);
  end({ stopped: true });
  moveBack(w);
  w.move("topP", 0.5);
  sendFirst(w);
  await w.drain();
  const { temperature, temperatureEdited, topP, topPEdited, topK } = threadRows.rows.get("A") as Record<string, unknown>;
  assert.deepEqual({ temperature, temperatureEdited, topP, topPEdited, topK },
    { temperature: 1, temperatureEdited: false, topP: 0.5, topPEdited: true, topK: undefined });
});

test("saving a draft's slider keeps the chat's permission level under Full access", async (t) => {
  const w = await world(t);
  w.load(GEMMA);
  w.state().setPermissionMode("ask" as never);
  w.state().setPermissionMode("full" as never);
  w.moveTemperature(0.2);
  sendFirst(w);
  await w.drain();
  assert.equal(threadRows.rows.get("A")?.temperature, 0.2);
  assert.equal(threadRows.rows.get("A")?.permissionMode, "ask");
});

test("a temporary chat keeps a slider moved before its first message", async (t) => {
  const w = await world(t);
  w.load(GEMMA);
  w.moveTemperature(0.2);
  w.state().setIncognito(true as never);
  w.state().setActiveThreadId("T" as never, { fromDraft: true } as never);
  w.mod.beginThreadScopedPairing("T");
  w.state().applyThreadScopedSettings("T" as never, null as never, { temporary: true } as never);
  await w.drain();
  w.state().setIncognito(false as never);
  w.newChat();
  w.moveTemperature(1.75);
  w.state().setActiveThreadId("T" as never);
  w.state().applyThreadScopedSettings("T" as never, w.mod.takeTemporaryChatSettings("T") as never, { temporary: true } as never);
  assert.equal(w.state().params.temperature, 0.2);
  assert.equal(threadRows.rows.has("T"), false);
});

for (const send of ["regular", "temporary"] as const) {
  test(`a slider moved while the draft is temporary stays with the temporary chat: ${send} chat sent`, async (t) => {
    const w = await world(t);
    w.load(GEMMA);
    w.moveTemperature(0.2);
    w.state().setIncognito(true as never);
    w.moveTemperature(0.5);
    if (send === "regular") {
      w.state().setIncognito(false as never);
      w.newChat();
      assert.equal(w.state().params.temperature, 0.2);
      sendFirst(w);
      await w.drain();
      assert.equal(threadRows.rows.get("A")?.temperature, 0.2);
      return;
    }
    sendUnread(w, "T");
    w.state().applyThreadScopedSettings(null as never, null as never);
    w.state().applyThreadScopedSettings("T" as never, w.mod.takeTemporaryChatSettings("T") as never, { temporary: true } as never);
    assert.equal(w.state().params.temperature, 0.5);
  });
}

test("a draft's Min P is kept when the loaded quant shows it instead of the value remembered for another quant", async (t) => {
  const w = await world(t);
  w.load(QWEN);
  w.state().setParams({ ...w.state().params, ...resolveQwenThinkingParams(QWEN, true, "IQ1_S") } as never);
  assert.equal(w.state().params.minP, 0.01);
  w.load(GEMMA);
  w.state().resetDraftChatSettings();
  w.move("minP", 0.05);
  w.state().setActivePresetSource("builtin-default" as never, "minP" as never);
  w.state().setParams({ ...w.state().params, minP: 0 } as never);
  w.load(QWEN);
  assert.equal(w.state().params.minP, 0);
  sendFirst(w);
  await w.drain();
  assert.equal(threadRows.rows.get("A")?.minP, 0);
});

test("a chat's saved slider wins over one moved while its settings could not be read", async (t) => {
  const w = await world(t);
  w.load(GEMMA);
  threadRows.rows.set("A", { topK: 42, topKEdited: true });
  w.state().setActiveThreadId("A" as never);
  w.move("topK", 30);
  w.open("A");
  await w.drain();
  assert.equal(w.state().params.topK, 42);
  assert.equal(threadRows.rows.get("A")?.topK, 42);
});

function pinPreset(w: World, name: string, values?: Record<string, number | string>) {
  w.state().setParams(
    { ...w.state().params, ...values } as never,
    { fromPreset: true, pinsSampling: true, minPChoiceEdited: !!values } as never,
  );
  w.state().setActivePreset(name as never);
  w.state().setActivePresetSource("custom" as never);
}

for (const startup of [true, false]) {
  test(`a preset picked in ${startup ? "the startup draft" : "New chat"} stays with the chat on return`, async (t) => {
    const w = await world(t);
    w.load(GEMMA);
    if (startup) w.state().setActiveThreadId("A" as never);
    else w.moveTemperature(0.3);
    const precise = { temperature: 0.15, topK: 12, topP: 0.5, minP: 0, presencePenalty: 0 };
    pinPreset(w, "Precise", precise);
    if (startup) {
      w.newChat();
      w.open("A");
    } else sendFirst(w);
    await w.drain();

    const saved = threadRows.rows.get("A") as Record<string, unknown>;
    for (const [key, value] of Object.entries(precise)) {
      assert.equal(saved[key], value, key);
      assert.equal(saved[`${key}Edited`], false, key);
    }
    w.newChat();
    pinPreset(w, "Creative", { temperature: 1.33, topK: 77, topP: 0.93, minP: 0.1, presencePenalty: 1 });
    sendFirst(w, "B");
    await w.drain();
    w.open("A");
    for (const [key, value] of Object.entries(precise)) assert.equal(w.state().params[key], value, key);
    w.load(LLAMA);
    assert.equal(w.state().params.temperature, 0.15);
  });
}

for (const [own, preset] of [["custom", "server-default"], ["server-default", "custom"]]) {
  test(`a loading model's own ${own} Min P mode wins over the draft preset's at the same number`, async (t) => {
    const w = await world(t);
    w.load(QWEN);
    w.state().setActivePresetSource("modified" as never, "minP" as never);
    w.state().setParams({ ...w.state().params, minP: 0, minPMode: own } as never, { minPChoiceEdited: true } as never);
    w.load(GEMMA);
    w.state().resetDraftChatSettings();
    pinPreset(w, "Precise", { minP: 0, minPMode: preset });
    const end = startLoading(w, QWEN);
    sendFirst(w);
    end();
    await w.drain();
    assert.equal(w.state().params.minPMode, own);
    assert.equal(threadRows.rows.get("A")?.minP, undefined);
  });
}

for (const minPMode of ["custom", "server-default"]) {
  test(`a draft's Min P left during a load keeps its ${minPMode} mode`, async (t) => {
    const w = await world(t);
    w.load(GEMMA);
    w.state().setActivePresetSource("modified" as never, "minP" as never);
    w.state().setParams({ ...w.state().params, minP: 0, minPMode } as never, { minPChoiceEdited: true } as never);
    const end = startLoading(w, LLAMA);
    sendFirst(w);
    w.newChat();
    end();
    await w.drain();
    assert.equal(threadRows.rows.get("A")?.minP, 0);
    assert.equal(threadRows.rows.get("A")?.minPMode, minPMode);
  });
}

test("saving the draft as a preset and editing one slider keeps the rest without marking them edited", async (t) => {
  const w = await world(t);
  w.load(GEMMA);
  w.moveTemperature(0.15);
  pinPreset(w, "Precise");
  w.move("topK", 19);
  sendFirst(w);
  await w.drain();
  const saved = threadRows.rows.get("A");
  assert.equal(saved?.topK, 19);
  assert.equal(saved?.topKEdited, true);
  assert.equal(saved?.temperature, 0.15);
  assert.equal(saved?.temperatureEdited, false);
});

test("a preset picked in an open chat is not kept by the next new chat", async (t) => {
  const w = await world(t);
  w.load(GEMMA);
  pinPreset(w, "Precise", { temperature: 0.15 });
  w.state().resetDraftChatSettings();
  w.open("A");
  pinPreset(w, "Precise", { temperature: 0.15 });
  w.newChat();
  sendFirst(w, "B");
  await w.drain();
  assert.equal(threadRows.rows.get("A")?.temperature, 0.15);
  assert.equal(threadRows.rows.get("B")?.temperature, undefined);
});

test("choosing Default or abandoning a draft releases its preset for the next send", async (t) => {
  const w = await world(t);
  w.load(GEMMA);
  pinPreset(w, "Precise", { temperature: 0.15 });
  w.state().setParams(
    applyPresetForProvider(w.state().params as never, BUILTIN_PRESETS[0], null) as never,
    { minPChoiceEdited: true, fromPreset: true } as never,
  );
  w.state().setActivePreset("Default" as never);
  w.state().setActivePresetSource("builtin-default" as never);
  sendFirst(w);
  await w.drain();
  assert.equal(threadRows.rows.get("A")?.temperature, undefined);
  w.newChat();
  pinPreset(w, "Precise", { temperature: 0.15 });
  w.state().resetDraftChatSettings();
  sendFirst(w, "B");
  await w.drain();
  assert.equal(threadRows.rows.get("B")?.temperature, undefined);
});

const PRESET_LOADS: Record<string, { run: (w: World, pick: () => void) => void; saved?: number | null; topK?: number }> = {
  "picked during a load and sent after it": {
    run: (w, pick) => { const end = startLoading(w, LLAMA); pick(); end(); sendFirst(w); },
  },
  "picked and sent during a load": {
    run: (w, pick) => { const end = startLoading(w, LLAMA); pick(); sendFirst(w); end(); },
  },
  "picked, then sent during a load that is stopped": {
    run: (w, pick) => { pick(); const end = startLoading(w, LLAMA); sendFirst(w); end({ stopped: true }); },
  },
  "picked, then sent during a load and left before it ends": {
    run: (w, pick) => { pick(); const end = startLoading(w, LLAMA); sendFirst(w); w.newChat(); end(); },
  },
  "picked and sent with no model loaded": {
    run: (w, pick) => { w.state().clearCheckpoint(); pick(); sendFirst(w); w.load(LLAMA); },
  },
  "changed by one slider, then sent with no model loaded": {
    run: (w, pick) => { w.state().clearCheckpoint(); pick(); w.move("topK", 19); sendFirst(w); w.load(LLAMA); },
    topK: 19,
  },
  "replaced by the loading model's own value": {
    run: (w, pick) => { rememberFor(w); pick(); const end = startLoading(w, QWEN); sendFirst(w); end(); },
    saved: null,
  },
};
const PRESET_SAMPLING = { temperature: 0.15, topP: 0.5, topK: 12, minP: 0.05, presencePenalty: 0.4 };
for (const [name, { run, saved = 0.15, topK }] of Object.entries(PRESET_LOADS)) {
  test(`a preset ${name}: the chat ${saved === null ? "follows the model" : "keeps it"}`, async (t) => {
    const w = await world(t);
    w.load(GEMMA);
    run(w, () => pinPreset(w, "Precise", { ...PRESET_SAMPLING, minPMode: "server-default" }));
    await w.drain();
    const row = threadRows.rows.get("A") as Record<string, unknown>;
    const kept = { ...PRESET_SAMPLING, ...(topK && { topK }) };
    for (const [key, value] of Object.entries(kept)) {
      assert.equal(row[key], saved === null ? undefined : value, key);
      assert.equal(row[`${key}Edited`], saved === null ? undefined : key === "topK" && !!topK, key);
    }
    w.open("A");
    assert.equal(w.state().params.temperature, saved ?? 0.8);
    if (saved !== null) assert.equal(w.state().params.minPMode, "server-default");
  });
}

test("abandoning a draft or choosing a preset leaves no slider edit for the next send", async (t) => {
  const w = await world(t);
  w.load(GEMMA);
  w.moveTemperature(0.2);
  w.state().resetDraftChatSettings();
  w.move("topK", 30);
  w.state().setActiveThreadId("A" as never, { fromDraft: true } as never);
  w.open("A");
  await w.drain();
  assert.equal(threadRows.rows.get("A")?.temperature, undefined);
  assert.equal(threadRows.rows.get("A")?.topK, 30);

  w.newChat();
  w.moveTemperature(0.3);
  w.state().setParams({ ...w.state().params, temperature: 0.5 } as never, { fromPreset: true } as never);
  w.state().setActivePresetSource("custom" as never);
  w.state().setActiveThreadId("B" as never, { fromDraft: true } as never);
  w.open("B");
  await w.drain();
  assert.equal(threadRows.rows.get("B")?.temperature, undefined);
  assert.equal(threadRows.rows.get("B")?.temperatureEdited, undefined);
});

test("the Qwen thinking switch keeps a temperature set in the open chat", async (t) => {
  const w = await world(t);
  w.open("A");
  w.load(QWEN);
  await w.drain();
  w.moveTemperature(0.2);
  await w.drain();
  w.think(false);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.2);
  assert.equal(w.state().params.topP, 0.8);

  w.open("B");
  await w.drain();
  w.think(false);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.7);
});

test("the Qwen thinking switch still moves sliders the open chat never edited", async (t) => {
  const w = await world(t);
  w.open("A");
  w.load(QWEN);
  await w.drain();
  w.moveTemperature(0.2);
  await w.drain();
  w.think(false);
  await w.drain();
  assert.equal(w.state().params.topP, 0.8);
  w.think(true);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.2);
  assert.equal(w.state().params.topP, 0.95);
});

test("the Qwen thinking switch keeps a chat's temperature that matches the other mode", async (t) => {
  const w = await world(t);
  w.open("A");
  w.load(QWEN);
  await w.drain();
  w.moveTemperature(0.7);
  await w.drain();
  w.think(false);
  await w.drain();
  w.think(true);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.7);
  assert.equal(w.state().params.topP, 0.95);
});

test("a chat's temperature that matches the other mode survives a reload", async (t) => {
  await t.test("before the reload", async (st) => {
    const before = await world(st);
    before.open("A");
    before.load(QWEN);
    await before.drain();
    before.moveTemperature(0.7);
    await before.drain();
  });

  const w = await world(t, { reload: true });
  w.open("A");
  w.load(QWEN);
  await w.drain();
  w.think(false);
  await w.drain();
  w.think(true);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.7);
  assert.equal(w.state().params.topP, 0.95);
});

test("a saved chat keeps an explicit temperature in a fresh browser", async (t) => {
  await t.test("save the explicit value", async (st) => {
    const before = await world(st);
    before.open("A");
    before.load(QWEN);
    await before.drain();
    before.moveTemperature(0.7);
    await before.drain();
  });

  localStorageFake.delete("unsloth_chat_edited_sampling_keys");
  const w = await world(t, { reload: true });
  w.open("A");
  w.load(QWEN);
  await w.drain();
  w.think(false);
  await w.drain();
  w.think(true);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.7);
});

test("Think waits for the saved slider edits in a fresh browser", async (t) => {
  await t.test("save an edit in the first browser", async (st) => {
    const before = await world(st);
    before.open("A");
    before.load(QWEN);
    await before.drain();
    before.moveTemperature(0.2);
    await before.drain();
  });

  localStorageFake.delete("unsloth_chat_edited_sampling_keys");
  const w = await world(t, { reload: true });
  w.load(QWEN);
  w.state().setActiveThreadId("A" as never);
  w.mod.beginThreadScopedPairing("A");
  w.think(false, () => w.state().setReasoningEnabled(false as never));
  w.open("A");
  await w.drain();
  assert.equal(w.state().params.temperature, 0.2);
  assert.equal(w.state().params.topP, 0.8);
  assert.equal(threadRows.rows.get("A")?.temperature, 0.2);
  assert.equal(threadRows.rows.get("A")?.reasoningEnabled, false);
});

test("closing before pairing keeps the saved Think mode and its sampling together", async (t) => {
  const threadId = "think-on-close";
  await t.test("save the thinking defaults", async (st) => {
    const before = await world(st);
    before.open(threadId);
    before.load(QWEN);
    before.think(false);
    await before.drain();
    before.state().setReasoningEnabled(true as never);
    before.think(true);
    await before.drain();
    assert.equal(threadRows.rows.get(threadId)?.reasoningEnabled, true);
    assert.equal(threadRows.rows.get(threadId)?.temperature, 1.0);
    assert.equal(threadRows.rows.get(threadId)?.topP, 0.95);
  });

  const w = await world(t, { reload: true });
  w.load(QWEN);
  w.state().setActiveThreadId(threadId as never);
  w.mod.beginThreadScopedPairing(threadId);
  w.think(false, () => w.state().setReasoningEnabled(false as never));
  assert.ok(fireWindowEvent("pagehide", {}) > 0);
  await w.drain();

  const replay = JSON.parse(localStorageFake.get("unsloth_chat_thread_settings_replay") ?? "{}");
  assert.equal(replay[threadId]?.settingsPatch?.reasoningEnabled, undefined);
});

test("after a reload the Qwen thinking switch still moves the values it wrote", async (t) => {
  await t.test("before the reload", async (st) => {
    const before = await world(st);
    before.open("A");
    before.load(QWEN);
    await before.drain();
    before.moveTemperature(0.2);
    await before.drain();
    before.think(false);
    await before.drain();
  });

  const w = await world(t, { reload: true });
  w.open("A");
  w.load(QWEN);
  await w.drain();
  assert.equal(w.state().params.topP, 0.8);
  w.think(true);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.2);
  assert.equal(w.state().params.topP, 0.95);
});

test("choosing Default in a chat ends its earlier slider edits", async (t) => {
  const w = await world(t);
  w.open("A");
  w.load(QWEN);
  await w.drain();
  w.moveTemperature(0.2);
  await w.drain();
  w.state().setActivePresetSource("builtin-default" as never);
  w.think(false);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.7);
  w.move("topK", 30);
  await w.drain();
  w.think(true);
  await w.drain();
  assert.equal(w.state().params.temperature, 1.0);
  assert.equal(w.state().params.topK, 30);
});

test("Think can update untouched sliders after choosing Default and editing Temperature", async (t) => {
  const w = await world(t);
  w.open("A");
  w.load(QWEN);
  await w.drain();
  w.state().setParams(
    applyPresetForProvider(w.state().params as never, BUILTIN_PRESETS[0], null) as never,
    { minPChoiceEdited: true, fromPreset: true } as never,
  );
  w.state().setActivePresetSource("builtin-default" as never);
  w.moveTemperature(0.2);
  await w.drain();

  w.think(false);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.2);
  assert.equal(w.state().params.minP, 0);
  assert.equal(w.state().params.presencePenalty, 1.5);
});

test("Reset in a chat lets the Qwen thinking switch move the sliders again", async (t) => {
  const w = await world(t);
  w.open("A");
  w.load(QWEN);
  await w.drain();
  w.moveTemperature(0.2);
  await w.drain();
  const recommended = { temperature: 0.6, topP: 0.95, topK: 20, minP: 0 };
  w.state().setParams({ ...w.state().params, ...recommended } as never);
  w.state().releasePresetEditedKeys(Object.keys(recommended) as never);
  await w.drain();
  w.think(false);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.7);
});

test("two tabs keep each other's chat edit markers", async (t) => {
  const one = await world(t);
  const two = await world(t, { reload: true, tick: one.tick });
  one.open("A");
  one.load(QWEN);
  await one.drain();
  two.open("B");
  two.load(QWEN);
  await two.drain();
  two.think(false);
  await two.drain();
  one.moveTemperature(0.7);
  await one.drain();
  two.move("topK", 30);
  await two.drain();
  assert.deepEqual(JSON.parse(localStorageFake.get("unsloth_chat_edited_sampling_keys") ?? "{}"), {
    A: ["temperature"],
    B: ["topK"],
  });
});

test("a forked chat keeps the source chat's edits from the Qwen thinking switch", async (t) => {
  const w = await world(t);
  w.open("A");
  w.load(QWEN);
  await w.drain();
  w.moveTemperature(0.7);
  await w.drain();
  threadRows.rows.set("F", { ...threadRows.rows.get("A") });
  copyChatEditedSamplingKeys("A", "F");
  assert.match(
    readFileSync(new URL("../src/features/chat/api/chat-api.ts", import.meta.url), "utf8"),
    /copyChatEditedSamplingKeys\(threadId, args\.newThreadId\);\s*notifyChatHistoryUpdated/,
  );

  w.open("F");
  await w.drain();
  w.think(false);
  await w.drain();
  w.think(true);
  await w.drain();
  assert.equal(w.state().params.temperature, 0.7);
  assert.equal(w.state().params.topP, 0.95);
});

test("the Qwen thinking switch keeps a chat's edit while that chat's settings are loading", async (t) => {
  const w = await world(t);
  w.open("A");
  w.load(QWEN);
  await w.drain();
  w.moveTemperature(0.2);
  await w.drain();
  w.newChat();
  await w.drain();

  w.state().setActiveThreadId("A" as never);
  w.mod.beginThreadScopedPairing("A");
  w.think(false);
  w.state().applyThreadScopedSettings(
    "A" as never,
    sanitizeThreadScopedSettings(threadRows.rows.get("A") ?? {}) as never,
  );
  await w.drain();
  assert.equal(w.state().params.temperature, 0.2);
  assert.equal(threadRows.rows.get("A")?.temperature, 0.2);
});

test("the Qwen thinking switch moves an older chat's previous default temperature", async (t) => {
  const row = { temperature: 0.6, topP: 0.95, topK: 20, minP: 0, presencePenalty: 1.5 };
  await t.test("saved without a marker", async (st) => {
    const w = await world(st);
    threadRows.rows.set("A", { ...row });
    w.open("A");
    w.load(QWEN);
    await w.drain();
    w.state().setActivePresetSource("modified" as never);
    w.think(false);
    await w.drain();
    assert.equal(w.state().params.temperature, 0.7);
    w.think(true);
    await w.drain();
    assert.equal(w.state().params.temperature, 1.0);
  });

  await t.test("marked as the user's own", async (st) => {
    const w = await world(st);
    threadRows.rows.set("A", { ...row, temperatureEdited: true });
    w.open("A");
    w.load(QWEN);
    await w.drain();
    w.state().setActivePresetSource("modified" as never);
    w.think(false);
    await w.drain();
    assert.equal(w.state().params.temperature, 0.6);
  });
});
