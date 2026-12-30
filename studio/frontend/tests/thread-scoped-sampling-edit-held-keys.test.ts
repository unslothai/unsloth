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
const { sanitizeThreadScopedSettings } = await import(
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
    w.state().adoptDefaultThreadRun("A" as never);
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

test("only unreleased slider edits from this draft and model become chat edits", async (t) => {
  const w = await world(t);
  w.load(GEMMA);
  w.moveTemperature(0.2);
  w.load(QWEN);
  w.move("topK", 30);
  w.state().releasePresetEditedKeys(["topK"] as never);
  w.move("topP", 0.5);
  w.state().setActiveThreadId("A" as never, { fromDraft: true, draftMaterialized: true } as never);
  w.open("A");
  await w.drain();
  const saved = threadRows.rows.get("A");
  assert.equal(saved?.temperature, undefined);
  assert.equal(saved?.topK, undefined);
  assert.equal(saved?.topP, 0.5);
  assert.equal(saved?.topPEdited, true);
});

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
