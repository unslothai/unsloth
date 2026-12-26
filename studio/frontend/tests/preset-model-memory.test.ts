// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Picking a preset is not a per-model edit (issue 14068): switching to Default must not fall back
// to fixed sampling for every model or revive a custom preset's values on the next load.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import { mockElapsedTime } from "./helpers/mock-timer-drain.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { settingsHttp, deepMerge } = await import(
  "./helpers/store-stubs/settings-http.ts"
);
const {
  awaitStartedThreadScopedSettingsWrites,
  beginThreadScopedPairing,
  clearInheritedSystemPrompt,
  inheritedSystemPrompt,
  threadScopedDefault,
  useChatRuntimeStore,
} = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
const {
  BUILTIN_PRESETS,
  applyPresetForProvider,
  getPresetSource,
  mergeBackendRecommendedInference,
} = await import("../src/features/chat/presets/preset-policy.ts");
const { DEFAULT_INFERENCE_PARAMS } = await import(
  "../src/features/chat/types/runtime.ts"
);
const { REMEMBERED_MAX_TOKENS_MAX } = await import("../src/features/chat/lib/per-model-params.ts");

type Preset = (typeof BUILTIN_PRESETS)[number];

const GEMMA = "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive";
const QWEN = "unsloth/Qwen3.6-35B-A3B-GGUF";
const CONTEXT = 131072;
/** What the backend recommends for every model here. */
const RECOMMENDED = { temperature: 1, top_p: 0.9, top_k: 64 };
const DEFAULT = BUILTIN_PRESETS[0];
const CUSTOM: Preset = {
  name: "Pirate",
  params: {
    ...DEFAULT_INFERENCE_PARAMS,
    temperature: 0.3,
    topP: 0.7,
    topK: 10,
    systemPrompt: "Talk like a pirate.",
  },
};

/** A model load, or a status poll when the checkpoint is already the one loaded. */
function loadOrPoll(modelId: string): void {
  const store = useChatRuntimeStore.getState();
  store.setParams(
    mergeBackendRecommendedInference({
      current: store.params,
      response: { inference: RECOMMENDED, is_gguf: true, context_length: CONTEXT },
      modelId,
      presetSource: store.activePresetSource,
      presetEditedKeys: store.presetEditedKeys,
      loadedContextLength: CONTEXT,
    }),
    { fromModelDefaults: true, maxTokensCap: CONTEXT },
  );
}

/** chat-settings-sheet's applyPreset. */
function pickPreset(preset: Preset): void {
  const store = useChatRuntimeStore.getState();
  store.setParams(applyPresetForProvider(store.params, preset, null), {
    minPChoiceEdited: true,
    fromPreset: true,
    pinsSampling: getPresetSource(preset.name) === "custom",
  });
  store.setActivePreset(preset.name);
  store.setActivePresetSource(getPresetSource(preset.name));
}

/** chat-settings-sheet's savePresetWithName: the screen as it is becomes the custom preset. */
function savePreset(name: string): void {
  const store = useChatRuntimeStore.getState();
  store.setParams(store.params, { fromPreset: true });
  store.setActivePreset(name);
  store.setActivePresetSource("custom");
}

function sampling() {
  const { temperature, topP, topK, systemPrompt } =
    useChatRuntimeStore.getState().params;
  return { temperature, topP, topK, systemPrompt };
}

const AUTOMATIC = { temperature: 1, topP: 0.9, topK: 64, systemPrompt: "" };

// A chat's settings are written through an import, which no timer covers.
const elapse = mockElapsedTime(awaitStartedThreadScopedSettingsWrites);
const settled = () => elapse(600);

test.before(async () => {
  settingsHttp.settings = {};
  await useChatRuntimeStore.getState().hydratePersistedSettings();
  assert.equal(useChatRuntimeStore.getState().settingsHydrated, true);
  assert.equal(useChatRuntimeStore.getState().rememberParamsPerModel, true);
});

test.beforeEach(() => {
  useChatRuntimeStore.getState().clearCheckpoint();
  useChatRuntimeStore.setState({ paramsByModel: {} });
  pickPreset(DEFAULT);
});

const NOT_PRESET_OWNED = ["checkpoint", "maxSeqLength", "trustRemoteCode", "fastMode"];
const PRESET_OWNED = new Set(
  Object.keys(DEFAULT.params).filter((key) => !NOT_PRESET_OWNED.includes(key)),
);

function presetOwnedKeys(entry: Record<string, unknown> | undefined): string[] {
  return Object.keys(entry ?? {}).filter((key) => PRESET_OWNED.has(key));
}

/** What the server holds after every write so far, through the backend's merge. */
function stored(): Record<string, unknown> {
  return settingsHttp.puts.reduce(
    (settings, put) => deepMerge(settings, put),
    settingsHttp.settings,
  );
}

test("picking Default with a model loaded goes back to that model's recommendation", async () => {
  loadOrPoll(GEMMA);
  const store = useChatRuntimeStore.getState();
  store.setActivePresetSource("modified", "temperature");
  store.setParams({ ...store.params, temperature: 0.2 });
  await settled();
  assert.equal(
    (stored().inferenceParamsByModel as Record<string, { temperature?: number }>)[GEMMA]
      ?.temperature,
    0.2,
    "a slider edit is stored for the model",
  );
  pickPreset(CUSTOM);
  pickPreset(DEFAULT);
  loadOrPoll(GEMMA);
  assert.deepEqual(
    sampling(),
    AUTOMATIC,
    "Default's fixed sampling is not filed as the model's own",
  );
  await settled();
  const byModel = stored().inferenceParamsByModel as Record<string, Record<string, unknown>>;
  assert.deepEqual(
    presetOwnedKeys(byModel[GEMMA]),
    [],
    "no sampling is left for the next launch",
  );
  assert.equal(stored().forgetInferenceParamsByModel, undefined);
});

test("a custom preset does not come back after ejecting and picking Default", () => {
  loadOrPoll(GEMMA);
  pickPreset(CUSTOM);
  loadOrPoll(GEMMA);
  assert.deepEqual(sampling(), {
    temperature: 0.3,
    topP: 0.7,
    topK: 10,
    systemPrompt: "Talk like a pirate.",
  });
  useChatRuntimeStore.getState().clearCheckpoint();
  pickPreset(DEFAULT);
  loadOrPoll(GEMMA);
  assert.deepEqual(sampling(), AUTOMATIC);
});

test("a model first loaded under a custom preset does not keep it", () => {
  pickPreset(CUSTOM);
  loadOrPoll(QWEN);
  assert.equal(sampling().systemPrompt, "Talk like a pirate.");
  useChatRuntimeStore.getState().clearCheckpoint();
  pickPreset(DEFAULT);
  loadOrPoll(GEMMA);
  assert.deepEqual(sampling(), AUTOMATIC);
  loadOrPoll(QWEN);
  assert.deepEqual(sampling(), AUTOMATIC);
});

test("ejecting right after picking Default does not file its fixed sampling", () => {
  loadOrPoll(GEMMA);
  pickPreset(DEFAULT);
  assert.equal(sampling().temperature, DEFAULT_INFERENCE_PARAMS.temperature);
  useChatRuntimeStore.getState().clearCheckpoint();
  loadOrPoll(GEMMA);
  assert.deepEqual(sampling(), AUTOMATIC);
});

// Edits and picks share one debounced write, so the forget has to order against the edits queued
// beside it.
test("a pick and a slider edit in one write window land in the order they were made", async () => {
  loadOrPoll(GEMMA);
  const store = useChatRuntimeStore.getState();
  store.setActivePresetSource("modified");
  store.setParams({ ...store.params, temperature: 0.2, systemPrompt: "Old" });
  pickPreset(DEFAULT);
  await settled();
  const byModel = () =>
    stored().inferenceParamsByModel as Record<string, Record<string, unknown>>;
  assert.deepEqual(
    presetOwnedKeys(byModel()[GEMMA]),
    [],
    "an edit queued before the pick is forgotten",
  );

  loadOrPoll(GEMMA);
  pickPreset(CUSTOM);
  const live = useChatRuntimeStore.getState();
  live.setActivePresetSource("modified");
  live.setParams({ ...live.params, topK: 5 });
  await settled();
  assert.deepEqual(
    presetOwnedKeys(byModel()[GEMMA]),
    ["topK"],
    "an edit after the pick starts a fresh entry, without the preset or the older one",
  );
  assert.equal(byModel()[GEMMA].topK, 5);
});

// Presets do not set these, so a pick keeps them for the model.
test("a preset pick keeps the model's remembered Fast mode", async () => {
  loadOrPoll(GEMMA);
  const store = useChatRuntimeStore.getState();
  store.setActivePresetSource("modified");
  store.setParams({ ...store.params, fastMode: true, temperature: 0.2 });
  pickPreset(CUSTOM);
  await settled();
  const local = useChatRuntimeStore.getState().paramsByModel[GEMMA];
  assert.equal(local?.fastMode, true);
  assert.deepEqual(presetOwnedKeys(local), []);
  const byModel = stored().inferenceParamsByModel as Record<string, Record<string, unknown>>;
  assert.equal(byModel[GEMMA].fastMode, true);
  assert.deepEqual(presetOwnedKeys(byModel[GEMMA]), []);
});

// The edit is filed as itself, not as a snapshot carrying the preset's sampling and prompt.
test("an edit after a preset pick does not file the preset for the model", () => {
  loadOrPoll(GEMMA);
  pickPreset(CUSTOM);
  const store = useChatRuntimeStore.getState();
  store.setActivePresetSource("modified");
  store.setParams({ ...store.params, topK: 5 });
  store.setParams({ ...useChatRuntimeStore.getState().params, fastMode: true });
  useChatRuntimeStore.getState().clearCheckpoint();
  pickPreset(DEFAULT);
  loadOrPoll(GEMMA);
  assert.deepEqual(sampling(), { ...AUTOMATIC, topK: 5 });
  assert.equal(useChatRuntimeStore.getState().params.fastMode, true);
});

const SWITCHES = {
  cloud: ["external::demo::model-a", "external::demo::model-b", (id: string) =>
    useChatRuntimeStore.getState().setCheckpoint(id, null)],
  local: [GEMMA, QWEN, loadOrPoll],
} as const;

for (const [path, [a, b, switchTo]] of Object.entries(SWITCHES)) {
  test(`a ${path} switch replays the destination's edits over the selected preset`, () => {
    const live = useChatRuntimeStore.getState;
    const bEdits = {
      temperature: 0.8, topP: 0.5, topK: 5, minP: 0.2, minPMode: "custom" as const,
      repetitionPenalty: 1.3, presencePenalty: 0.7, maxTokens: 777, systemPrompt: "Be brief.",
      systemVariables: "{\"tone\": \"dry\"}", seed: 42,
    };
    const keys = Object.keys(bEdits) as (keyof typeof bEdits)[];
    const shown = () => Object.fromEntries(keys.map((key) => [key, live().params[key]]));
    useChatRuntimeStore.setState({ paramsByModel: { [a]: { temperature: 0.2 }, [b]: bEdits } });
    live().setCustomPresets([CUSTOM]);
    switchTo(a);
    assert.equal(live().params.temperature, 0.2);
    pickPreset(CUSTOM);
    const onA = shown();
    assert.equal(onA.temperature, CUSTOM.params.temperature);

    switchTo(b);
    assert.deepEqual(shown(), bEdits);
    switchTo(a);
    assert.equal(live().activePreset, CUSTOM.name);
    assert.deepEqual(shown(), onA);
    assert.deepEqual(presetOwnedKeys(live().paramsByModel[a]), []);

    live().setActiveThreadId("pinned-chat");
    try {
      live().applyThreadScopedSettings("pinned-chat", { temperature: 0.4 });
      switchTo(b);
      assert.equal(live().params.temperature, 0.4);
      switchTo(a);
      assert.equal(live().params.temperature, 0.4);
    } finally {
      live().setActiveThreadId(null);
      live().applyThreadScopedSettings(null, null);
    }
    switchTo(b);
    assert.deepEqual(shown(), bEdits);
    switchTo(a);
    assert.deepEqual(shown(), onA);

    // An edit filed since the pick replays over the preset; the other keys still come from it.
    useChatRuntimeStore.setState({ paramsByModel: { ...live().paramsByModel, [a]: { topK: 3 } } });
    switchTo(b);
    switchTo(a);
    assert.deepEqual(shown(), { ...onA, topK: 3 });
  });

  test(`a preset picked in a chat stays out of a ${path} switch outside it`, async () => {
    const live = useChatRuntimeStore.getState;
    live().setCustomPresets([CUSTOM]);
    switchTo(a);
    const outside = sampling();
    live().setActiveThreadId("pinned-chat");
    live().applyThreadScopedSettings("pinned-chat", {});
    pickPreset(CUSTOM);
    live().setActiveThreadId(null);
    live().applyThreadScopedSettings(null, null);
    await settled();
    settingsHttp.puts.length = 0;
    switchTo(b);
    switchTo(a);
    assert.deepEqual(sampling(), outside);
    await settled();
    const defaults = Object.assign({}, ...settingsHttp.puts.map((put) => put.inferenceParams));
    assert.deepEqual([defaults.temperature, defaults.systemPrompt], [undefined, undefined]);
  });
}

test("a model remembered at Max keeps the on-screen budget under a custom preset", () => {
  const live = useChatRuntimeStore.getState;
  const [a, b] = ["external::demo::model-a", "external::demo::model-b"];
  live().setCustomPresets([CUSTOM]);
  live().setCheckpoint(a, null);
  pickPreset(CUSTOM);
  useChatRuntimeStore.setState({
    params: { ...live().params, maxTokens: 32768 },
    paramsByModel: { [b]: { maxTokens: REMEMBERED_MAX_TOKENS_MAX } },
  });
  live().setCheckpoint(b, null);
  assert.equal(live().params.maxTokens, 32768);
});

// chat-adapter's background autoload, which puts the visible model's params back afterwards.
test("a background load under a custom preset leaves the installation defaults alone", async () => {
  const live = useChatRuntimeStore.getState;
  const visible = "external::demo::model-x";
  live().setCustomPresets([CUSTOM]);
  live().setCheckpoint("external::demo::model-y", null);
  pickPreset(CUSTOM);
  useChatRuntimeStore.setState({ paramsByModel: { [visible]: { temperature: 0.8, topK: 5 } } });
  live().setCheckpoint(visible, null);
  await settled();
  const shown = { ...live().params };
  settingsHttp.puts.length = 0;
  live().setCheckpoint(GEMMA, undefined, { trackQueuedSettings: false });
  live().setParams(live().params, {
    persist: false, trackQueuedSettings: false, fromModelDefaults: true, maxTokensCap: CONTEXT,
  });
  live().setCheckpoint(visible, undefined, { trackQueuedSettings: false, persist: false });
  useChatRuntimeStore.setState({ params: shown });
  await settled();
  assert.deepEqual(settingsHttp.puts.filter((put) => put.inferenceParams), []);
});

// The memory itself still works: a slider moved on a model is that model's and outlasts a switch.
test("a slider edit is still remembered per model over its recommendation", () => {
  loadOrPoll(GEMMA);
  const store = useChatRuntimeStore.getState();
  store.setActivePresetSource("modified", "temperature");
  store.setParams({ ...store.params, temperature: 0.2 });
  loadOrPoll(QWEN);
  assert.equal(sampling().temperature, 0.2, "an unremembered model keeps what is on screen");
  useChatRuntimeStore.getState().setParams({
    ...useChatRuntimeStore.getState().params,
    temperature: 0.5,
  });
  loadOrPoll(GEMMA);
  assert.equal(sampling().temperature, 0.2);
  loadOrPoll(QWEN);
  assert.equal(sampling().temperature, 0.5);
});

// The model was not on screen when the preset was picked, so the pick could not mark it.
test("a model first loaded under a custom preset files later edits as themselves", () => {
  pickPreset(CUSTOM);
  loadOrPoll(QWEN);
  const store = useChatRuntimeStore.getState();
  store.setParams({ ...store.params, fastMode: true });
  useChatRuntimeStore.getState().setActivePresetSource("modified");
  useChatRuntimeStore.getState().setParams({ ...useChatRuntimeStore.getState().params, topK: 5 });
  assert.deepEqual(presetOwnedKeys(useChatRuntimeStore.getState().paramsByModel[QWEN]), ["topK"]);
  useChatRuntimeStore.getState().clearCheckpoint();
  pickPreset(DEFAULT);
  loadOrPoll(QWEN);
  assert.deepEqual(sampling(), { ...AUTOMATIC, topK: 5 });
});

// Another tab may have set a key the pick does not own, so the pick names keys, not the row.
test("a preset pick asks the server to drop only the preset's keys", async () => {
  loadOrPoll(GEMMA);
  settingsHttp.puts.length = 0;
  pickPreset(DEFAULT);
  await settled();
  const forget = settingsHttp.puts.find((put) => put.forgetInferenceParamsByModel)
    ?.forgetInferenceParamsByModel as Record<string, string[]>;
  assert.deepEqual(new Set(forget[GEMMA]), PRESET_OWNED);
});

// An edit made while nothing was loaded is the user's, so reloading under it ends the preset mark.
test("a model reloaded under the user's own edits is remembered whole again", () => {
  loadOrPoll(GEMMA);
  pickPreset(DEFAULT);
  useChatRuntimeStore.getState().clearCheckpoint();
  const store = useChatRuntimeStore.getState();
  store.setActivePresetSource("modified", "temperature");
  store.setParams({ ...store.params, temperature: 0.4 });
  loadOrPoll(GEMMA);
  const loaded = useChatRuntimeStore.getState();
  loaded.setParams({ ...loaded.params, topK: 7 });
  const entry = useChatRuntimeStore.getState().paramsByModel[GEMMA];
  assert.equal(entry?.topK, 7);
  assert.equal(entry?.temperature, 0.4, "the whole snapshot, not just the moved key");
});

// A status poll for the model already on screen replaces none of the preset's values.
test("a same-model status poll keeps later edits filed as themselves", () => {
  loadOrPoll(GEMMA);
  pickPreset(CUSTOM);
  const store = useChatRuntimeStore.getState();
  store.setActivePresetSource("modified");
  store.setParams({ ...store.params, topK: 5 });
  loadOrPoll(GEMMA);
  useChatRuntimeStore.getState().setParams({ ...useChatRuntimeStore.getState().params, topP: 0.5 });
  assert.deepEqual(
    presetOwnedKeys(useChatRuntimeStore.getState().paramsByModel[GEMMA]).sort(),
    ["topK", "topP"],
  );
});

// The model's row is forgotten, so a preset value that already matched the screen must still reach
// the defaults the model falls back to after a restart.
test("a preset pick writes the whole preset to the installation defaults", async () => {
  loadOrPoll(GEMMA);
  pickPreset(CUSTOM);
  await settled();
  settingsHttp.puts.length = 0;
  pickPreset(CUSTOM);
  await settled();
  const written = Object.assign(
    {},
    ...settingsHttp.puts.map((put) => (put.inferenceParams ?? {}) as Record<string, unknown>),
  );
  assert.equal(written.temperature, 0.3);
  assert.equal(written.topK, 10);
  assert.equal(written.systemPrompt, "Talk like a pirate.");
});

test("a preset saved from hand edits does not come back after ejecting and picking Default", async () => {
  loadOrPoll(GEMMA);
  const store = useChatRuntimeStore.getState();
  store.setActivePresetSource("modified");
  store.setParams({
    ...store.params,
    temperature: 0.3,
    topP: 0.7,
    topK: 10,
    systemPrompt: "Talk like a pirate.",
  });
  savePreset("Pirate");
  useChatRuntimeStore.getState().clearCheckpoint();
  pickPreset(DEFAULT);
  loadOrPoll(GEMMA);
  assert.deepEqual(sampling(), AUTOMATIC);
  await settled();
  const byModel = stored().inferenceParamsByModel as Record<string, Record<string, unknown>>;
  assert.deepEqual(presetOwnedKeys(byModel[GEMMA]), [], "nothing comes back on the next launch");
});

// Source-level (the sheet needs a DOM); savePreset above stands in for this call.
test("saving a preset hands the loaded model's sampling to it, as a pick does", () => {
  const save = readSrc("features/chat/chat-settings-sheet.tsx").match(
    /function savePresetWithName\([^)]*\) \{[\s\S]*?\n {2}\}\n/,
  )?.[0];
  assert.ok(save, "savePresetWithName");
  assert.match(save, /const live = useChatRuntimeStore\.getState\(\)\.params;/);
  assert.match(save, /params: toPresetParams\(saved\),/);
  assert.match(save, /setParams\(saved, \{ fromPreset: true, pinsSampling: true \}\);/);
  assert.doesNotMatch(save, /paramsWithCommittedSeed/);
});

// Last: the open chat's pairing stays for the rest of the module.
// With a saved chat open the preset's sampling belongs to that chat, so the model's own stays.
test("a preset picked inside a chat leaves the model's remembered sampling alone", () => {
  loadOrPoll(GEMMA);
  const store = useChatRuntimeStore.getState();
  store.setActivePresetSource("modified", "temperature");
  store.setParams({ ...store.params, temperature: 0.2 });
  store.setActiveThreadId("chat-1" as never);
  beginThreadScopedPairing("chat-1");
  pickPreset(CUSTOM);
  assert.equal(useChatRuntimeStore.getState().paramsByModel[GEMMA]?.temperature, 0.2);
  // The chat kept the sampling, so the model is not marked: a later edit it owns files whole.
  useChatRuntimeStore.setState({ paramsByModel: {} });
  const inChat = useChatRuntimeStore.getState();
  const fastMode = !inChat.params.fastMode;
  inChat.setParams({ ...inChat.params, fastMode });
  const entry = useChatRuntimeStore.getState().paramsByModel[GEMMA] ?? {};
  assert.equal(entry.fastMode, fastMode);
  assert.ok("maxTokens" in entry, "a whole snapshot, not only the moved key");
});

test("explicit model sampling saved from a paired chat reaches New chat", () => {
  loadOrPoll(GEMMA);
  const store = useChatRuntimeStore.getState;
  store().setActiveThreadId("edited-thread");
  store().applyThreadScopedSettings("edited-thread", {});
  store().setActivePresetSource("modified", "temperature");
  store().setParams({ ...store().params, temperature: 0.23, topP: 0.62 });
  store().setRememberedParamsForModel(GEMMA, { temperature: 0.23, topP: 0.62 });

  store().setActiveThreadId("new-thread");
  store().applyThreadScopedSettings(null, null);
  assert.equal(store().params.temperature, 0.23);
  assert.equal(store().params.topP, 0.62);
  loadOrPoll(QWEN);
  loadOrPoll(GEMMA);
  assert.equal(store().params.temperature, 0.23);
  assert.equal(store().params.topP, 0.62);
});

test("New chat restores ordinary sampling edits made since the model loaded", () => {
  loadOrPoll(GEMMA);
  const store = useChatRuntimeStore.getState;
  store().setActivePresetSource("modified", "temperature");
  store().setParams({ ...store().params, temperature: 0.23 });
  assert.equal(store().paramsByModel[GEMMA]?.temperature, 0.23);

  store().setActiveThreadId("existing-thread");
  store().applyThreadScopedSettings("existing-thread", { temperature: 0.75 });
  assert.equal(store().params.temperature, 0.75);

  store().setActiveThreadId("new-thread");
  store().applyThreadScopedSettings(null, null);
  assert.equal(store().params.temperature, 0.23);
});

for (const [name, gemma, qwen] of [
  ["its own prompt", { systemPrompt: "", systemVariables: "", seed: null },
    { systemPrompt: "Answer in French.", systemVariables: '{"name":"Ana"}', seed: 7 }],
  ["no prompt", { systemPrompt: "Answer in French.", systemVariables: '{"name":"Ana"}', seed: 7 },
    { systemPrompt: "", systemVariables: "", seed: null }],
] as const) {
  for (const via of ["a load", "a status refresh"] as const) {
    test(`a model with ${name} keeps it in New chat after ${via} in a chat that shows the same`, () => {
      const store = useChatRuntimeStore.getState;
      loadOrPoll(QWEN);
      store().setParams({ ...store().params, ...qwen });
      loadOrPoll(GEMMA);
      store().setParams({ ...store().params, ...gemma });

      store().setActiveThreadId("older-chat");
      store().applyThreadScopedSettings("older-chat", { ...qwen });
      if (via === "a load") loadOrPoll(QWEN);
      else store().setCheckpoint(QWEN, "Q4_K_M");

      store().setActiveThreadId("new-thread");
      store().applyThreadScopedSettings(null, null);
      const { systemPrompt, systemVariables, seed } = store().params;
      assert.deepEqual({ systemPrompt, systemVariables, seed }, qwen);
    });
  }

  test(`a model with ${name} keeps it in a chat without its own, opened straight from another chat`, async () => {
    const store = useChatRuntimeStore.getState;
    loadOrPoll(QWEN);
    store().setParams({ ...store().params, ...qwen });
    loadOrPoll(GEMMA);
    store().setParams({ ...store().params, ...gemma });

    store().setActiveThreadId("older-chat");
    store().applyThreadScopedSettings("older-chat", { ...qwen });
    loadOrPoll(QWEN);
    assert.equal(threadScopedDefault("systemPrompt"), qwen.systemPrompt);

    store().setActiveThreadId("bare-chat");
    store().applyThreadScopedSettings("bare-chat", { temperature: 0.75 });
    const { temperature, systemPrompt, systemVariables, seed } = store().params;
    assert.deepEqual({ systemPrompt, systemVariables, seed }, qwen);
    assert.equal(temperature, 0.75);
    if (qwen.systemPrompt) {
      assert.equal(inheritedSystemPrompt(), qwen.systemPrompt);
      await settled();
      settingsHttp.settings = stored();
      settingsHttp.puts.length = 0;
      await clearInheritedSystemPrompt(qwen.systemPrompt);
      assert.equal(threadScopedDefault("systemPrompt"), "");
    }
    store().setActiveThreadId("new-thread");
    store().applyThreadScopedSettings(null, null);
    assert.equal(store().params.systemPrompt, "");
  });
}

test("a remembered Max limit reaches the loaded model as its window, not the marker", () => {
  loadOrPoll(GEMMA);
  const store = useChatRuntimeStore.getState;
  store().setRememberedParamsForModel(GEMMA, { maxTokens: REMEMBERED_MAX_TOKENS_MAX });
  assert.equal(store().paramsByModel[GEMMA]?.maxTokens, REMEMBERED_MAX_TOKENS_MAX);
  assert.equal(store().params.maxTokens, CONTEXT);
  store().setRememberedParamsForModel(GEMMA, { maxTokens: CONTEXT * 2 });
  assert.equal(store().params.maxTokens, CONTEXT);
});

test("Codex speed stays with a chat across model changes and starts off for new chats", () => {
  const live = useChatRuntimeStore.getState;
  live().setActiveThreadId("codex-draft");
  live().applyThreadScopedSettings(null, null);
  live().setCodexFastMode(true);
  live().applyThreadScopedSettings("codex-draft", null);
  assert.equal(live().codexFastMode, true);
  loadOrPoll(GEMMA);
  loadOrPoll(QWEN);
  assert.equal(live().codexFastMode, true);
  live().setActiveThreadId("codex-other");
  live().applyThreadScopedSettings("codex-other", { reasoningEnabled: true });
  assert.equal(live().codexFastMode, false);
  live().setActiveThreadId("codex-draft");
  live().applyThreadScopedSettings("codex-draft", { codexFastMode: true });
  assert.equal(live().codexFastMode, true);
  live().setActiveThreadId("codex-new");
  live().applyThreadScopedSettings(null, null);
  assert.equal(live().codexFastMode, false);
});

test("Codex speed chosen on an unsaved chat survives its first send", () => {
  const live = useChatRuntimeStore.getState;
  live().setActiveThreadId(null);
  live().applyThreadScopedSettings(null, null);
  live().setCodexFastMode(true);
  live().setActiveThreadId("codex-first-send", { draftMaterialized: true });
  assert.equal(live().codexFastMode, true);
  live().applyThreadScopedSettings("codex-first-send", null);
  assert.equal(live().codexFastMode, true);
  live().setActiveThreadId("codex-elsewhere");
  assert.equal(live().codexFastMode, false);
});
