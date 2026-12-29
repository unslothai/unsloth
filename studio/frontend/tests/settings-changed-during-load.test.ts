// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import { jsxRuntime, open as openView, react } from "./helpers/component-view.ts";
import { mockElapsedTime } from "./helpers/mock-timer-drain.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);

const { settingsHttp, deepMerge } = await import("./helpers/store-stubs/settings-http.ts");
const {
  awaitStartedThreadScopedSettingsWrites, beginThreadScopedPairing, modelOnPage, threadCapturesSampling, useChatRuntimeStore,
} = await import("../src/features/chat/stores/chat-runtime-store.ts");
const { BUILTIN_PRESETS, applyPresetForProvider, editedSamplingKey, getPresetSource, mergeBackendRecommendedInference } =
  await import("../src/features/chat/presets/preset-policy.ts");
const { DEFAULT_INFERENCE_PARAMS } = await import("../src/features/chat/types/runtime.ts");

type Params = Record<string, unknown>;
const live = useChatRuntimeStore.getState;
const elapse = mockElapsedTime(awaitStartedThreadScopedSettingsWrites);
const [A, B, C] = ["northwind/Harbor-4B-GGUF", "northwind/Lantern-7B-GGUF", "northwind/Meadow-2B-GGUF"];
const RECOMMENDED: Record<string, object> = {
  [A]: { temperature: 0.7, top_p: 0.8, top_k: 20 },
  [B]: { temperature: 1, top_p: 0.95, top_k: 64 },
  [C]: { temperature: 0.4, top_p: 0.5, top_k: 10 },
};
const PIRATE = {
  name: "Pirate",
  params: { ...DEFAULT_INFERENCE_PARAMS, temperature: 0.15, topK: 7, systemPrompt: "Talk like a pirate." },
};

function loaded(id: string) {
  live().setParams(
    mergeBackendRecommendedInference({
      current: live().params,
      response: { inference: RECOMMENDED[id], is_gguf: true, context_length: 32768 },
      modelId: id,
      presetSource: live().activePresetSource,
      presetEditedKeys: live().presetEditedKeys,
      loadedContextLength: 32768,
    }),
    { fromModelDefaults: true, maxTokensCap: 32768 },
  );
}

/** chat-settings-sheet's set. */
function change(values: Params) {
  for (const [key, value] of Object.entries(values)) {
    live().setActivePresetSource("modified", editedSamplingKey(key));
    live().setParams(
      { ...live().params, [key]: value, ...(key === "minP" ? { minPMode: "custom" as const } : {}) },
      { minPChoiceEdited: key === "minP" },
    );
  }
}

/** chat-settings-sheet's applyPreset. */
function pickPreset(preset: (typeof BUILTIN_PRESETS)[number]) {
  live().setParams(applyPresetForProvider(live().params, preset, null), {
    minPChoiceEdited: true,
    fromPreset: true,
    pinsSampling: getPresetSource(preset.name) === "custom",
  });
  live().setActivePreset(preset.name);
  live().setActivePresetSource(getPresetSource(preset.name));
}

const pickOf = (id: string) => ({ id, ggufVariant: null, nativePathToken: null });
const pick = (id: string) => live().setLoadingModelPick(pickOf(id));
const stop = (id: string) => live().clearLoadingModelPick(pickOf(id));
function arrive(id: string) {
  loaded(id);
  stop(id);
}

const shown = (keys: string[]) => Object.fromEntries(keys.map((key) => [key, (live().params as unknown as Params)[key]]));
const remembered = (id: string, keys: string[]) =>
  Object.fromEntries(keys.map((key) => [key, (live().paramsByModel[id] as Params | undefined)?.[key]]));
function saved(): { inferenceParams: Params; inferenceParamsByModel: Record<string, Params> } & Params {
  return settingsHttp.puts.reduce((all, put) => deepMerge(all, put), settingsHttp.settings) as never;
}

const OF_A = {
  systemPrompt: "Translate.", systemVariables: '{"city":"Oslo"}', temperature: 0.3, topP: 0.6, topK: 11, minP: 0.02,
  repetitionPenalty: 1.1, presencePenalty: 0.2, maxTokens: 1111, seed: 7,
};
const OF_B = {
  systemPrompt: "Review.", systemVariables: "", temperature: 0.8, topP: 0.9, topK: 40, minP: 0,
  repetitionPenalty: 1, presencePenalty: 0, maxTokens: 2222, seed: null,
};
const TYPED = {
  systemPrompt: "Be a teacher.", systemVariables: '{"city":"Rome"}', temperature: 0.55, topP: 0.75, topK: 33, minP: 0.11,
  repetitionPenalty: 1.3, presencePenalty: 0.4, maxTokens: 3333, seed: 99,
};
const ALL = Object.keys(TYPED);

test.before(async () => {
  settingsHttp.settings = {};
  await live().hydratePersistedSettings();
});

test.beforeEach(async () => {
  live().setActiveThreadId(null);
  live().applyThreadScopedSettings(null, null);
  live().setLoadingModelPick(null);
  live().setRememberParamsPerModel(true);
  live().clearCheckpoint();
  live().setCustomPresets([PIRATE]);
  pickPreset(BUILTIN_PRESETS[0]);
  useChatRuntimeStore.setState({ paramsByModel: {} });
  await elapse(600);
  settingsHttp.puts.length = 0;
  settingsHttp.settings = {};
});

/** B was used first, A is loaded now. */
function useBoth() {
  loaded(B);
  change(OF_B);
  loaded(A);
  change(OF_A);
}

for (const key of ALL) {
  test(`${key} changed while a model loads is that model's, and the one before keeps its own`, async () => {
    const mine = { [key]: TYPED[key as never] };
    const rest = ALL.filter((name) => name !== key);
    useBoth();
    pick(B);
    change(mine);
    assert.deepEqual(shown([key]), mine);
    arrive(B);
    assert.deepEqual(shown([key]), mine);
    assert.deepEqual(shown(rest), Object.fromEntries(rest.map((name) => [name, OF_B[name as never]])));
    await elapse(600);
    assert.deepEqual([saved().inferenceParamsByModel[A][key], saved().inferenceParamsByModel[B][key]], [OF_A[key as never], TYPED[key as never]]);
    loaded(A);
    assert.deepEqual(shown(ALL), OF_A);
  });
}

test("a model used for the first time takes what was changed and keeps the rest of the screen", async () => {
  loaded(A);
  change({ systemPrompt: "Translate.", seed: 7 });
  pick(B);
  change({ systemPrompt: "Be a teacher." });
  arrive(B);
  assert.deepEqual(shown(["systemPrompt", "seed", "temperature"]), { systemPrompt: "Be a teacher.", seed: 7, temperature: 1 });
  loaded(A);
  assert.deepEqual(shown(["systemPrompt"]), { systemPrompt: "Translate." });
});

test("a model never changed before does not get the text typed for the next one", async () => {
  loaded(A);
  pick(B);
  change({ systemPrompt: "Be a teacher.", temperature: 0.55 });
  arrive(B);
  await elapse(600);
  assert.deepEqual(remembered(A, ["systemPrompt", "temperature"]), { systemPrompt: "", temperature: 0.7 });
  assert.equal(saved().inferenceParamsByModel[A].systemPrompt, "");
});

for (const preset of [PIRATE, BUILTIN_PRESETS[0]]) {
  test(`the ${preset.name} preset picked while a model loads is used by that model`, async () => {
    useBoth();
    pick(B);
    pickPreset(preset);
    arrive(B);
    const custom = preset === PIRATE;
    assert.deepEqual(shown(["systemPrompt", "temperature", "topK"]), custom
      ? { systemPrompt: "Talk like a pirate.", temperature: 0.15, topK: 7 }
      : { systemPrompt: "", temperature: 1, topK: 64 });
    await elapse(600);
    assert.equal(saved().inferenceParamsByModel[A].systemPrompt, "Translate.");
    loaded(A);
    assert.deepEqual(shown(["systemPrompt", "temperature", "topK"]), { systemPrompt: "Translate.", temperature: 0.3, topK: 11 });
  });
}

test("a preset picked before the switch still gives way to the next model's own settings (#19618)", () => {
  useBoth();
  pickPreset(PIRATE);
  pick(B);
  arrive(B);
  assert.deepEqual(shown(ALL), OF_B);
});

for (const end of ["stopped", "failed"]) {
  test(`what was changed during a load that is ${end} waits for that model, and the loaded one shows its own`, async () => {
    useBoth();
    const before = [live().activePresetSource, live().presetEditedKeys];
    pick(B);
    change(TYPED);
    if (end === "stopped") stop(B);
    else live().setLoadingModelPick(null);
    assert.deepEqual(shown(ALL), OF_A);
    assert.deepEqual([live().activePresetSource, live().presetEditedKeys], before);
    loaded(A);
    assert.deepEqual(shown(ALL), OF_A, "also after the next status read");
    await elapse(600);
    assert.equal(saved().inferenceParams.systemPrompt, "Translate.");
    assert.equal(saved().inferenceParamsByModel[A].systemPrompt, "Translate.");
    arrive(B);
    assert.deepEqual(shown(ALL), TYPED);
  });
}

test("after a stopped load a new model starts at its own recommendation", () => {
  loaded(A);
  pick(B);
  change({ temperature: 0.55 });
  stop(B);
  arrive(C);
  assert.equal(live().params.temperature, 0.4);
});

test("a preset picked during a stopped load stays picked for the loaded model", () => {
  useBoth();
  pick(B);
  pickPreset(PIRATE);
  stop(B);
  loaded(A);
  assert.deepEqual(shown(["systemPrompt", "temperature"]), { systemPrompt: "Talk like a pirate.", temperature: 0.15 });
});

test("a third model picked during the load does not get the second one's text", () => {
  useBoth();
  loaded(C);
  change({ systemPrompt: "Count." });
  loaded(A);
  pick(B);
  change({ systemPrompt: "Be a teacher." });
  stop(B);
  pick(C);
  change({ temperature: 0.25 });
  arrive(C);
  assert.deepEqual(shown(["systemPrompt", "temperature"]), { systemPrompt: "Count.", temperature: 0.25 });
  loaded(B);
  assert.equal(live().params.systemPrompt, "Be a teacher.");
  loaded(A);
  assert.deepEqual(shown(ALL), OF_A);
});

test("with nothing loaded before, what is changed during the load stays", () => {
  useBoth();
  live().clearCheckpoint();
  pick(B);
  change({ systemPrompt: "Be a teacher.", temperature: 0.55 });
  arrive(B);
  assert.deepEqual(shown(["systemPrompt", "temperature", "seed"]), { systemPrompt: "Be a teacher.", temperature: 0.55, seed: null });
});

test("the model unloaded on the way does not keep the text either", () => {
  useBoth();
  pick(B);
  change({ systemPrompt: "Be a teacher." });
  live().clearCheckpoint();
  change({ temperature: 0.55 });
  assert.deepEqual(remembered(A, ALL), OF_A);
  arrive(B);
  assert.deepEqual(shown(["systemPrompt", "temperature"]), { systemPrompt: "Be a teacher.", temperature: 0.55 });
});

test("a model that arrives by its checkpoint alone gets it too", () => {
  useBoth();
  pick(B);
  change({ systemPrompt: "Be a teacher." });
  live().setCheckpoint(B, null);
  assert.equal(live().params.systemPrompt, "Be a teacher.");
  assert.equal(live().paramsByModel[A].systemPrompt, "Translate.");
});

test("a connected model picked meanwhile leaves both with their own", () => {
  const cloud = "external::openai::gpt-4o-mini";
  useBoth();
  pick(B);
  change({ systemPrompt: "Be a teacher." });
  live().setCheckpoint(cloud);
  change({ systemPrompt: "For the cloud." });
  stop(B);
  assert.equal(live().params.systemPrompt, "For the cloud.");
  assert.deepEqual(
    [A, B, cloud].map((id) => live().paramsByModel[id].systemPrompt),
    ["Translate.", "Be a teacher.", "For the cloud."],
  );
});

test("the text stays in the box when the page reads the status of the model still loaded", () => {
  useBoth();
  pick(B);
  change({ systemPrompt: "Be a teacher.", temperature: 0.55 });
  loaded(A);
  assert.deepEqual(shown(["systemPrompt", "temperature", "seed"]), { systemPrompt: "Be a teacher.", temperature: 0.55, seed: 7 });
  arrive(B);
  assert.equal(live().paramsByModel[A].systemPrompt, "Translate.");
});

test("thinking switched during the load does not file the text under the loaded model", () => {
  useBoth();
  pick(B);
  change({ systemPrompt: "Be a teacher." });
  live().setParams({ ...live().params, topK: 19 }, { fromThinkingMode: true });
  assert.equal(live().paramsByModel[A].systemPrompt, "Translate.");
  arrive(B);
  assert.deepEqual(shown(["systemPrompt", "topK"]), { systemPrompt: "Be a teacher.", topK: 40 });
});

test("Save and Reset under the sliders are for the model the page names", () => {
  const cloud = "external::openai::gpt-4o-mini";
  useBoth();
  assert.equal(modelOnPage(live()), A);
  live().setLoadingModelPick({ ...pickOf(`${B}:Q4_K_M`), ggufVariant: "Q4_K_M" });
  assert.equal(modelOnPage(live()), B);
  live().setCheckpoint(cloud);
  assert.equal(modelOnPage(live()), cloud);
  live().setLoadingModelPick(null);
  assert.equal(modelOnPage(live()), cloud);
});

test("Reset during a load gives the new model its recommendation, also where the slider already stood there", async () => {
  useBoth();
  change({ temperature: 1 });
  pick(B);
  const recommended = { temperature: 1, topP: 0.95, topK: 64 };
  // sampling-footer's resetLoadingModel, once the values are read.
  live().setParams({ ...live().params, ...recommended });
  assert.equal(threadCapturesSampling(), false);
  live().setRememberedParamsForModel(B, recommended);
  live().releasePresetEditedKeys(["temperature", "topP", "topK"]);
  assert.deepEqual(shown(Object.keys(recommended)), recommended);
  arrive(B);
  assert.deepEqual(shown(Object.keys(recommended)), recommended);
  await elapse(600);
  assert.equal(saved().inferenceParamsByModel[A].topK, 11);
  loaded(A);
  assert.deepEqual(shown(["temperature", "topP", "topK"]), { temperature: 1, topP: 0.6, topK: 11 });
});

test("other windows are told which model the text is for", () => {
  const told = () => [...localStorageFake.values()].filter((value) => value.includes("Be a teacher."));
  useBoth();
  pick(B);
  change({ systemPrompt: "Be a teacher." });
  assert.ok(told().some((value) => value.includes(B)));
  assert.ok(!told().some((value) => value.includes(A)));
  change({ temperature: 0.55 });
  live().releasePresetEditedKeys(["temperature"]);
  const last = () => [...localStorageFake.values()].filter((value) => value.includes("0.55"));
  assert.ok(last().some((value) => value.includes(B)) && !last().some((value) => value.includes(A)));
});

test("reloading the loaded model with another quant changes nothing", () => {
  useBoth();
  live().setLoadingModelPick({ ...pickOf(A), ggufVariant: "Q8_0" });
  change({ systemPrompt: "Be a teacher." });
  live().setLoadingModelPick(null);
  assert.equal(live().params.systemPrompt, "Be a teacher.");
  assert.equal(live().paramsByModel[A].systemPrompt, "Be a teacher.");
});

test("without Remember settings per model everything stays on the screen, as before", () => {
  useBoth();
  live().setRememberParamsPerModel(false);
  pick(B);
  change({ systemPrompt: "Be a teacher.", temperature: 0.55 });
  stop(B);
  assert.equal(live().params.systemPrompt, "Be a teacher.");
  pick(B);
  arrive(B);
  assert.deepEqual(shown(["systemPrompt", "temperature"]), { systemPrompt: "Be a teacher.", temperature: 0.55 });
});

function open(id: string, settings: object) {
  beginThreadScopedPairing(id);
  live().setActiveThreadId(id);
  live().applyThreadScopedSettings(id, settings);
}

test("in a saved chat the text belongs to that chat, Max Tokens to the model that loads", () => {
  useBoth();
  open("saved", { systemPrompt: "Of the chat.", temperature: 0.9 });
  pick(B);
  change({ systemPrompt: "Typed in the chat.", maxTokens: 3333 });
  arrive(B);
  assert.deepEqual(shown(["systemPrompt", "maxTokens"]), { systemPrompt: "Typed in the chat.", maxTokens: 3333 });
  assert.deepEqual([A, B].map((id) => live().paramsByModel[id].systemPrompt), ["Translate.", "Review."]);
  assert.deepEqual([A, B].map((id) => live().paramsByModel[id].maxTokens), [1111, 3333]);
});

test("the text is still in the box after a look at another chat", () => {
  useBoth();
  pick(B);
  change({ systemPrompt: "Be a teacher.", temperature: 0.55 });
  open("saved", { systemPrompt: "Of the chat." });
  live().setActiveThreadId(null);
  live().applyThreadScopedSettings(null, null);
  assert.deepEqual(shown(["systemPrompt", "temperature"]), { systemPrompt: "Be a teacher.", temperature: 0.55 });
  arrive(B);
  assert.deepEqual(shown(["systemPrompt", "temperature"]), { systemPrompt: "Be a teacher.", temperature: 0.55 });
});

test("a chat opened before the load is stopped keeps its own prompt", () => {
  useBoth();
  pick(B);
  change({ systemPrompt: "Be a teacher.", seed: 99 });
  open("saved", { systemPrompt: "Of the chat.", seed: 5 });
  stop(B);
  assert.deepEqual(shown(["systemPrompt", "seed"]), { systemPrompt: "Of the chat.", seed: 5 });
  live().setActiveThreadId(null);
  live().applyThreadScopedSettings(null, null);
  assert.deepEqual(shown(["systemPrompt", "seed"]), { systemPrompt: "Translate.", seed: 7 });
});

test("a chat opened before the model arrives does not hand the text to the one before", () => {
  loaded(B);
  change({ systemPrompt: "Review." });
  loaded(A);
  pick(B);
  change({ systemPrompt: "Be a teacher." });
  open("saved", { systemPrompt: "Of the chat." });
  arrive(B);
  assert.deepEqual([A, B].map((id) => live().paramsByModel[id].systemPrompt), ["Review.", "Be a teacher."]);
});

const { useRunSettingsStore, openCompareSettings, closeCompareSettings, threadCapturesSampling: holdsSampling, samplingPlace } = await import("../src/features/chat/stores/compare-settings-store.ts");

/** The real footer, as chat-settings-sheet shows it. */
async function footer(kept: Params | null, qwenThinking: () => Params | null = () => null, statusDelay?: Promise<void>, templateDelay?: Promise<void>) {
  const samplingMemory = await import("../src/features/chat/lib/sampling-memory.ts");
  const writes: Array<[string, Params | null]> = [];
  const errors: string[] = [];
  const { default: SamplingFooter } = loadWithStubs<{ default: (props: Record<string, unknown>) => unknown }>(
    new URL("../src/features/chat/components/sampling-footer.tsx", import.meta.url),
    {
      react,
      "react/jsx-runtime": jsxRuntime,
      "@/components/ui/button": { Button: "Button" },
      "@/features/auth": { authFetch: async () => {
        await statusDelay;
        return Response.json({ inference: RECOMMENDED[live().params.checkpoint], supports_reasoning: true });
      } },
      "@/i18n": { translate: (key: string) => key, useT: () => (key: string) => key },
      "@/lib/format-fastapi-error": {},
      "../api/model-sampling-defaults-api": {
        readSavedSampling: async () => kept,
        writeSavedSampling: async (id: string, values: Params | null) => void writes.push([id, values]),
      },
      "../api/recommended-sampling": { readUnloadedRecommendedSampling: async () => ({ temperature: 1, topP: 0.95, topK: 64 }) },
      "../lib/sampling-memory": samplingMemory,
    },
  );
  const openFooter = () => openView(SamplingFooter, () => ({
    store: Object.assign((select: (state: ReturnType<typeof useRunSettingsStore.getState>) => unknown) => select(useRunSettingsStore.getState()), {
      getState: useRunSettingsStore.getState,
      whenIdle: useRunSettingsStore.whenIdle,
    }),
    notify: { success() {}, error: (text: string) => void errors.push(text) },
    Checkbox: "Checkbox",
    defaults: DEFAULT_INFERENCE_PARAMS,
    qwenThinking,
    modelOf: modelOnPage,
    chatHoldsSampling: holdsSampling,
    placeOf: samplingPlace,
    readsThinking: async () => { await templateDelay; return null; },
  }));
  const shownFooter = async () => {
    const view = openFooter();
    await view.settle();
    return { ...view, writes, errors, remember: async (on: boolean) => {
      view.find("Checkbox")[0].props.onCheckedChange(on);
      await view.settle();
    } };
  };
  const first = await shownFooter();
  return { ...first, reopen: async () => {
    first.close();
    return await shownFooter();
  } };
}

test("Reset in a Compare while a model loads leaves that model's own settings alone", async () => {
  useBoth();
  pick(B);
  openCompareSettings("compare");
  const view = await footer(null);
  await view.click("chatExtras.samplingFooter.reset");
  closeCompareSettings();
  assert.deepEqual(remembered(B, ALL), OF_B);
  assert.match(
    readSrc("features/chat/chat-settings-sheet.tsx"),
    /import \{[^}]*\bthreadCapturesSampling\b[^}]*\} from "\.\/stores\/compare-settings-store"/,
  );
});

const newChat = () => {
  live().setActiveThreadId(null);
  live().applyThreadScopedSettings(null, null);
};
const send = () => {
  live().setActiveThreadId("sent", { fromDraft: true });
  beginThreadScopedPairing("sent");
  live().applyThreadScopedSettings("sent", null);
};
const openX = () => open("x", { temperature: 0.55 });
const openY = () => open("y", { temperature: 0.3 });
const compare = () => openCompareSettings("compare");

for (const [name, from, to, temperature] of [
  ["in a chat that stays open", openX, () => {}, 0.55],
  ["in a chat closed for another", openX, openY, null],
  ["in a chat closed for New chat", openX, newChat, null],
  ["in a chat closed for a Compare", openX, compare, null],
  ["in a Compare closed for New chat", compare, closeCompareSettings, null],
  ["in New chat, then another chat is opened", newChat, openY, null],
  ["in New chat, then a chat with its own repetition penalty is opened", newChat, () => open("y", { repetitionPenalty: 1.3 }), null],
  ["in New chat, then the first question is sent", newChat, send, 0.8],
] as const) {
  test(`Save during a load ${name}: ${temperature === null ? "not saved, and the page says so" : "saved"}`, async () => {
    useBoth();
    change({ repetitionPenalty: OF_B.repetitionPenalty });
    from();
    const lease = live().beginModelLoading("loading")!;
    pick(B);
    const view = await footer({ temperature: 0.6 });
    await view.click("chatExtras.samplingFooter.saveSettings");
    view.close();
    to();
    arrive(B);
    live().endModelLoading(lease);
    await elapse(600);
    closeCompareSettings();
    assert.deepEqual(view.writes.map(([id, values]) => [id, values?.temperature, values?.repetitionPenalty]), temperature === null ? [] : [[B, temperature, 1]]);
    assert.deepEqual(view.errors, temperature === null ? ["chatExtras.samplingFooter.saveFailed"] : []);
  });
}

for (const order of [["reset", "saveSettings"], ["saveSettings", "reset"]]) {
  test(`${order.join(" and ")} during a load save the values Reset ends at`, async () => {
    useBoth();
    const lease = live().beginModelLoading("loading")!;
    pick(B);
    const view = await footer({ temperature: 0.6 }, () => ({ temperature: 0.7, topP: 0.8, topK: 20, minP: 0 }));
    for (const name of order) await view.click(`chatExtras.samplingFooter.${name}`);
    assert.equal(live().params.temperature, 1);
    arrive(B);
    live().endModelLoading(lease);
    await elapse(900);
    assert.equal(live().params.temperature, 0.7);
    assert.deepEqual(view.writes.map(([id, values]) => [id, values?.temperature, values?.topP]), [[B, 0.7, 0.8]]);
  });
}

test("Reset during a load changes no other chat opened before the load ends", async () => {
  useBoth();
  open("x", { temperature: 0.55 });
  const lease = live().beginModelLoading("loading")!;
  pick(B);
  const view = await footer(null, () => ({ temperature: 0.7, topP: 0.8, topK: 20, minP: 0 }));
  await view.click("chatExtras.samplingFooter.reset");
  const set = shown(["temperature", "topP", "topK", "minP", "presencePenalty", "repetitionPenalty"]);
  assert.equal(set.temperature, 1);
  open("y", set);
  arrive(B);
  live().endModelLoading(lease);
  await elapse(900);
  assert.deepEqual([live().params.temperature, live().params.topP], [1, 0.95]);
});

for (const action of ["switch chats", "move a slider"]) {
  test(`Reset does not overwrite settings when I ${action} during the final status read`, async () => {
    useBoth();
    openX();
    const lease = live().beginModelLoading("loading")!;
    pick(B);
    let finish!: () => void;
    const delay = new Promise<void>((resolve) => { finish = resolve; });
    const view = await footer(null, () => ({ temperature: 0.7 }), delay);
    await view.click("chatExtras.samplingFooter.reset");
    arrive(B);
    live().endModelLoading(lease);
    await elapse(600);
    assert.equal(live().params.temperature, 1);
    if (action === "switch chats") openY();
    else change({ temperature: 0.3 });
    finish();
    await elapse(600);
    assert.equal(live().params.temperature, 0.3);
  });
}

test("Reset requested before arrival never replaces a slider moved after arrival", async () => {
  useBoth();
  const lease = live().beginModelLoading("loading")!;
  pick(B);
  let finish!: () => void;
  const delay = new Promise<void>((resolve) => { finish = resolve; });
  const view = await footer(null, undefined, undefined, delay);
  await view.click("chatExtras.samplingFooter.reset");
  arrive(B);
  live().endModelLoading(lease);
  change({ temperature: 0.25 });
  finish();
  await elapse(600);
  assert.equal(live().params.temperature, 0.25);
  assert.equal(live().paramsByModel[B].temperature, 0.25);
});

test("a reopened footer shows a first queued save and its result", async () => {
  useBoth();
  const lease = live().beginModelLoading("loading")!;
  pick(B);
  const view = await footer(null);
  await view.remember(true);
  await view.click("chatExtras.samplingFooter.saveSettings");
  const again = await view.reopen();
  const checked = () => again.find("Checkbox")[0].props.checked;
  const pending = checked();
  arrive(B);
  live().endModelLoading(lease);
  await elapse(600);
  await again.settle();
  assert.deepEqual([pending, checked(), again.writes.length], [true, true, 1]);
  await again.remember(false);
  assert.ok(again.has("chatExtras.samplingFooter.forgetSettings"));
});

test("Save during a load, then Forget in a panel closed and opened again, saves nothing", async () => {
  useBoth();
  const lease = live().beginModelLoading("loading")!;
  pick(B);
  const view = await footer({ temperature: 0.6 });
  await view.click("chatExtras.samplingFooter.saveSettings");
  const again = await view.reopen();
  await again.remember(false);
  await again.click("chatExtras.samplingFooter.forgetSettings");
  arrive(B);
  live().endModelLoading(lease);
  await elapse(600);
  await again.settle();
  assert.deepEqual(again.writes, [[B, null]]);
});

for (const [then, expected] of [["nothing", 1], ["forget", 0], ["untick", 0], ["untick, tick and save", 1]] as const) {
  test(`Save during a load, then ${then}: saved ${expected} time(s) when the model is there`, async () => {
    const [saveLabel, forgetLabel] = ["saveSettings", "forgetSettings"].map((name) => `chatExtras.samplingFooter.${name}`);
    useBoth();
    const lease = live().beginModelLoading("loading")!;
    pick(B);
    const view = await footer({ temperature: 0.6 });
    await view.click(saveLabel);
    assert.equal(view.has(saveLabel), false);
    if (then !== "nothing") await view.remember(false);
    if (then === "forget") await view.click(forgetLabel);
    if (then === "untick, tick and save") {
      await view.remember(true);
      await view.click(saveLabel);
    }
    arrive(B);
    live().endModelLoading(lease);
    await elapse(600);
    await view.settle();
    assert.equal(view.writes.filter(([id, values]) => id === B && values).length, expected);
    if (then === "forget") assert.deepEqual(view.writes, [[B, null]]);
  });
}
