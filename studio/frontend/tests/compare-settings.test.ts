// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import { mockElapsedTime } from "./helpers/mock-timer-drain.ts";

const browser = installLocalStorageFake();
browser.store.set("unsloth_chat_settings_imported_to_studio_db", "true");
const session = new Map<string, string>();
Object.assign(globalThis, {
  sessionStorage: {
    getItem: (key: string) => session.get(key) ?? null,
    setItem: (key: string, value: string) => void session.set(key, value),
    removeItem: (key: string) => void session.delete(key),
  },
});
register("./thread-sampling-resolver.mjs", import.meta.url);
const { settingsHttp, deepMerge } = await import("./helpers/store-stubs/settings-http.ts");
const { threadRows } = await import("./helpers/store-stubs/chat-history-storage.ts");
const {
  applyPresetForProvider,
  BUILTIN_PRESETS,
  editedSamplingKey,
  getPresetSource,
  isSamePresetConfig,
  mergeBackendRecommendedInference,
  toPresetParams,
} = await import("../src/features/chat/presets/preset-policy.ts");
const { snapshotQueuedChatRunSettings } = await import("../src/features/chat/utils/queued-chat-run-settings.ts");
const { resolveQwenThinkingParams } = await import("../src/features/chat/utils/qwen-sampling-table.ts");
const { useCompareReasoningStore, withComparePaneReasoning } = await import(
  "../src/features/chat/stores/compare-reasoning-store.ts"
);
const { studioBackupToConversations } = await import("../src/features/chat/utils/studio-backup-import.ts");
const { sanitizeThreadScopedSettings } = await import("../src/features/chat/utils/thread-scoped-settings.ts");
const { loadedModelState } = await import("../src/features/chat/lib/apply-inference-status-to-store.ts");
const STORES = new URL("../src/features/chat/stores/", import.meta.url).href;
// biome-ignore format: a trailing comma inside typeof import() does not parse.
type Chat = typeof import("../src/features/chat/stores/chat-runtime-store.ts");
// biome-ignore format: as above
type Compare = typeof import("../src/features/chat/stores/compare-settings-store.ts");
type Params = ReturnType<Chat["useChatRuntimeStore"]["getState"]>["params"];

const A = "unsloth/model-a-GGUF";
const B = "unsloth/model-b-GGUF";
const RECOMMENDED: Record<string, number> = { [A]: 0.7, [B]: 1 };
const TOP_K: Record<string, number> = { [A]: 20, [B]: 64 };
const WINDOW: Record<string, number> = { [A]: 4096, [B]: 8192 };
const FRENCH = "Answer only in French.";
const PANES = ["pane-1", "pane-2"];
const runtimes: Chat[] = [];
const elapse = mockElapsedTime(() =>
  Promise.all(runtimes.map((runtime) => runtime.awaitStartedThreadScopedSettingsWrites())),
);
const settle = () => elapse(900);
type Saved = ReturnType<typeof JSON.parse>;
const saved = () => {
  const { editCustomPresets, ...settings } = settingsHttp.puts.reduce(
    (all, put) => deepMerge(all, put),
    settingsHttp.settings,
  ) as Saved;
  if (editCustomPresets) settings.customPresets = Object.values(editCustomPresets).filter(Boolean);
  return settings;
};

async function start(scenario: string) {
  await settle();
  settingsHttp.settings = { inferenceParams: { systemPrompt: "house rules" } };
  settingsHttp.puts.length = 0;
  threadRows.reset();
  session.clear();
  return open(scenario);
}

async function open(scenario: string) {
  settingsHttp.settings = saved();
  settingsHttp.puts.length = 0;
  const chat = (await import(`${STORES}chat-runtime-store.ts?scenario=${scenario}`)) as Chat;
  const compare = (await import(`${STORES}compare-settings-store.ts?scenario=${scenario}`)) as Compare;
  runtimes.push(chat);
  const newChat = () => chat.useChatRuntimeStore.getState();
  const panel = () => compare.useRunSettingsStore.getState();
  await newChat().hydratePersistedSettings();
  newChat().setActiveThreadId(null);
  newChat().applyThreadScopedSettings(null, null);
  let baseline = panel().params;
  const follow = () => {
    if (panel().activePresetSource !== "modified") baseline = panel().params;
  };

  const load = (model: string) => {
    const response = {
      model, is_gguf: true, context_length: WINDOW[model],
      inference: { temperature: RECOMMENDED[model], top_p: 0.9, top_k: TOP_K[model] },
    };
    newChat().setCheckpoint(model, "Q4_K_M", { maxTokensCap: WINDOW[model] });
    newChat().setParams(
      mergeBackendRecommendedInference({
        current: newChat().params,
        response,
        modelId: model,
        presetSource: newChat().activePresetSource,
        presetEditedKeys: newChat().presetEditedKeys,
        loadedContextLength: WINDOW[model],
      }),
      { fromModelDefaults: true, maxTokensCap: WINDOW[model] },
    );
    chat.useChatRuntimeStore.setState(loadedModelState(response as never) as never);
    follow();
  };
  const slide = <K extends keyof Params>(key: K, value: Params[K]) => {
    const next = { ...panel().params, [key]: value };
    const back = isSamePresetConfig(baseline, next);
    panel().setActivePresetSource(back ? getPresetSource(panel().activePreset) : "modified", editedSamplingKey(key));
    panel().setParams(next, { minPChoiceEdited: key === "minP" || key === "minPMode" });
    follow();
  };
  const show = (name: string, params: Params, custom: boolean, minPChoiceEdited = true) => {
    panel().setParams(params, { ...(minPChoiceEdited && { minPChoiceEdited }), fromPreset: true, pinsSampling: custom });
    panel().setActivePreset(name);
    panel().setActivePresetSource(getPresetSource(name));
    follow();
  };
  const pick = (name: string) => {
    const preset = [...BUILTIN_PRESETS, ...panel().customPresets].find((entry) => entry.name === name);
    assert.ok(preset, name);
    show(name, applyPresetForProvider(panel().params, preset, null), name !== "Default");
  };
  const save = (name: string) => {
    const { params, customPresets } = panel();
    panel().setCustomPresets([
      ...customPresets.filter((preset) => preset.name !== name),
      { name, params: toPresetParams(params) },
    ]);
    show(name, params, true, false);
  };
  const remove = (name: string) => {
    panel().setCustomPresets(panel().customPresets.filter((preset) => preset.name !== name));
    pick("Default");
  };
  const reset = () => {
    const { checkpoint } = panel().params;
    const recommended = { temperature: RECOMMENDED[checkpoint], topP: 0.9, topK: TOP_K[checkpoint], minP: 0.01, repetitionPenalty: 1, presencePenalty: 0 };
    panel().setParams({ ...panel().params, ...recommended });
    panel().releasePresetEditedKeys(Object.keys(recommended));
    follow();
  };

  const brief = ({ systemPrompt, temperature }: Params) => [systemPrompt, temperature];
  const shown = () => brief(panel().params);
  const runs = (pairId: string) => {
    const pane = newChat().params.checkpoint === B ? 1 : 0;
    return compare.withCompareSettings(newChat(), pairId, pane ? "model2" : "model1", PANES[pane]).params;
  };
  const sent = (pairId: string) => brief(runs(pairId));
  const preset = () => [panel().activePreset, panel().activePresetSource];
  const makeRows = (pairId: string) => {
    for (const id of PANES) threadRows.rows.set(id, { ...compare.compareSettingsForRow(pairId, id) });
    compare.compareRowSaved?.(pairId);
  };
  const readRows = (pairId: string) =>
    compare.adoptCompareSettings(pairId, PANES.flatMap((id) => {
      const settings = pairId === "pair" && threadRows.rows.get(id);
      return settings ? [{ id, modelId: id === PANES[0] ? A : B, settings }] : [];
    }));
  load(A);
  await settle();
  settingsHttp.settings = saved();
  settingsHttp.puts.length = 0;
  return {
    chat, compare, newChat, panel, load, slide, pick, save, remove, reset, shown, runs, sent, preset, makeRows, readRows,
    startOpening: (pairId: string) => compare.openCompareSettings(pairId),
    openCompare: (pairId: string) => {
      compare.openCompareSettings(pairId);
      readRows(pairId);
      compare.settleCompareSettings(pairId);
      follow();
    },
    closeCompare: () => { compare.closeCompareSettings(); follow(); },
    type: (prompt: string) => slide("systemPrompt", prompt),
    heat: (temperature: number) => slide("temperature", temperature),
  };
}
type Page = Awaited<ReturnType<typeof open>>;

const written = () => JSON.stringify([settingsHttp.puts, [...browser.store]]);
const CREATIVE = { temperature: 1.3, topP: 0.5, maxTokens: 512, systemPrompt: "Write like a poet." };
function makeCreative(page: Page) {
  page.panel().setCustomPresets([
    ...page.panel().customPresets,
    { name: "Creative", params: toPresetParams({ ...page.panel().params, ...CREATIVE }) },
  ]);
}

test("both models answer with the prompt and temperature set in the Compare", async () => {
  const page = await start("compare-both-models");
  page.openCompare("pair");
  page.load(B);
  page.type(FRENCH);
  page.heat(0.2);
  for (const model of [A, B, A]) {
    page.load(model);
    assert.deepEqual(page.shown(), [FRENCH, 0.2], model);
    assert.deepEqual(page.sent("pair"), [FRENCH, 0.2], model);
  }
});

test("each model keeps its own sampling and prompt until the Compare changes it", async () => {
  const page = await start("compare-own-sampling");
  page.type("only for A");
  page.load(B);
  page.type("");
  page.openCompare("pair");
  page.load(A);
  assert.deepEqual(page.sent("pair"), ["only for A", 0.7]);
  page.load(B);
  assert.deepEqual(page.sent("pair"), ["", 1]);
  page.heat(0.2);
  page.load(A);
  assert.deepEqual(page.sent("pair"), ["only for A", 0.2]);
});

test("typing the number a changed Compare already shows sets it for both models", async () => {
  const page = await start("compare-same-number");
  page.openCompare("pair");
  page.type(FRENCH);
  page.heat(RECOMMENDED[A]);
  page.load(B);
  assert.deepEqual(page.sent("pair"), [FRENCH, RECOMMENDED[A]]);
});

test("a slider put back where it was leaves each model its own again", async () => {
  const page = await start("compare-put-back");
  page.openCompare("pair");
  page.makeRows("pair");
  page.heat(0.2);
  await settle();
  page.heat(0.7);
  assert.deepEqual(page.preset(), ["Default", "builtin-default"]);
  page.load(B);
  assert.equal(page.sent("pair")[1], 1);
  await settle();
  const reloaded = await open("compare-put-back-later");
  reloaded.readRows("pair");
  assert.equal(reloaded.sent("pair")[1], 0.7);
});

test("nothing set in a Compare reaches new chats, the defaults or a model's memory", async () => {
  const page = await start("compare-leak");
  page.openCompare("pair");
  page.type(FRENCH);
  page.heat(0.2);
  page.slide("maxTokens", 300);
  assert.equal(page.chat.threadScopedDefault("systemPrompt"), "house rules");
  page.load(B);
  page.load(A);
  page.load(B);
  await settle();
  page.closeCompare();
  assert.deepEqual(page.shown(), ["house rules", 1]);
  assert.equal(page.panel().params.maxTokens, WINDOW[B]);
  assert.deepEqual(page.preset(), ["Default", "builtin-default"]);
  page.load(A);
  assert.deepEqual(page.shown(), ["house rules", 0.7]);
  await settle();
  assert.ok(!written().includes(FRENCH));
  const models: Saved[] = Object.values(saved().inferenceParamsByModel ?? {});
  assert.ok(models.every(({ temperature, maxTokens }) => temperature !== 0.2 && maxTokens !== 300));
});

test("a model whose recommendation equals the Compare's value keeps its own after it", async () => {
  const page = await start("compare-equal-recommendation");
  page.openCompare("pair");
  page.heat(RECOMMENDED[B]);
  page.load(B);
  page.closeCompare();
  assert.equal(page.shown()[1], RECOMMENDED[B]);
  page.load(A);
  page.load(B);
  assert.equal(page.shown()[1], RECOMMENDED[B]);
});

test("a Compare has its settings back when it is opened again, also after a reload", async () => {
  const page = await start("compare-reopened");
  page.openCompare("pair");
  page.type(FRENCH);
  page.makeRows("pair");
  page.heat(0.2);
  await settle();
  page.closeCompare();
  page.openCompare("pair");
  assert.deepEqual(page.shown(), [FRENCH, 0.2]);
  for (const pane of PANES) {
    const { systemPrompt, temperature, temperatureEdited, topP } = threadRows.rows.get(pane) ?? {};
    assert.deepEqual([systemPrompt, temperature, temperatureEdited, topP ?? null], [FRENCH, 0.2, true, null], pane);
  }

  const reloaded = await open("compare-reopened-later");
  reloaded.readRows("pair");
  assert.deepEqual(reloaded.shown(), ["house rules", 0.7]);
  assert.deepEqual(reloaded.sent("pair"), [FRENCH, 0.2], "a run can start before the settings are on screen");
  reloaded.openCompare("pair");
  assert.deepEqual(reloaded.shown(), [FRENCH, 0.2]);
  reloaded.load(B);
  assert.deepEqual(reloaded.shown(), [FRENCH, 0.2]);
  reloaded.heat(0.7);
  await settle();
  const again = await open("compare-reopened-put-back");
  again.readRows("pair");
  again.openCompare("pair");
  assert.deepEqual(again.shown(), [FRENCH, 0.7]);
});

test("a Compare saved without settings starts on the defaults", async () => {
  const page = await start("compare-saved-before");
  for (const pane of PANES) threadRows.rows.set(pane, {});
  page.readRows("pair");
  page.openCompare("pair");
  assert.deepEqual(page.shown(), ["house rules", 0.7]);
  page.type(FRENCH);
  await settle();
  assert.deepEqual(PANES.map((pane) => threadRows.rows.get(pane)?.systemPrompt), [FRENCH, FRENCH]);
});

test("a Compare open in another tab follows a change saved there, but not over a newer one here", async () => {
  const page = await start("compare-two-tabs");
  page.openCompare("pair");
  page.type(FRENCH);
  page.heat(0.2);
  await page.compare.refreshCompareSettings("pair");
  assert.deepEqual(page.shown(), [FRENCH, 0.2], "nothing is saved before the first question");
  page.makeRows("pair");
  await settle();
  const saveElsewhere = (settings: Record<string, unknown>) => {
    for (const pane of PANES) threadRows.rows.set(pane, { ...threadRows.rows.get(pane), ...settings });
  };
  saveElsewhere({ systemPrompt: "Answer in Welsh.", temperature: null, temperatureEdited: false });
  await page.compare.refreshCompareSettings("pair");
  assert.deepEqual(page.shown(), ["Answer in Welsh.", 0.7]);
  assert.deepEqual(page.sent("pair"), ["Answer in Welsh.", 0.7]);

  saveElsewhere({ systemPrompt: "older" });
  const reading = page.compare.refreshCompareSettings("pair");
  page.type("typed here meanwhile");
  await reading;
  assert.equal(page.shown()[0], "typed here meanwhile");
  await settle();
  assert.equal(threadRows.rows.get(PANES[0])?.systemPrompt, "typed here meanwhile");
});

test("asking in one tab does not take back what another one just set", async () => {
  const page = await start("compare-two-tabs-run");
  page.openCompare("pair");
  page.type(FRENCH);
  page.makeRows("pair");
  page.runs("pair");
  await settle();
  page.load(B);
  page.runs("pair");
  for (const pane of PANES) threadRows.rows.set(pane, { ...threadRows.rows.get(pane), systemPrompt: "Answer in Welsh." });
  await page.compare.refreshCompareSettings("pair");
  assert.equal(page.shown()[0], "Answer in Welsh.");
  await settle();
  const saved = PANES.map((pane) => threadRows.rows.get(pane));
  assert.deepEqual(saved.map((row) => row?.systemPrompt), ["Answer in Welsh.", "Answer in Welsh."]);
  assert.deepEqual([saved[1]?.temperature, (saved[1]?.compare as { model?: string }).model], [RECOMMENDED[B], B]);
});

test("leaving a Compare for a chat, another Compare or a new chat leaves its settings behind", async () => {
  const page = await start("compare-left");
  page.openCompare("pair");
  page.type(FRENCH);
  page.heat(0.2);
  page.openCompare("other");
  assert.deepEqual(page.shown(), ["house rules", 0.7]);
  page.openCompare("pair");
  assert.deepEqual(page.shown(), [FRENCH, 0.2]);
  page.newChat().setActiveThreadId("chat");
  page.chat.beginThreadScopedPairing("chat");
  page.newChat().applyThreadScopedSettings("chat", { systemPrompt: "its own" });
  page.closeCompare();
  assert.deepEqual(page.shown(), ["its own", 0.7]);
  page.newChat().setActiveThreadId(null);
  page.newChat().applyThreadScopedSettings(null, null);
  assert.deepEqual(page.shown(), ["house rules", 0.7]);
});

test("a preset picked in a Compare is that Compare's, by name and by value, also after a reload", async () => {
  const page = await start("compare-preset");
  makeCreative(page);
  await settle();
  page.openCompare("pair");
  page.pick("Creative");
  page.makeRows("pair");
  for (const model of [B, A, B]) {
    page.load(model);
    const { topP, topK, maxTokens } = page.runs("pair");
    assert.deepEqual([...page.sent("pair"), topP, topK, maxTokens], ["Write like a poet.", 1.3, 0.5, TOP_K[A], 512], model);
  }
  assert.deepEqual(page.preset(), ["Creative", "custom"]);
  await settle();
  page.closeCompare();
  const own = () => [...page.preset(), ...page.shown(), page.panel().params.topK, page.panel().params.maxTokens];
  assert.deepEqual(own(), ["Default", "builtin-default", "house rules", 1, TOP_K[B], WINDOW[B]]);

  const reloaded = await open("compare-preset-later");
  assert.deepEqual([...reloaded.preset(), ...reloaded.shown()], ["Default", "builtin-default", "house rules", 0.7]);
  reloaded.readRows("pair");
  reloaded.openCompare("pair");
  assert.deepEqual([...reloaded.preset(), ...reloaded.shown()], ["Creative", "custom", "Write like a poet.", 1.3]);
  assert.equal(reloaded.panel().params.maxTokens, 512);
  reloaded.heat(0.2);
  assert.deepEqual(reloaded.preset(), ["Creative", "modified"]);
  await settle();
  const later = await open("compare-preset-changed");
  later.readRows("pair");
  later.openCompare("pair");
  assert.deepEqual([...later.preset(), ...later.shown()], ["Creative", "modified", "Write like a poet.", 0.2]);
  assert.equal(later.panel().customPresets[0].params.temperature, 1.3, "only Save changes a preset");
});

test("a preset's Max Tokens is each model's in a Compare, whichever model it was picked or inherited on", async () => {
  for (const [maxTokens, onB] of [[4096, 4096], [8192, 8192]]) {
    const inherited = await start(`compare-preset-limit-${maxTokens}`);
    const add = (page: Page) =>
      page.panel().setCustomPresets([{ name: "Limit", params: toPresetParams({ ...page.panel().params, maxTokens }) }]);
    add(inherited);
    inherited.pick("Limit");
    inherited.openCompare("pair");
    inherited.type(FRENCH);
    const limits = (page: Page) =>
      [A, B].map((model) => {
        page.load(model);
        return page.runs("pair").maxTokens;
      });
    assert.deepEqual(limits(inherited), [4096, onB], "inherited");

    const picked = await start(`compare-preset-picked-${maxTokens}`);
    add(picked);
    picked.openCompare("pair");
    // A connected model's own limit is applied by the panel.
    picked.panel().setParams({ ...picked.panel().params, maxTokens: 2048 }, { fromPreset: true, pinsSampling: true });
    picked.panel().setActivePreset("Limit");
    assert.deepEqual(limits(picked), [4096, onB], "picked");
    assert.deepEqual(picked.preset(), ["Limit", "custom"]);
  }
});

test("Default picked in a Compare gives each model its own there and leaves New chat on its preset", async () => {
  const page = await start("compare-default");
  makeCreative(page);
  page.pick("Creative");
  page.openCompare("pair");
  assert.deepEqual([...page.preset(), ...page.sent("pair")], ["Creative", "custom", "Write like a poet.", 1.3]);
  page.pick("Default");
  page.makeRows("pair");
  for (const model of [A, B, A, B]) {
    if (model !== page.newChat().params.checkpoint) page.load(model);
    assert.deepEqual(page.shown(), ["", RECOMMENDED[model]], model);
    assert.deepEqual(page.sent("pair"), ["", RECOMMENDED[model]], model);
    assert.deepEqual([page.runs("pair").topK, page.runs("pair").maxTokens], [TOP_K[model], WINDOW[model]], model);
  }
  assert.deepEqual(page.preset(), ["Default", "builtin-default"]);
  await settle();
  page.closeCompare();
  assert.deepEqual([...page.preset(), ...page.shown()], ["Creative", "custom", "Write like a poet.", 1.3]);

  const reloaded = await open("compare-default-later");
  assert.deepEqual([...reloaded.preset(), ...reloaded.shown()], ["Creative", "custom", "Write like a poet.", 1.3]);
  reloaded.readRows("pair");
  reloaded.openCompare("pair");
  reloaded.load(B);
  assert.deepEqual([...reloaded.preset(), ...reloaded.sent("pair")], ["Default", "builtin-default", "", 1]);
});

test("a Compare on New chat's preset keeps that preset once something is changed in it", async () => {
  const page = await start("compare-inherited-preset");
  makeCreative(page);
  page.pick("Creative");
  page.openCompare("pair");
  page.openCompare("untouched");
  page.openCompare("pair");
  page.heat(0.9);
  page.closeCompare();
  assert.deepEqual([...page.preset(), page.shown()[1]], ["Creative", "custom", 1.3]);
  page.pick("Default");
  page.openCompare("pair");
  assert.deepEqual([...page.preset(), ...page.shown()], ["Creative", "modified", "Write like a poet.", 0.9]);
  page.openCompare("untouched");
  assert.equal(page.preset()[0], "Default");
});

test("a preset saved in a Compare is listed everywhere and moves only chats that are on it", async () => {
  const page = await start("compare-save");
  page.openCompare("pair");
  page.type(FRENCH);
  page.heat(0.2);
  page.save("French");
  assert.deepEqual(page.preset(), ["French", "custom"]);
  page.closeCompare();
  assert.deepEqual([...page.preset(), ...page.shown()], ["Default", "builtin-default", "house rules", 0.7]);
  assert.deepEqual(page.panel().customPresets.map(({ name }) => name), ["French"]);

  page.pick("French");
  page.openCompare("pair");
  page.heat(0.4);
  page.closeCompare();
  assert.deepEqual([...page.preset(), page.shown()[1]], ["French", "custom", 0.2]);
  page.openCompare("pair");
  page.save("French");
  page.closeCompare();
  assert.deepEqual([...page.preset(), page.shown()[1]], ["French", "custom", 0.4], "New chat is on the preset saved over");

  page.openCompare("pair");
  page.remove("French");
  assert.deepEqual([...page.preset(), page.shown()[1]], ["Default", "builtin-default", 0.7]);
  page.closeCompare();
  assert.equal(page.preset()[0], "Default");
  assert.notEqual(page.shown()[0], FRENCH);
});

test("Reset in a Compare gives each model its recommendation, whatever New chat holds", async () => {
  const page = await start("compare-reset");
  page.heat(1.4);
  page.load(B);
  page.heat(1.5);
  page.load(A);
  page.openCompare("pair");
  page.heat(0.13);
  page.makeRows("pair");
  page.load(B);
  assert.equal(page.sent("pair")[1], 0.13);
  page.reset();
  for (const model of [B, A, B]) {
    if (model !== page.newChat().params.checkpoint) page.load(model);
    assert.equal(page.shown()[1], RECOMMENDED[model], model);
    assert.equal(page.sent("pair")[1], RECOMMENDED[model], model);
  }
  await settle();
  page.closeCompare();
  assert.equal(page.shown()[1], 1.5, "New chat keeps what was set by hand");
  const reloaded = await open("compare-reset-later");
  reloaded.readRows("pair");
  reloaded.openCompare("pair");
  assert.equal(reloaded.sent("pair")[1], RECOMMENDED[A]);
});

test("after Reset the panel shows what the pane that ran last was sent, with that pane's Think", async () => {
  const page = await start("compare-reset-think");
  const qwen = "unsloth/Qwen3.5-0.8B-GGUF";
  RECOMMENDED[qwen] = 0.6;
  page.heat(1.4);
  page.openCompare("pair");
  page.load(qwen);
  page.chat.useChatRuntimeStore.setState({ supportsReasoning: true, reasoningEnabled: true });
  useCompareReasoningStore.getState().setChoice("model2", { enabled: false });
  page.reset();
  for (const pane of ["model1", "model2"] as const) {
    const run = withComparePaneReasoning(page.newChat(), pane);
    const { params } = page.compare.withCompareSettings(run, "pair", pane, `row-${pane}`);
    assert.equal(params.temperature, resolveQwenThinkingParams(qwen, pane === "model1")?.temperature, pane);
    assert.equal(page.shown()[1], params.temperature, pane);
  }
  useCompareReasoningStore.getState().setChoice("model2", { enabled: true });
  assert.equal(page.shown()[1], resolveQwenThinkingParams(qwen, true)?.temperature, "Think switched after the run");
});

const QWEN = "unsloth/Qwen3-4B-GGUF";
const think = (page: Page, reasoningEnabled: boolean) =>
  page.chat.useChatRuntimeStore.setState({ supportsReasoning: true, reasoningEnabled });

const QWEN35 = "unsloth/Qwen3.5-4B-GGUF";
RECOMMENDED[QWEN] = RECOMMENDED[QWEN35] = 0.6;
for (const [how, model] of [["preset", QWEN], ["slider", QWEN], ["preset", QWEN35], ["slider", QWEN35]]) {
  test(`${model}: a value pinned by a ${how} stays when Think is switched, also where it was the recommendation`, async () => {
    const page = await start(`compare-pinned-${how}-${model === QWEN35}`);
    page.load(model);
    think(page, true);
    if (how === "preset") {
      page.panel().setCustomPresets([{ name: "Exact", params: toPresetParams({ ...page.panel().params, temperature: 0.6 }) }]);
      page.pick("Exact");
    } else {
      page.heat(0.9);
      page.newChat().setActivePresetSource("modified", "temperature");
      page.newChat().setParams({ ...page.newChat().params, temperature: 0.6 });
    }
    page.openCompare("pair");
    page.type(FRENCH);
    page.makeRows("pair");
    assert.equal(page.sent("pair")[1], 0.6, how);
    think(page, false);
    assert.equal(page.sent("pair")[1], 0.6, how);
    await settle();
    page.closeCompare();
    page.pick("Default");
    await settle();

    const reloaded = await open(`compare-pinned-${how}-${model === QWEN35}-reloaded`);
    reloaded.load(model);
    reloaded.compare.adoptCompareSettings("pair", [
      { id: PANES[0], modelId: model, settings: threadRows.rows.get(PANES[0]) },
    ]);
    for (const on of [true, false]) {
      think(reloaded, on);
      assert.equal(reloaded.sent("pair")[1], 0.6, `${how} after a reload`);
    }
  });
}

test("two panes on one model save the sampling each ran with", async () => {
  const page = await start("compare-one-model-think");
  page.load(QWEN);
  think(page, true);
  page.openCompare("pair");
  page.type(FRENCH);
  page.makeRows("pair");
  PANES.forEach((row, index) => {
    think(page, index === 0);
    page.compare.withCompareSettings(page.newChat(), "pair", index ? "model2" : "model1", row);
  });
  await settle();
  assert.deepEqual(PANES.map((row) => threadRows.rows.get(row)?.temperature), [0.6, 0.7]);
});

test("a prompt first set after both panes ran keeps the sampling each ran with", async () => {
  const page = await start("compare-ran-unchanged");
  page.load(QWEN);
  think(page, true);
  page.openCompare("pair");
  page.makeRows("pair");
  PANES.forEach((row, index) => {
    think(page, index === 0);
    page.compare.withCompareSettings(page.newChat(), "pair", index ? "model2" : "model1", row);
  });
  page.type(FRENCH);
  await settle();
  const saved = PANES.map((row) => threadRows.rows.get(row)).map((row) => [row?.systemPrompt, row?.temperature]);
  assert.deepEqual(saved, [[FRENCH, 0.6], [FRENCH, 0.7]]);
});

test("a pane another tab ran with another model keeps that model when the prompt is changed here", async () => {
  const page = await start("compare-model-elsewhere");
  page.openCompare("pair");
  page.type(FRENCH);
  page.makeRows("pair");
  page.runs("pair");
  await settle();
  const elsewhere = { temperature: 1, topK: 64, compare: { ...(threadRows.rows.get(PANES[0])?.compare as object), model: B } };
  threadRows.rows.set(PANES[0], { ...threadRows.rows.get(PANES[0]), ...elsewhere });
  await page.compare.refreshCompareSettings("pair");
  page.type("typed later");
  await settle();
  const { systemPrompt, temperature, topK, compare } = threadRows.rows.get(PANES[0]) ?? {};
  assert.deepEqual([systemPrompt, temperature, topK, (compare as { model?: string }).model], ["typed later", 1, 64, B]);
});

const turns = async () => {
  for (let turn = 0; turn < 20; turn += 1) await new Promise((resolve) => setImmediate(resolve));
};

for (const how of ["still on its way", "that failed"]) {
  test(`a save ${how} is sent again when the page goes`, async () => {
    const page = await start(`compare-unload-${how}`);
    page.openCompare("pair");
    page.makeRows("pair");
    page.type(`typed last, ${how}`);
    let answer = () => {};
    const answered = new Promise<void>((resolve) => (answer = resolve));
    const failing = how === "that failed";
    if (failing) threadRows.failNext = true;
    else threadRows.afterWrite = () => answered;
    const saving = page.compare.settleThreadScopedSettingsForCopy(PANES[0]).catch(() => undefined);
    while (failing ? threadRows.failNext : threadRows.afterWrite) await turns();
    await turns();
    const resent = () => [...browser.store.values()].some((value) => value.includes(`typed last, ${how}`));
    const before = resent();
    browser.fireWindowEvent("pagehide", {});
    const after = resent();
    answer();
    await saving;
    assert.deepEqual([before, after], [false, true]);
  });
}

test("a change that failed to save as the tab was hidden is in a copy made after coming back", async () => {
  const page = await start("compare-hidden-failed");
  page.openCompare("pair");
  page.makeRows("pair");
  page.type("typed before hiding");
  settingsHttp.patchStatus = 500;
  browser.fireWindowEvent("pagehide", {});
  settingsHttp.patchStatus = 200;
  await page.compare.settleThreadScopedSettingsForCopy(PANES[0]);
  assert.equal(threadRows.rows.get(PANES[0])?.systemPrompt, "typed before hiding");
});

test("a prompt queued in a fork keeps the Max Tokens it was queued with", async () => {
  const page = await start("compare-fork-queued");
  const row = { maxTokens: 512, compare: { preset: "Default", changed: ["maxTokens"] } } as never;
  page.newChat().setActiveThreadId("fork");
  page.compare.adoptChatMaxTokens("fork", row);
  const queued = snapshotQueuedChatRunSettings(page.compare.withChatMaxTokens(page.newChat(), "fork") as never);
  assert.ok(page.compare.chatOwnedSamplingKeys().includes("maxTokens"), "a model loaded for it leaves the limit");
  page.slide("maxTokens", 700);
  assert.deepEqual([queued.params.maxTokens, page.panel().params.maxTokens], [512, 700]);
  assert.ok(!page.compare.chatOwnedSamplingKeys().includes("maxTokens"));
});

test("a fork's old Max Tokens is cleared before a copy, also when clearing it failed at first", async () => {
  const page = await start("compare-fork-release-failed");
  const row = { maxTokens: 512, compare: { preset: "Default", changed: ["maxTokens"] } };
  threadRows.rows.set("fork", row);
  page.newChat().setActiveThreadId("fork");
  page.compare.adoptChatMaxTokens("fork", row as never);
  await settle();
  threadRows.failNext = true;
  page.slide("maxTokens", 700);
  await settle();
  assert.deepEqual([threadRows.failNext, threadRows.rows.get("fork")?.maxTokens], [false, 512]);
  await page.compare.settleThreadScopedSettingsForCopy("fork");
  assert.equal(threadRows.rows.get("fork")?.maxTokens, null);
});

test("a second clear of a fork's Max Tokens that fails is tried again too", async () => {
  const page = await start("compare-fork-release-twice");
  const row = { maxTokens: 512, compare: { preset: "Default", changed: ["maxTokens"] } };
  threadRows.rows.set("fork", row);
  page.newChat().setActiveThreadId("fork");
  page.compare.adoptChatMaxTokens("fork", row as never);
  await settle();
  threadRows.failNext = true;
  page.slide("maxTokens", 700);
  page.compare.adoptChatMaxTokens("fork", row as never);
  await settle();
  assert.deepEqual([threadRows.failNext, threadRows.rows.get("fork")?.maxTokens], [false, 512]);
  await page.compare.settleThreadScopedSettingsForCopy("fork");
  assert.equal(threadRows.rows.get("fork")?.maxTokens, null);
});

test("a clear overtaken by one that failed as the tab was hidden is tried again", async () => {
  const page = await start("compare-fork-release-hidden");
  const row = { maxTokens: 512, compare: { preset: "Default", changed: ["maxTokens"] } };
  threadRows.rows.set("fork", row);
  page.newChat().setActiveThreadId("fork");
  page.compare.adoptChatMaxTokens("fork", row as never);
  await settle();
  page.slide("maxTokens", 700);
  settingsHttp.patchStatus = 500;
  browser.fireWindowEvent("pagehide", {});
  settingsHttp.patchStatus = 200;
  await settle();
  assert.equal(threadRows.rows.get("fork")?.maxTokens, 512);
  await page.compare.settleThreadScopedSettingsForCopy("fork");
  assert.equal(threadRows.rows.get("fork")?.maxTokens, null);
});

test("every copy of a chat waits for its Compare settings", () => {
  for (const file of ["components/assistant-ui/thread.tsx", "features/chat/components/chat-row-menu.ts", "features/chat/prompt-storage/prompt-storage-dialog.tsx"])
    assert.match(readSrc(file), /import \{[^}]*settleThreadScopedSettingsForCopy[^}]*\} from "[^"]*compare-settings-store"/, file);
});

test("a change whose save failed outlives one from another tab, and is saved with the next try", async () => {
  const page = await start("compare-failed-then-refreshed");
  page.openCompare("pair");
  page.type(FRENCH);
  page.makeRows("pair");
  await settle();
  page.type("typed here");
  threadRows.failNext = true;
  await page.compare.refreshCompareSettings("pair");
  assert.equal(page.shown()[0], "typed here");
  await page.compare.refreshCompareSettings("pair");
  assert.equal(page.shown()[0], "typed here");
  assert.deepEqual(PANES.map((row) => threadRows.rows.get(row)?.systemPrompt), ["typed here", "typed here"]);
});

test("what was set is still in this tab when the first question could not make its row", async () => {
  const page = await start("compare-row-failed");
  page.openCompare("pair");
  page.type(FRENCH);
  assert.equal(page.compare.compareSettingsForRow("pair", PANES[0])?.systemPrompt, FRENCH);
  const reloaded = await open("compare-row-failed-reloaded");
  reloaded.openCompare("pair");
  assert.equal(reloaded.shown()[0], FRENCH);
  reloaded.compare.compareSettingsForRow("pair", PANES[0]);
  reloaded.type("typed after it failed");
  const again = await open("compare-row-failed-again");
  again.openCompare("pair");
  assert.equal(again.shown()[0], "typed after it failed");
});

test("a slower, older read does not replace what a newer one brought", async () => {
  const page = await start("compare-overlapping-reads");
  page.openCompare("pair");
  page.type(FRENCH);
  page.makeRows("pair");
  await settle();
  const read = async (systemPrompt: string) => {
    for (const pane of PANES) threadRows.rows.set(pane, { ...threadRows.rows.get(pane), systemPrompt });
    let answer = () => {};
    const answered = new Promise<void>((resolve) => (answer = resolve));
    let started = 0;
    threadRows.duringRead = () => ((started += 1), answered);
    const done = page.compare.refreshCompareSettings("pair");
    while (started < PANES.length) await turns();
    return () => (answer(), done);
  };
  const older = await read("older");
  const newer = await read("newer");
  await newer();
  assert.equal(page.shown()[0], "newer");
  await older();
  assert.equal(page.shown()[0], "newer");
});

test("what is set before the first question survives a reload, for that Compare only", async () => {
  const page = await start("compare-unsent");
  page.openCompare("pair");
  assert.equal(session.size, 0, "a Compare nobody changed leaves nothing");
  page.type(FRENCH);
  page.heat(0.25);

  const reloaded = await open("compare-unsent-later");
  reloaded.readRows("other");
  reloaded.openCompare("other");
  assert.deepEqual(reloaded.shown(), ["house rules", 0.7]);
  reloaded.readRows("pair");
  reloaded.openCompare("pair");
  assert.deepEqual(reloaded.shown(), [FRENCH, 0.25]);
  assert.deepEqual(reloaded.sent("pair"), [FRENCH, 0.25]);
  reloaded.closeCompare();
  assert.deepEqual(reloaded.shown(), ["house rules", 0.7]);
  await settle();
  assert.ok(!written().includes(FRENCH), "only this tab's session holds it");
  assert.equal(session.size, 1);

  reloaded.openCompare("pair");
  reloaded.makeRows("pair");
  assert.equal(session.size, 0, "its rows keep it from the first question on");
  assert.equal(threadRows.rows.get(PANES[1])?.systemPrompt, FRENCH);
});

const everything = (page: Page) => {
  const { temperature, topP, topK, minP, repetitionPenalty, presencePenalty, seed, systemPrompt, systemVariables, maxTokens } =
    page.runs("pair");
  assert.deepEqual(
    [page.panel().params.temperature, page.panel().params.topK, page.panel().params.systemPrompt, page.panel().params.maxTokens],
    [temperature, topK, systemPrompt, maxTokens],
    "the panel shows what is sent",
  );
  return { temperature, topP, topK, minP, repetitionPenalty, presencePenalty, seed, systemPrompt, systemVariables, maxTokens };
};
const CHANGES: [string, (page: Page) => void][] = [
  ["a slider", (page) => page.heat(0.2)],
  ["the prompt", (page) => page.type(FRENCH)],
  ["the seed", (page) => page.slide("seed", 7)],
  ["Max Tokens", (page) => page.slide("maxTokens", 512)],
  ["Default", (page) => page.pick("Default")],
  ["Reset", (page) => page.reset()],
];

for (const [what, set] of CHANGES) {
  test(`after ${what} in a Compare, a preset or edit in New chat does not reach it`, async () => {
    const page = await start(`compare-later-preset-${what}`);
    page.type("only for A");
    page.load(B);
    page.heat(1.5);
    page.type("");
    page.load(A);
    await settle();
    page.openCompare("pair");
    set(page);
    const lastUsed: Record<string, unknown> = {};
    for (const model of [A, B]) {
      page.load(model);
      lastUsed[model] = everything(page);
    }
    page.makeRows("pair");
    page.load(A);
    everything(page);
    page.load(B);
    everything(page);
    const name = page.preset();
    page.closeCompare();
    makeCreative(page);
    page.pick("Creative");
    page.load(A);
    page.slide("topK", 7);
    page.slide("maxTokens", 99);
    await settle();
    const newChat = [...page.preset(), page.panel().params.topK];

    const reloaded = await open(`compare-later-preset-${what}-reloaded`);
    for (const [where, now] of [["here", page], ["after a reload", reloaded]] as const) {
      now.openCompare("pair");
      for (const model of [B, A]) {
        now.load(model);
        assert.deepEqual(everything(now), lastUsed[model], `${model} ${where}`);
      }
      assert.deepEqual(now.preset(), name, where);
      now.closeCompare();
      assert.deepEqual([...now.preset(), now.panel().params.topK], newChat, where);
    }
  });
}

test("a Compare changed but not asked yet does not take on a preset picked in New chat either", async () => {
  const page = await start("compare-later-preset-unasked");
  page.type("only for A");
  page.openCompare("pair");
  page.heat(0.2);
  page.closeCompare();
  makeCreative(page);
  page.pick("Creative");
  await settle();
  const reloaded = await open("compare-later-preset-unasked-reloaded");
  for (const now of [page, reloaded]) {
    now.openCompare("pair");
    for (const model of [A, B]) {
      now.load(model);
      assert.deepEqual(now.sent("pair"), ["only for A", 0.2], model);
      assert.equal(now.runs("pair").topK, TOP_K[model]);
    }
    assert.equal(now.preset()[0], "Default");
  }
});

test("a Compare changed after it ran, but not asked again, keeps the rest as it was then", async () => {
  const page = await start("compare-changed-later");
  page.type("only for A");
  page.load(B);
  page.type("only for B");
  page.load(A);
  page.openCompare("pair");
  page.makeRows("pair");
  for (const model of [B, A]) {
    page.load(model);
    page.runs("pair");
  }
  page.heat(0.2);
  await settle();
  page.closeCompare();
  page.type("typed later in New chat");
  page.slide("topK", 7);
  page.load(B);
  page.type("later for B too");
  await settle();
  const reloaded = await open("compare-changed-later-reloaded");
  for (const now of [page, reloaded]) {
    now.openCompare("pair");
    for (const [model, prompt] of [[A, "only for A"], [B, "only for B"]] as const) {
      now.load(model);
      assert.deepEqual([...now.sent("pair"), now.runs("pair").topK], [prompt, 0.2, TOP_K[model]]);
    }
  }
});

test("a model new to a changed Compare gets its own settings, not another preset's", async () => {
  const page = await start("compare-new-model");
  page.openCompare("pair");
  page.heat(0.2);
  page.makeRows("pair");
  page.runs("pair");
  await settle();
  page.closeCompare();
  makeCreative(page);
  page.pick("Creative");
  await settle();
  const reloaded = await open("compare-new-model-reloaded");
  reloaded.openCompare("pair");
  reloaded.load(B);
  assert.deepEqual([...reloaded.sent("pair"), reloaded.runs("pair").topK], ["", 0.2, TOP_K[B]]);
});

test("two connected models keep what they last ran with", async () => {
  const page = await start("compare-connected");
  const [ONE, TWO] = ["external::box::one", "external::box::two"];
  const go = (model: string) => page.newChat().setCheckpoint(model, null);
  go(ONE);
  page.type("for one");
  page.openCompare("pair");
  page.slide("seed", 7);
  const ran: Record<string, unknown> = {};
  for (const model of [ONE, TWO]) {
    go(model);
    ran[model] = everything(page);
  }
  page.closeCompare();
  makeCreative(page);
  page.pick("Creative");
  page.openCompare("pair");
  for (const model of [ONE, TWO]) {
    go(model);
    assert.deepEqual(everything(page), ran[model], model);
  }
});

const saveElsewhereFirst = async (scenario: string) => {
  const before = await start(`${scenario}-before`);
  before.openCompare("pair");
  before.type(FRENCH);
  before.heat(0.2);
  before.makeRows("pair");
  before.runs("pair");
  await settle();
  before.closeCompare();
  return open(scenario);
};
const finishOpening = (page: Page) => {
  page.readRows("pair");
  page.compare.settleCompareSettings?.("pair");
};

test("a change made while a saved Compare is still loading is that Compare's", async () => {
  const page = await saveElsewhereFirst("compare-loading");
  page.startOpening("pair");
  page.heat(0.55);
  assert.equal(page.shown()[1], 0.55);
  assert.equal(page.newChat().params.temperature, 0.7, "not New chat's");
  finishOpening(page);
  assert.deepEqual(page.shown(), [FRENCH, 0.55]);
  assert.deepEqual(page.sent("pair"), [FRENCH, 0.55]);
  await settle();
  assert.equal(threadRows.rows.get(PANES[1])?.temperature, 0.55);
  page.closeCompare();
  assert.deepEqual(page.shown(), ["house rules", 0.7]);
  assert.notEqual(saved().inferenceParams?.temperature, 0.55, "nor the saved defaults'");
});

test("so is one made when the Compare is left or reloaded before it has loaded", async () => {
  const left = await saveElsewhereFirst("compare-loading-left");
  left.startOpening("pair");
  left.heat(0.55);
  left.closeCompare();
  finishOpening(left);
  await settle();
  assert.equal(threadRows.rows.get(PANES[0])?.temperature, 0.55);
  assert.deepEqual(left.shown(), ["house rules", 0.7]);

  left.startOpening("pair");
  const reloading = await saveElsewhereFirst("compare-loading-reload");
  reloading.startOpening("pair");
  reloading.type("typed early");
  const reloaded = await open("compare-loading-reloaded");
  reloaded.openCompare("pair");
  assert.deepEqual(reloaded.shown(), ["typed early", 0.2]);
  assert.equal(session.size, 0);
});

test("a change made while a Compare opens from a chat does not bring that chat's settings along", async () => {
  const page = await start("compare-loading-from-chat");
  for (const pane of PANES) threadRows.rows.set(pane, {});
  page.newChat().setActiveThreadId("chat");
  page.chat.beginThreadScopedPairing("chat");
  page.newChat().applyThreadScopedSettings("chat", { systemPrompt: "the chat's", topK: 3, seed: 9 });
  page.startOpening("pair");
  page.heat(0.55);
  finishOpening(page);
  page.newChat().setActiveThreadId(null);
  page.newChat().applyThreadScopedSettings(null, null);
  const { topK, seed } = page.runs("pair");
  assert.deepEqual([...page.sent("pair"), topK, seed ?? null], ["house rules", 0.55, TOP_K[A], null]);
});

test("a preset or Reset during loading counts as well, and the rest stays as saved", async () => {
  const page = await saveElsewhereFirst("compare-loading-preset");
  makeCreative(page);
  page.startOpening("pair");
  page.pick("Creative");
  finishOpening(page);
  assert.deepEqual([...page.preset(), ...page.shown()], ["Creative", "custom", CREATIVE.systemPrompt, 1.3]);
  page.closeCompare();
  assert.deepEqual([...page.preset(), ...page.shown()], ["Default", "builtin-default", "house rules", 0.7]);

  const reset = await saveElsewhereFirst("compare-loading-reset");
  reset.startOpening("pair");
  reset.reset();
  finishOpening(reset);
  assert.deepEqual(reset.shown(), [FRENCH, 0.7]);
});

const openFork = (page: Page, from: string) => {
  const row = structuredClone(threadRows.rows.get(from) ?? {});
  threadRows.rows.set("fork", row);
  page.newChat().setActiveThreadId("fork");
  page.chat.beginThreadScopedPairing("fork");
  page.compare.adoptChatMaxTokens?.("fork", row);
  page.newChat().applyThreadScopedSettings("fork", sanitizeThreadScopedSettings(row));
  return () => page.compare.withCompareSettings(page.newChat(), undefined, undefined, "fork").params;
};

test("a chat forked from either pane has every setting the Compare ran with, Max Tokens too", async () => {
  const page = await start("compare-fork");
  page.openCompare("pair");
  page.makeRows("pair");
  page.type(FRENCH);
  const set = { temperature: 0.2, topP: 0.4, topK: 11, minP: 0.2, repetitionPenalty: 1.2, presencePenalty: 0.6, seed: 7, maxTokens: 512 };
  for (const [key, value] of Object.entries(set)) page.slide(key as keyof Params, value);
  for (const model of [A, B]) {
    page.load(model);
    page.runs("pair");
  }
  await page.compare.settleThreadScopedSettingsForCopy(PANES[1]);
  page.closeCompare();
  for (const pane of PANES) {
    const sent = openFork(page, pane);
    const { params } = page.panel();
    for (const [key, value] of Object.entries({ ...set, systemPrompt: FRENCH })) {
      assert.equal(sent()[key as keyof Params], value, `${pane} sends ${key}`);
      assert.equal(params[key as keyof Params], value, `${pane} shows ${key}`);
    }
    page.newChat().setActiveThreadId(null);
    page.newChat().applyThreadScopedSettings(null, null);
    assert.deepEqual([...page.shown(), page.panel().params.maxTokens], ["house rules", 1, WINDOW[B]], "New chat keeps its own");
  }

  const sent = openFork(page, PANES[0]);
  page.slide("topP", 0.3);
  assert.equal(sent().maxTokens, 512);
  assert.equal(page.newChat().params.maxTokens, WINDOW[B], "another slider does not move New chat's Max Tokens");
  page.slide("maxTokens", 700);
  assert.deepEqual([sent().maxTokens, page.panel().params.maxTokens], [700, 700]);
  await settle();
  assert.equal(threadRows.rows.get("fork")?.maxTokens, null);
});

for (const how of ["reloaded", "read again"]) {
  test(`only the prompt changed after the Compare was ${how} keeps the sampling each side ran with`, async () => {
    const page = await start(`compare-recall-${how}`);
    page.openCompare("pair");
    page.type(FRENCH);
    page.makeRows("pair");
    for (const model of [A, B]) {
      page.load(model);
      page.runs("pair");
    }
    await settle();
    const sampling = () =>
      PANES.map((row) => {
        const { temperature, topK, temperatureEdited } = threadRows.rows.get(row) ?? {};
        return [temperature, topK, temperatureEdited];
      });
    let expected = [[0.7, 20, false], [1, 64, false]];
    assert.deepEqual(sampling(), expected);
    page.closeCompare();
    let now = page;
    if (how === "reloaded") {
      now = await open("compare-recall-later");
      now.openCompare("pair");
    } else {
      threadRows.rows.set(PANES[0], { ...threadRows.rows.get(PANES[0]), temperature: 0.65 });
      expected = [[0.65, 20, false], [1, 64, false]];
      page.openCompare("pair");
      await page.compare.refreshCompareSettings("pair");
    }
    now.type("typed later");
    await now.compare.settleThreadScopedSettingsForCopy(PANES[0]);
    await settle();
    assert.equal(threadRows.rows.get(PANES[0])?.systemPrompt, "typed later");
    assert.deepEqual(sampling(), expected);
  });
}

test("Default's Max Tokens stays saved when only the prompt is changed after a reload", async () => {
  const page = await start("compare-default-limit");
  page.openCompare("pair");
  page.pick("Default");
  page.makeRows("pair");
  page.runs("pair");
  await settle();
  const before = threadRows.rows.get(PANES[0])?.maxTokens;
  assert.equal(typeof before, "number");
  const reloaded = await open("compare-default-limit-later");
  reloaded.openCompare("pair");
  reloaded.type("typed later");
  await settle();
  const { systemPrompt, maxTokens } = threadRows.rows.get(PANES[0]) ?? {};
  assert.deepEqual([systemPrompt, maxTokens], ["typed later", before]);
});

for (const when of ["while it is read again", "before it was first read"]) {
  test(`Max Tokens changed in a fork ${when} is not undone by that read`, async () => {
    const page = await start(`compare-fork-limit-${when}`);
    const row = { maxTokens: 512, compare: { preset: "Default", changed: ["maxTokens"] } } as never;
    threadRows.rows.set("fork", row);
    page.newChat().setActiveThreadId("fork");
    page.chat.beginThreadScopedPairing("fork");
    if (when === "while it is read again") {
      page.compare.adoptChatMaxTokens("fork", row);
      page.newChat().applyThreadScopedSettings("fork", null);
      assert.equal(page.panel().params.maxTokens, 512);
    }
    page.slide("maxTokens", 700);
    page.compare.adoptChatMaxTokens("fork", row);
    const sent = page.compare.withCompareSettings(page.newChat(), undefined, undefined, "fork").params;
    assert.deepEqual([sent.maxTokens, page.panel().params.maxTokens], [700, 700]);
    await settle();
    assert.equal(threadRows.rows.get("fork")?.maxTokens, null);
  });
}

test("a fork keeps the Max Tokens of a preset its Compare was on", async () => {
  const page = await start("compare-fork-preset-limit");
  makeCreative(page);
  page.pick("Creative");
  page.openCompare("pair");
  page.type(FRENCH);
  page.makeRows("pair");
  page.runs("pair");
  await page.compare.settleThreadScopedSettingsForCopy(PANES[0]);
  page.closeCompare();
  page.slide("maxTokens", 2048);
  const sent = openFork(page, PANES[0]);
  assert.deepEqual([sent().systemPrompt, sent().temperature, sent().maxTokens], [FRENCH, CREATIVE.temperature, CREATIVE.maxTokens]);
});

test("a fork leaves alone what the Compare did not change, and copies a change made just before it", async () => {
  const page = await start("compare-fork-rest");
  page.openCompare("pair");
  page.makeRows("pair");
  page.heat(0.2);
  page.runs("pair");
  await page.compare.settleThreadScopedSettingsForCopy(PANES[0]);
  page.closeCompare();
  assert.equal(threadRows.rows.get(PANES[0])?.temperature, 0.2, "without waiting for the save");
  page.slide("maxTokens", 99);
  const sent = openFork(page, PANES[0]);
  assert.deepEqual([sent().temperature, sent().maxTokens], [0.2, 99]);
});

test("a Compare restored from an export has its settings back, without its prompt", async () => {
  const page = await start("compare-import");
  page.openCompare("pair");
  page.type(FRENCH);
  page.heat(0.2);
  page.slide("seed", 7);
  page.slide("maxTokens", 512);
  page.makeRows("pair");
  const ran: Record<string, number | undefined> = {};
  for (const model of [A, B]) {
    page.load(model);
    ran[model] = page.runs("pair").topK;
  }
  await settle();
  const restored = studioBackupToConversations(
    {
      version: 1,
      messages: [],
      threads: PANES.map((id, index) => ({
        id, title: "pair", modelType: `model${index + 1}`, pairId: "pair", settings: threadRows.rows.get(id),
      })),
    },
    "Imported",
  );
  threadRows.rows.clear();
  restored.forEach(({ thread }, index) => threadRows.rows.set(PANES[index], { ...thread?.settings }));
  const imported = await open("compare-imported");
  imported.openCompare("pair");
  for (const model of [A, B]) {
    imported.load(model);
    const { temperature, seed, maxTokens, topK, systemPrompt } = imported.runs("pair");
    assert.deepEqual([temperature, seed, maxTokens, topK, systemPrompt], [0.2, 7, 512, ran[model], "house rules"], model);
    assert.equal(imported.shown()[1], 0.2);
  }
});

test("an imported Compare does not take the prompt of a preset that has its preset's name here", async () => {
  const page = await start("compare-import-preset");
  makeCreative(page);
  page.openCompare("pair");
  page.pick("Creative");
  page.makeRows("pair");
  page.runs("pair");
  await settle();
  for (const pane of PANES) {
    const kept = { ...threadRows.rows.get(pane) };
    delete kept.systemPrompt;
    delete kept.systemVariables;
    threadRows.rows.set(pane, kept);
  }
  const imported = await open("compare-import-preset-later");
  imported.openCompare("pair");
  for (const model of [A, B]) {
    imported.load(model);
    assert.deepEqual(imported.sent("pair"), ["house rules", CREATIVE.temperature], model);
  }
});

test("Search, Tools and the approval level set in a Compare still move the defaults", async () => {
  const page = await start("compare-pills");
  page.openCompare("pair");
  page.panel().setToolsEnabled(false);
  page.panel().setPermissionMode("ask");
  page.closeCompare();
  assert.deepEqual([page.panel().toolsEnabled, page.panel().permissionMode], [false, "ask"]);
  await settle();
  assert.ok(settingsHttp.puts.some((put) => put.toolsEnabled === false));
});

test("Run settings, a Compare's rows and its runs all use its settings", () => {
  assert.match(readSrc("features/chat/chat-settings-sheet.tsx"), /useRunSettingsStore as useChatRuntimeStore/);
  const provider = readSrc("features/chat/runtime-provider.tsx");
  assert.match(provider, /settings \?\? \(pairId \? compareSettingsForRow\(pairId, threadId\) : undefined\)/);
  assert.match(provider, /await saveStoredChatThread\(record\);\s*if \(pairId\) compareRowSaved\(pairId\);/);
  // A read that never ends would leave the Compare blank, without its Retry.
  assert.match(readSrc("features/chat/chat-page.tsx"), /getStoredChatThreadReadResult\(id, \{ bounded: true \}\)/);
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /withComparePaneQwenSampling\([^;]*;\s*if \(!queuedRunSettings \|\| options\.pairId\)\s*runtime = withCompareSettings\(runtime, options\.pairId, comparePane, resolvedThreadId\);/);
});
