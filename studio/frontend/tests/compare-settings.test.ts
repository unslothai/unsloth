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

async function start() {
  await settle();
  settingsHttp.settings = { inferenceParams: { systemPrompt: "house rules" } };
  settingsHttp.puts.length = 0;
  threadRows.reset();
  session.clear();
  return open();
}
async function startCompare() {
  const page = await start();
  page.openCompare();
  return page;
}
async function reopen() {
  const page = await open();
  page.openCompare();
  return page;
}

let scenario = 0;
async function open() {
  scenario += 1;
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
  const runs = (pairId = "pair") => {
    const pane = newChat().params.checkpoint === B ? 1 : 0;
    return compare.withCompareSettings(newChat(), pairId, pane ? "model2" : "model1", PANES[pane]).params;
  };
  const sent = (pairId = "pair") => brief(runs(pairId));
  const preset = () => [panel().activePreset, panel().activePresetSource];
  const now = () => [...preset(), ...shown()];
  const limit = () => panel().params.maxTokens;
  const refresh = () => compare.refreshCompareSettings("pair");
  const copy = (id = PANES[0]) => compare.settleThreadScopedSettingsForCopy(id);
  const makeRows = (pairId = "pair") => {
    for (const id of PANES) threadRows.rows.set(id, { ...compare.compareSettingsForRow(pairId, id) });
    compare.compareRowSaved(pairId);
  };
  const readRows = (pairId = "pair") =>
    compare.adoptCompareSettings(pairId, PANES.flatMap((id) => {
      const settings = pairId === "pair" && threadRows.rows.get(id);
      return settings ? [{ id, modelId: id === PANES[0] ? A : B, settings }] : [];
    }));
  load(A);
  await settle();
  settingsHttp.settings = saved();
  settingsHttp.puts.length = 0;
  return {
    chat, compare, newChat, panel, load, slide, pick, save, remove, reset, shown, runs, sent, preset, now, limit,
    refresh, copy, makeRows, readRows,
    openCompare: (pairId = "pair") => {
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

const turns = async () => {
  for (let turn = 0; turn < 20; turn += 1) await new Promise((resolve) => setImmediate(resolve));
};
const deferred = () => {
  let resolve = () => {};
  const promise = new Promise<void>((done) => (resolve = done));
  return { promise, resolve };
};
const written = () => JSON.stringify([settingsHttp.puts, [...browser.store]]);
const row = (id = PANES[0]): Saved => threadRows.rows.get(id) ?? {};
const inRows = (key: string) => PANES.map((id) => row(id)[key]);
const saveElsewhere = (settings: Record<string, unknown>) =>
  PANES.forEach((id) => threadRows.rows.set(id, { ...row(id), ...settings }));
const ask = (page: Page, models = [A, B]) =>
  models.map((model) => {
    page.load(model);
    return page.runs();
  });
const toChat = (page: Page, id: string | null, settings: Saved = null) => {
  page.newChat().setActiveThreadId(id);
  if (id) page.chat.beginThreadScopedPairing(id);
  page.newChat().applyThreadScopedSettings(id, settings);
};
const CREATIVE = { temperature: 1.3, topP: 0.5, maxTokens: 512, systemPrompt: "Write like a poet." };
const addPreset = (page: Page, name: string, params: Partial<Params>) =>
  page.panel().setCustomPresets([
    ...page.panel().customPresets,
    { name, params: toPresetParams({ ...page.panel().params, ...params }) },
  ]);
const makeCreative = (page: Page) => addPreset(page, "Creative", CREATIVE);

test("both models answer with the prompt and temperature set in the Compare", async () => {
  const page = await startCompare();
  page.load(B);
  page.type(FRENCH);
  page.heat(0.2);
  for (const model of [A, B, A]) {
    page.load(model);
    assert.deepEqual([page.shown(), page.sent()], [[FRENCH, 0.2], [FRENCH, 0.2]], model);
  }
});

test("typing the number a changed Compare already shows sets it for both models", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  page.heat(RECOMMENDED[A]);
  page.load(B);
  assert.deepEqual(page.sent(), [FRENCH, RECOMMENDED[A]]);
});

test("a slider put back where it was leaves each model its own again", async () => {
  const page = await startCompare();
  page.makeRows();
  page.heat(0.2);
  await settle();
  page.heat(0.7);
  assert.deepEqual(page.preset(), ["Default", "builtin-default"]);
  page.load(B);
  assert.equal(page.sent()[1], 1);
  await settle();
  assert.equal((await reopen()).sent()[1], 0.7);
});

test("nothing set in a Compare reaches new chats, the defaults or a model's memory", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  page.heat(0.2);
  page.slide("maxTokens", 300);
  assert.equal(page.chat.threadScopedDefault("systemPrompt"), "house rules");
  for (const model of [B, A, B]) page.load(model);
  await settle();
  page.closeCompare();
  assert.deepEqual([...page.now(), page.limit()], ["Default", "builtin-default", "house rules", 1, WINDOW[B]]);
  page.load(A);
  assert.deepEqual(page.shown(), ["house rules", 0.7]);
  await settle();
  assert.ok(!written().includes(FRENCH));
  const models: Saved[] = Object.values(saved().inferenceParamsByModel ?? {});
  assert.ok(models.every(({ temperature, maxTokens }) => temperature !== 0.2 && maxTokens !== 300));
});

test("a Compare has its settings back when it is opened again, also after a reload", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  page.makeRows();
  page.heat(0.2);
  await settle();
  page.closeCompare();
  page.openCompare();
  assert.deepEqual(page.shown(), [FRENCH, 0.2]);
  for (const id of PANES) {
    const { systemPrompt, temperature, temperatureEdited, topP } = row(id);
    assert.deepEqual([systemPrompt, temperature, temperatureEdited, topP], [FRENCH, 0.2, true, null], id);
  }

  const reloaded = await open();
  reloaded.readRows();
  assert.deepEqual(reloaded.shown(), ["house rules", 0.7]);
  assert.deepEqual(reloaded.sent(), [FRENCH, 0.2], "a run can start before the settings are on screen");
  reloaded.openCompare();
  assert.deepEqual(reloaded.shown(), [FRENCH, 0.2]);
  reloaded.load(B);
  assert.deepEqual(reloaded.shown(), [FRENCH, 0.2]);
  reloaded.heat(0.7);
  await settle();
  assert.deepEqual((await reopen()).shown(), [FRENCH, 0.7]);
});

test("a Compare open in another tab follows a change saved there, but not over a newer one here", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  page.heat(0.2);
  await page.refresh();
  assert.deepEqual(page.shown(), [FRENCH, 0.2], "nothing is saved before the first question");
  page.makeRows();
  await settle();
  saveElsewhere({ systemPrompt: "Answer in Welsh.", temperature: null, temperatureEdited: false });
  await page.refresh();
  assert.deepEqual([page.shown(), page.sent()], [["Answer in Welsh.", 0.7], ["Answer in Welsh.", 0.7]]);

  saveElsewhere({ systemPrompt: "older" });
  threadRows.duringRead = async () => page.type("typed here meanwhile");
  await page.refresh();
  assert.equal(page.shown()[0], "typed here meanwhile");
  await settle();
  assert.equal(row().systemPrompt, "typed here meanwhile");
});

test("asking in one tab does not take back what another one just set", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  page.makeRows();
  page.runs();
  await settle();
  ask(page, [B]);
  saveElsewhere({ systemPrompt: "Answer in Welsh." });
  await page.refresh();
  assert.equal(page.shown()[0], "Answer in Welsh.");
  await settle();
  assert.deepEqual(inRows("systemPrompt"), ["Answer in Welsh.", "Answer in Welsh."]);
  assert.deepEqual([row(PANES[1]).temperature, row(PANES[1]).compare.model], [RECOMMENDED[B], B]);
});

test("a slower, older read does not replace what a newer one brought", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  page.makeRows();
  await settle();
  const read = async (systemPrompt: string) => {
    saveElsewhere({ systemPrompt });
    const { promise, resolve } = deferred();
    let started = 0;
    threadRows.duringRead = () => ((started += 1), promise);
    const done = page.refresh();
    while (started < PANES.length) await turns();
    return () => (resolve(), done);
  };
  const older = await read("older");
  const newer = await read("newer");
  for (const finish of [newer, older]) {
    await finish();
    assert.equal(page.shown()[0], "newer");
  }
});

test("leaving a Compare for a chat, another Compare or a new chat leaves its settings behind", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  page.heat(0.2);
  page.openCompare("other");
  assert.deepEqual(page.shown(), ["house rules", 0.7]);
  page.openCompare();
  assert.deepEqual(page.shown(), [FRENCH, 0.2]);
  toChat(page, "chat", { systemPrompt: "its own" });
  page.closeCompare();
  assert.deepEqual(page.shown(), ["its own", 0.7]);
  toChat(page, null);
  assert.deepEqual(page.shown(), ["house rules", 0.7]);
});

test("a preset picked in a Compare is that Compare's, by name and by value, also after a reload", async () => {
  const page = await start();
  makeCreative(page);
  await settle();
  page.openCompare();
  page.pick("Creative");
  page.makeRows();
  for (const model of [B, A, B]) {
    const [{ systemPrompt, temperature, topP, topK, maxTokens }] = ask(page, [model]);
    assert.deepEqual({ systemPrompt, temperature, topP, topK, maxTokens }, { ...CREATIVE, topK: TOP_K[A] }, model);
  }
  assert.deepEqual(page.preset(), ["Creative", "custom"]);
  await settle();
  page.closeCompare();
  assert.deepEqual(
    [...page.now(), page.panel().params.topK, page.limit()],
    ["Default", "builtin-default", "house rules", 1, TOP_K[B], WINDOW[B]],
  );

  const reloaded = await open();
  assert.deepEqual(reloaded.now(), ["Default", "builtin-default", "house rules", 0.7]);
  reloaded.openCompare();
  assert.deepEqual([...reloaded.now(), reloaded.limit()], ["Creative", "custom", CREATIVE.systemPrompt, 1.3, 512]);
  reloaded.heat(0.2);
  assert.deepEqual(reloaded.preset(), ["Creative", "modified"]);
  await settle();
  const later = await reopen();
  assert.deepEqual(later.now(), ["Creative", "modified", CREATIVE.systemPrompt, 0.2]);
  assert.equal(later.panel().customPresets[0].params.temperature, 1.3, "only Save changes a preset");
});

test("a preset's Max Tokens is each model's in a Compare, whichever model it was picked or inherited on", async () => {
  for (const maxTokens of [4096, 8192]) {
    const limits = (page: Page) => ask(page).map((params) => params.maxTokens);
    const inherited = await start();
    addPreset(inherited, "Limit", { maxTokens });
    inherited.pick("Limit");
    inherited.openCompare();
    inherited.type(FRENCH);
    assert.deepEqual(limits(inherited), [4096, maxTokens], "inherited");

    const picked = await start();
    addPreset(picked, "Limit", { maxTokens });
    picked.openCompare();
    // A connected model's own limit is applied by the panel.
    picked.panel().setParams({ ...picked.panel().params, maxTokens: 2048 }, { fromPreset: true, pinsSampling: true });
    picked.panel().setActivePreset("Limit");
    assert.deepEqual(limits(picked), [4096, maxTokens], "picked");
    assert.deepEqual(picked.preset(), ["Limit", "custom"]);
  }
});

test("Default picked in a Compare gives each model its own there and leaves New chat on its preset", async () => {
  const page = await start();
  makeCreative(page);
  page.pick("Creative");
  page.openCompare();
  const creative = ["Creative", "custom", CREATIVE.systemPrompt, 1.3];
  assert.deepEqual([...page.preset(), ...page.sent()], creative);
  page.pick("Default");
  page.makeRows();
  for (const model of [A, B, A, B]) {
    if (model !== page.newChat().params.checkpoint) page.load(model);
    assert.deepEqual([page.shown(), page.sent()], [["", RECOMMENDED[model]], ["", RECOMMENDED[model]]], model);
    assert.deepEqual([page.runs().topK, page.runs().maxTokens], [TOP_K[model], WINDOW[model]], model);
  }
  assert.deepEqual(page.preset(), ["Default", "builtin-default"]);
  await settle();
  page.closeCompare();
  assert.deepEqual(page.now(), creative);

  const reloaded = await open();
  assert.deepEqual(reloaded.now(), creative);
  reloaded.openCompare();
  reloaded.load(B);
  assert.deepEqual([...reloaded.preset(), ...reloaded.sent()], ["Default", "builtin-default", "", 1]);
});

test("a preset saved in a Compare is listed everywhere and moves only chats that are on it", async () => {
  const page = await startCompare();
  const heat = () => [...page.preset(), page.shown()[1]];
  page.type(FRENCH);
  page.heat(0.2);
  page.save("French");
  assert.deepEqual(page.preset(), ["French", "custom"]);
  page.closeCompare();
  assert.deepEqual(page.now(), ["Default", "builtin-default", "house rules", 0.7]);
  assert.deepEqual(page.panel().customPresets.map(({ name }) => name), ["French"]);

  page.pick("French");
  page.openCompare();
  page.heat(0.4);
  page.closeCompare();
  assert.deepEqual(heat(), ["French", "custom", 0.2]);
  page.openCompare();
  page.save("French");
  page.closeCompare();
  assert.deepEqual(heat(), ["French", "custom", 0.4], "New chat is on the preset saved over");

  page.openCompare();
  page.remove("French");
  assert.deepEqual(heat(), ["Default", "builtin-default", 0.7]);
  page.closeCompare();
  assert.equal(page.preset()[0], "Default");
  assert.notEqual(page.shown()[0], FRENCH);
});

for (const { picked, moved } of [{ picked: true }, { picked: false }, { picked: false, moved: true }]) {
  test(`a preset updated from Compare ${picked ? "stays with the draft that picked it" : `is not pinned to a draft ${moved ? "whose slider was put back" : "left untouched"}`}`, async () => {
    const page = await start();
    makeCreative(page);
    page.newChat().setActiveThreadId("draft");
    page.pick("Creative");
    if (!picked) page.newChat().resetDraftChatSettings();
    if (moved) {
      const { temperature } = page.newChat().params;
      page.newChat().setActivePresetSource("modified", "temperature");
      page.newChat().setParams({ ...page.newChat().params, temperature: 1.9 });
      page.newChat().setActivePresetSource("custom", "temperature");
      page.newChat().setParams({ ...page.newChat().params, temperature });
    }
    page.newChat().setActiveThreadId(null);
    page.openCompare();
    page.heat(0.4);
    page.save("Creative");
    page.closeCompare();
    assert.equal(page.shown()[1], 0.4);
    page.newChat().setActiveThreadId("draft");
    toChat(page, "draft");
    await settle();
    assert.equal(row("draft").temperature, picked ? 0.4 : undefined);
    assert.equal(row("draft").topP, picked ? page.newChat().params.topP : undefined);
  });
}

test("Reset in a Compare gives each model its recommendation, whatever New chat holds", async () => {
  const page = await start();
  page.heat(1.4);
  page.load(B);
  page.heat(1.5);
  page.load(A);
  page.openCompare();
  page.heat(0.13);
  page.makeRows();
  page.load(B);
  assert.equal(page.sent()[1], 0.13);
  page.reset();
  for (const model of [B, A, B]) {
    if (model !== page.newChat().params.checkpoint) page.load(model);
    assert.deepEqual([page.shown()[1], page.sent()[1]], [RECOMMENDED[model], RECOMMENDED[model]], model);
  }
  await settle();
  page.closeCompare();
  assert.equal(page.shown()[1], 1.5, "New chat keeps what was set by hand");
  assert.equal((await reopen()).sent()[1], RECOMMENDED[A]);
});

const QWEN = "unsloth/Qwen3-4B-GGUF";
const QWEN35 = "unsloth/Qwen3.5-4B-GGUF";
RECOMMENDED[QWEN] = RECOMMENDED[QWEN35] = 0.6;
const think = (page: Page, reasoningEnabled: boolean) =>
  page.chat.useChatRuntimeStore.setState({ supportsReasoning: true, reasoningEnabled });

test("after Reset the panel shows what the pane that ran last was sent, with that pane's Think", async () => {
  const page = await start();
  page.heat(1.4);
  page.openCompare();
  page.load(QWEN35);
  think(page, true);
  useCompareReasoningStore.getState().setChoice("pair", "model2", { enabled: false });
  page.reset();
  for (const pane of ["model1", "model2"] as const) {
    const run = withComparePaneReasoning(page.newChat(), pane, "pair");
    const { temperature } = page.compare.withCompareSettings(run, "pair", pane, `row-${pane}`).params;
    assert.equal(temperature, resolveQwenThinkingParams(QWEN35, pane === "model1")?.temperature, pane);
    assert.equal(page.shown()[1], temperature, pane);
  }
  useCompareReasoningStore.getState().setChoice("pair", "model2", { enabled: true });
  assert.equal(page.shown()[1], resolveQwenThinkingParams(QWEN35, true)?.temperature, "Think switched after the run");
});

for (const [how, model] of [["preset", QWEN], ["slider", QWEN], ["preset", QWEN35], ["slider", QWEN35]]) {
  test(`${model}: a value pinned by a ${how} stays when Think is switched, also where it was the recommendation`, async () => {
    const page = await start();
    page.load(model);
    think(page, true);
    if (how === "preset") {
      addPreset(page, "Exact", { temperature: 0.6 });
      page.pick("Exact");
    } else {
      page.heat(0.9);
      page.newChat().setActivePresetSource("modified", "temperature");
      page.newChat().setParams({ ...page.newChat().params, temperature: 0.6 });
    }
    page.openCompare();
    page.type(FRENCH);
    page.makeRows();
    assert.equal(page.sent()[1], 0.6);
    think(page, false);
    assert.equal(page.sent()[1], 0.6);
    await settle();
    page.closeCompare();
    page.pick("Default");
    await settle();

    const reloaded = await open();
    reloaded.load(model);
    reloaded.compare.adoptCompareSettings("pair", [{ id: PANES[0], modelId: model, settings: row() }]);
    for (const on of [true, false]) {
      think(reloaded, on);
      assert.equal(reloaded.sent()[1], 0.6, "after a reload");
    }
  });
}

test("a prompt first set after both panes ran one model keeps the sampling each ran with", async () => {
  const page = await start();
  page.load(QWEN);
  page.openCompare();
  page.makeRows();
  PANES.forEach((id, index) => {
    think(page, index === 0);
    page.compare.withCompareSettings(page.newChat(), "pair", index ? "model2" : "model1", id);
  });
  page.type(FRENCH);
  await settle();
  assert.deepEqual([inRows("systemPrompt"), inRows("temperature")], [[FRENCH, FRENCH], [0.6, 0.7]]);
});

test("a pane another tab ran with another model keeps that model when the prompt is changed here", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  page.makeRows();
  page.runs();
  await settle();
  threadRows.rows.set(PANES[0], { ...row(), temperature: 1, topK: 64, compare: { ...row().compare, model: B } });
  await page.refresh();
  page.type("typed later");
  await settle();
  const { systemPrompt, temperature, topK, compare } = row();
  assert.deepEqual([systemPrompt, temperature, topK, compare.model], ["typed later", 1, 64, B]);
});

const hideWhileOffline = () => {
  settingsHttp.patchStatus = 500;
  browser.fireWindowEvent("pagehide", {});
  settingsHttp.patchStatus = 200;
};

for (const failing of [false, true]) {
  test(`a save ${failing ? "that failed" : "still on its way"} is sent again when the page goes`, async () => {
    const page = await startCompare();
    page.makeRows();
    page.type(`typed last ${failing}`);
    const { promise, resolve } = deferred();
    if (failing) threadRows.failNext = true;
    else threadRows.afterWrite = () => promise;
    const saving = page.copy().catch(() => undefined);
    while (failing ? threadRows.failNext : threadRows.afterWrite) await turns();
    await turns();
    const resent = () => [...browser.store.values()].some((value) => value.includes(`typed last ${failing}`));
    const before = resent();
    browser.fireWindowEvent("pagehide", {});
    const after = resent();
    resolve();
    await saving;
    assert.deepEqual([before, after], [false, true]);
  });
}

test("a change that failed to save as the tab was hidden is in a copy made after coming back", async () => {
  const page = await startCompare();
  page.makeRows();
  page.type("typed before hiding");
  hideWhileOffline();
  await page.copy();
  assert.equal(row().systemPrompt, "typed before hiding");
});

test("a copy is refused while the change before it cannot be saved", async () => {
  const page = await startCompare();
  page.makeRows();
  page.type(FRENCH);
  threadRows.failNext = PANES[0];
  await assert.rejects(page.copy(), /could not be saved/);
  await page.copy();
  assert.equal(row().systemPrompt, FRENCH);
});

test("a change whose save failed outlives one from another tab, and is saved with the next try", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  page.makeRows();
  await settle();
  page.type("typed here");
  threadRows.failNext = true;
  for (let tries = 0; tries < 2; tries += 1) {
    await page.refresh();
    assert.equal(page.shown()[0], "typed here");
  }
  assert.deepEqual(inRows("systemPrompt"), ["typed here", "typed here"]);
});

const LIMITED = { maxTokens: 512, compare: { preset: "Default", changed: ["maxTokens"] } };
const adoptFork = (page: Page) => page.compare.adoptChatMaxTokens("fork", LIMITED as never);
const startFork = async () => {
  const page = await start();
  threadRows.rows.set("fork", LIMITED);
  page.newChat().setActiveThreadId("fork");
  return page;
};
const sentInFork = (page: Page) => page.compare.withCompareSettings(page.newChat(), undefined, undefined, "fork").params;

test("a prompt queued in a fork keeps the Max Tokens it was queued with", async () => {
  const page = await startFork();
  adoptFork(page);
  const queued = snapshotQueuedChatRunSettings(page.compare.withChatMaxTokens(page.newChat(), "fork") as never);
  assert.ok(page.compare.chatOwnedSamplingKeys().includes("maxTokens"), "a model loaded for it leaves the limit");
  page.slide("maxTokens", 700);
  assert.deepEqual([queued.params.maxTokens, page.limit()], [512, 700]);
  assert.ok(!page.compare.chatOwnedSamplingKeys().includes("maxTokens"));
});

test("a fork's old Max Tokens is cleared before a copy, also when clearing it failed as the tab was hidden", async () => {
  const page = await startFork();
  adoptFork(page);
  await settle();
  page.slide("maxTokens", 700);
  hideWhileOffline();
  await settle();
  assert.equal(row("fork").maxTokens, 512);
  await page.copy("fork");
  assert.equal(row("fork").maxTokens, null);
});

test("Max Tokens changed in a fork before it was first read is not undone by that read", async () => {
  const page = await startFork();
  page.chat.beginThreadScopedPairing("fork");
  page.slide("maxTokens", 700);
  adoptFork(page);
  assert.deepEqual([sentInFork(page).maxTokens, page.limit()], [700, 700]);
  await settle();
  assert.equal(row("fork").maxTokens, null);
});

const openFork = (page: Page, from: string) => {
  const settings = structuredClone(row(from));
  threadRows.rows.set("fork", settings);
  page.compare.adoptChatMaxTokens("fork", settings);
  toChat(page, "fork", sanitizeThreadScopedSettings(settings));
};

test("a chat forked from either pane has every setting the Compare ran with, Max Tokens too", async () => {
  const page = await startCompare();
  page.makeRows();
  const set = {
    systemPrompt: FRENCH, temperature: 0.2, topP: 0.4, topK: 11, minP: 0.2,
    repetitionPenalty: 1.2, presencePenalty: 0.6, seed: 7, maxTokens: 512,
  };
  const among = (params: Params) => Object.fromEntries(Object.keys(set).map((key) => [key, params[key as keyof Params]]));
  for (const [key, value] of Object.entries(set)) page.slide(key as keyof Params, value);
  ask(page);
  // As the menu does: each pane has a write of its own, and a fork waits only for the one it copies.
  for (const pane of PANES) await page.copy(pane);
  page.closeCompare();
  for (const pane of PANES) {
    openFork(page, pane);
    assert.deepEqual([among(sentInFork(page)), among(page.panel().params)], [set, set], pane);
    toChat(page, null);
    assert.deepEqual([...page.shown(), page.limit()], ["house rules", 1, WINDOW[B]], "New chat keeps its own");
  }

  openFork(page, PANES[0]);
  page.slide("topP", 0.3);
  assert.deepEqual([sentInFork(page).topP, sentInFork(page).maxTokens], [0.3, 512]);
  assert.equal(page.newChat().params.maxTokens, WINDOW[B], "another slider does not move New chat's Max Tokens");
  page.slide("maxTokens", 700);
  assert.deepEqual([sentInFork(page).maxTokens, page.limit()], [700, 700]);
  await settle();
  assert.equal(row("fork").maxTokens, null);
});

test("a fork keeps the Max Tokens of a preset its Compare was on", async () => {
  const page = await start();
  makeCreative(page);
  page.pick("Creative");
  page.openCompare();
  page.type(FRENCH);
  page.makeRows();
  page.runs();
  await page.copy();
  page.closeCompare();
  page.slide("maxTokens", 2048);
  openFork(page, PANES[0]);
  const { systemPrompt, temperature, maxTokens } = sentInFork(page);
  assert.deepEqual([systemPrompt, temperature, maxTokens], [FRENCH, CREATIVE.temperature, CREATIVE.maxTokens]);
});

test("a fork leaves alone what the Compare did not change, and copies a change made just before it", async () => {
  const page = await startCompare();
  page.makeRows();
  page.heat(0.2);
  page.runs();
  await page.copy();
  page.closeCompare();
  assert.equal(row().temperature, 0.2, "without waiting for the save");
  page.slide("maxTokens", 99);
  openFork(page, PANES[0]);
  assert.deepEqual([sentInFork(page).temperature, sentInFork(page).maxTokens], [0.2, 99]);
});

test("what was set is still in this tab when the first question could not make its row", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  assert.equal(page.compare.compareSettingsForRow("pair", PANES[0])?.systemPrompt, FRENCH);
  const reloaded = await reopen();
  assert.equal(reloaded.shown()[0], FRENCH);
  reloaded.compare.compareSettingsForRow("pair", PANES[0]);
  threadRows.failNext = true;
  reloaded.type("typed after it failed");
  assert.equal((await reopen()).shown()[0], "typed after it failed");
});

test("what is set before the first question survives a reload, for that Compare only", async () => {
  const page = await startCompare();
  assert.equal(session.size, 0, "a Compare nobody changed leaves nothing");
  page.type(FRENCH);
  page.heat(0.25);

  const reloaded = await open();
  reloaded.openCompare("other");
  assert.deepEqual(reloaded.shown(), ["house rules", 0.7]);
  reloaded.openCompare();
  assert.deepEqual([reloaded.shown(), reloaded.sent()], [[FRENCH, 0.25], [FRENCH, 0.25]]);
  reloaded.closeCompare();
  assert.deepEqual(reloaded.shown(), ["house rules", 0.7]);
  await settle();
  assert.ok(!written().includes(FRENCH), "only this tab's session holds it");
  assert.equal(session.size, 1);

  reloaded.openCompare();
  reloaded.makeRows();
  assert.equal(session.size, 0, "its rows keep it from the first question on");
  assert.equal(row(PANES[1]).systemPrompt, FRENCH);
});

const everything = (page: Page) => {
  const { temperature, topP, topK, minP, repetitionPenalty, presencePenalty, seed, systemPrompt, systemVariables, maxTokens } =
    page.runs();
  const { params } = page.panel();
  assert.deepEqual(
    [params.temperature, params.topK, params.systemPrompt, params.maxTokens],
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
    const page = await start();
    page.type("only for A");
    page.load(B);
    page.heat(1.5);
    page.type("");
    page.load(A);
    await settle();
    page.openCompare();
    set(page);
    const lastUsed: Record<string, unknown> = {};
    const askEach = () => {
      for (const model of [A, B]) {
        page.load(model);
        lastUsed[model] = everything(page);
      }
    };
    askEach();
    page.makeRows();
    askEach();
    const name = page.preset();
    page.closeCompare();
    makeCreative(page);
    page.pick("Creative");
    page.load(A);
    page.slide("topK", 7);
    page.slide("maxTokens", 99);
    await settle();
    const newChat = [...page.preset(), page.panel().params.topK];

    for (const [where, now] of [["here", page], ["after a reload", await open()]] as const) {
      now.openCompare();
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
  const page = await start();
  page.type("only for A");
  page.openCompare();
  page.heat(0.2);
  page.closeCompare();
  makeCreative(page);
  page.pick("Creative");
  await settle();
  for (const now of [page, await open()]) {
    now.openCompare();
    for (const model of [A, B]) {
      now.load(model);
      assert.deepEqual([...now.sent(), now.runs().topK], ["only for A", 0.2, TOP_K[model]], model);
    }
    assert.equal(now.preset()[0], "Default");
  }
});

test("a Compare changed after it ran, but not asked again, keeps the rest as it was then", async () => {
  const page = await start();
  page.type("only for A");
  page.load(B);
  page.type("only for B");
  page.load(A);
  page.openCompare();
  page.makeRows();
  ask(page, [B, A]);
  page.heat(0.2);
  await settle();
  page.closeCompare();
  page.type("typed later in New chat");
  page.slide("topK", 7);
  page.load(B);
  page.type("later for B too");
  await settle();
  for (const now of [page, await open()]) {
    now.openCompare();
    for (const [model, prompt] of [[A, "only for A"], [B, "only for B"]] as const) {
      now.load(model);
      assert.deepEqual([...now.sent(), now.runs().topK], [prompt, 0.2, TOP_K[model]]);
    }
  }
});

test("a model new to a changed Compare gets its own settings, not another preset's", async () => {
  const page = await startCompare();
  page.heat(0.2);
  page.makeRows();
  page.runs();
  await settle();
  page.closeCompare();
  makeCreative(page);
  page.pick("Creative");
  await settle();
  const reloaded = await reopen();
  reloaded.load(B);
  assert.deepEqual([...reloaded.sent(), reloaded.runs().topK], ["", 0.2, TOP_K[B]]);
});

test("two connected models keep what they last ran with", async () => {
  const page = await start();
  const connected = ["external::box::one", "external::box::two"];
  const go = (model: string) => page.newChat().setCheckpoint(model, null);
  const runEach = () =>
    connected.map((model) => {
      go(model);
      return everything(page);
    });
  go(connected[0]);
  page.type("for one");
  page.openCompare();
  page.slide("seed", 7);
  const ran = runEach();
  page.closeCompare();
  makeCreative(page);
  page.pick("Creative");
  page.openCompare();
  assert.deepEqual(runEach(), ran);
});

const changeWhileLoading = async (change: (page: Page) => void) => {
  const before = await startCompare();
  before.type(FRENCH);
  before.heat(0.2);
  before.makeRows();
  before.runs();
  await settle();
  before.closeCompare();
  const page = await open();
  makeCreative(page);
  page.compare.openCompareSettings("pair");
  change(page);
  return page;
};

test("a change made while a saved Compare is still loading is that Compare's", async () => {
  const page = await changeWhileLoading(({ heat }) => heat(0.55));
  assert.equal(page.shown()[1], 0.55);
  assert.equal(page.newChat().params.temperature, 0.7, "not New chat's");
  page.readRows();
  assert.deepEqual([page.shown(), page.sent()], [[FRENCH, 0.55], [FRENCH, 0.55]]);
  await settle();
  assert.equal(row(PANES[1]).temperature, 0.55);
  page.closeCompare();
  assert.deepEqual(page.shown(), ["house rules", 0.7]);
  assert.notEqual(saved().inferenceParams?.temperature, 0.55, "nor the saved defaults'");
});

test("so is one made when the Compare is left or reloaded before it has loaded", async () => {
  const left = await changeWhileLoading(({ heat }) => heat(0.55));
  left.closeCompare();
  left.readRows();
  await settle();
  assert.equal(row().temperature, 0.55);
  assert.deepEqual(left.shown(), ["house rules", 0.7]);

  await changeWhileLoading(({ type }) => type("typed early"));
  assert.deepEqual((await reopen()).shown(), ["typed early", 0.2]);
  assert.equal(session.size, 0);
});

test("a preset or Reset during loading counts as well, and the rest stays as saved", async () => {
  const page = await changeWhileLoading(({ pick }) => pick("Creative"));
  page.readRows();
  assert.deepEqual(page.now(), ["Creative", "custom", CREATIVE.systemPrompt, 1.3]);
  page.closeCompare();
  assert.deepEqual(page.now(), ["Default", "builtin-default", "house rules", 0.7]);

  const reset = await changeWhileLoading((loading) => loading.reset());
  reset.readRows();
  assert.deepEqual(reset.shown(), [FRENCH, 0.7]);
});

test("a change made while a Compare opens from a chat does not bring that chat's settings along", async () => {
  const page = await start();
  saveElsewhere({});
  toChat(page, "chat", { systemPrompt: "the chat's", topK: 3, seed: 9 });
  page.compare.openCompareSettings("pair");
  page.heat(0.55);
  page.readRows();
  toChat(page, null);
  const { topK, seed } = page.runs();
  assert.deepEqual([...page.sent(), topK, seed ?? null], ["house rules", 0.55, TOP_K[A], null]);
});

test("only the prompt changed after a reload keeps what each side ran with", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  page.makeRows();
  ask(page);
  await settle();
  const reloaded = await reopen();
  reloaded.type("typed later");
  await settle();
  assert.deepEqual(inRows("systemPrompt"), ["typed later", "typed later"]);
  assert.deepEqual(
    [inRows("temperature"), inRows("topK"), inRows("temperatureEdited")],
    [[0.7, 1], [20, 64], [false, false]],
  );
});

test("a Compare restored from an export has its settings back, without its prompt", async () => {
  const page = await startCompare();
  page.type(FRENCH);
  page.heat(0.2);
  page.slide("seed", 7);
  page.slide("maxTokens", 512);
  page.makeRows();
  const ran = ask(page);
  await settle();
  const threads = PANES.map((id, index) => ({
    id, title: "pair", modelType: `model${index + 1}`, pairId: "pair", settings: row(id),
  }));
  const restored = studioBackupToConversations({ version: 1, messages: [], threads }, "Imported");
  restored.forEach(({ thread }, index) => threadRows.rows.set(PANES[index], { ...thread?.settings }));
  const imported = await reopen();
  ask(imported).forEach(({ temperature, seed, maxTokens, topK, systemPrompt }, index) =>
    assert.deepEqual([temperature, seed, maxTokens, topK, systemPrompt], [0.2, 7, 512, ran[index].topK, "house rules"]),
  );
  assert.equal(imported.shown()[1], 0.2);
});

test("an imported Compare does not take the prompt of a preset that has its preset's name here", async () => {
  const page = await start();
  makeCreative(page);
  page.openCompare();
  page.pick("Creative");
  page.makeRows();
  page.runs();
  await settle();
  saveElsewhere({ systemPrompt: undefined, systemVariables: undefined });
  const imported = await reopen();
  for (const model of [A, B]) {
    imported.load(model);
    assert.deepEqual(imported.sent(), ["house rules", CREATIVE.temperature], model);
  }
});

test("Search, Tools and the approval level set in a Compare still move the defaults", async () => {
  const page = await startCompare();
  page.panel().setToolsEnabled(false);
  page.panel().setPermissionMode("ask");
  page.closeCompare();
  assert.deepEqual([page.panel().toolsEnabled, page.panel().permissionMode], [false, "ask"]);
  await settle();
  assert.ok(settingsHttp.puts.some((put) => put.toolsEnabled === false));
});

test("Run settings, a Compare's rows, runs and copies all use its settings", () => {
  assert.match(readSrc("features/chat/chat-settings-sheet.tsx"), /useRunSettingsStore as useChatRuntimeStore/);
  const provider = readSrc("features/chat/runtime-provider.tsx");
  assert.match(provider, /settings \?\? \(pairId \? compareSettingsForRow\(pairId, threadId, modelType\) : undefined\)/);
  assert.match(provider, /await saveStoredChatThread\(record\);\s*if \(pairId\) compareRowSaved\(pairId\);/);
  // A read that never ends would leave the Compare blank, without its Retry.
  assert.match(readSrc("features/chat/chat-page.tsx"), /getStoredChatThreadReadResult\(id, \{ bounded: true \}\)/);
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /withComparePaneQwenSampling\([^;]*;\s*if \(!queuedRunSettings \|\| options\.pairId\)\s*runtime = withCompareSettings\(runtime, options\.pairId, comparePane, resolvedThreadId\);/);
  for (const file of ["components/assistant-ui/thread.tsx", "features/chat/components/chat-row-menu.ts", "features/chat/prompt-storage/prompt-storage-dialog.tsx"])
    assert.match(readSrc(file), /import \{[^}]*settleThreadScopedSettingsForCopy[^}]*\} from "[^"]*compare-settings-store"/, file);
});

type Side = Parameters<Compare["setCompareThinking"]>[1];
const SIDES: readonly Side[] = ["model1", "model2"];
const withDefault = (page: Page, reasoningEnabled: boolean) => {
  useCompareReasoningStore.setState({ byPair: {}, capsByPane: {} });
  page.load(QWEN35);
  think(page, reasoningEnabled);
  return page;
};
const choose = (page: Page, pairId: string, side: Side, enabled: boolean) =>
  page.compare.setCompareThinking(pairId, side, { enabled });
const openSides = (page: Page, pairId: string, sides = SIDES) => {
  page.compare.openCompareSettings(pairId);
  page.compare.adoptCompareSettings(pairId, sides.flatMap((pane) => {
    const settings = threadRows.rows.get(`${pairId}-${pane}`);
    return settings ? [{ id: `${pairId}-${pane}`, modelId: QWEN35, pane, settings }] : [];
  }));
};
const askSides = (page: Page, pairId: string, sides = SIDES) => {
  for (const pane of sides) {
    const id = `${pairId}-${pane}`;
    if (!threadRows.rows.has(id)) threadRows.rows.set(id, { ...page.compare.compareSettingsForRow(pairId, id, pane) });
  }
  page.compare.compareRowSaved(pairId);
  return sides.map((pane) => {
    const run = withComparePaneReasoning(page.newChat(), pane, pairId);
    page.compare.withCompareSettings(run, pairId, pane, `${pairId}-${pane}`);
    return run.reasoningEnabled;
  });
};
const savedThinking = (pairId: string, key = "reasoningEnabled", sides = SIDES) =>
  sides.map((side) => row(`${pairId}-${side}`)[key]);

for (const sides of [SIDES, ["base", "lora"] as const]) {
  test(`two Compares set the opposite way round keep their sides, also after a reload (${sides.join(", ")})`, async () => {
    const page = withDefault(await start(), true);
    openSides(page, "first", sides);
    choose(page, "first", sides[1], false);
    assert.deepEqual(askSides(page, "first", sides), [true, false], "chosen before the first question");
    openSides(page, "second", sides);
    assert.deepEqual(askSides(page, "second", sides), [true, true], "a new Compare starts on New chat's");
    choose(page, "second", sides[0], false);
    choose(page, "second", sides[1], true);
    assert.deepEqual(askSides(page, "second", sides), [false, true]);
    openSides(page, "first", sides);
    assert.deepEqual(askSides(page, "first", sides), [true, false]);
    await settle();

    for (const on of [true, false]) {
      const reloaded = withDefault(await open(), on);
      openSides(reloaded, "first", sides);
      assert.deepEqual(askSides(reloaded, "first", sides), [true, false], `New chat ${on}`);
      openSides(reloaded, "second", sides);
      assert.deepEqual(askSides(reloaded, "second", sides), [false, true], `New chat ${on}`);
      openSides(reloaded, "third", sides);
      assert.deepEqual(askSides(reloaded, "third", sides), [on, on]);
      threadRows.rows.delete(`third-${sides[0]}`);
      threadRows.rows.delete(`third-${sides[1]}`);
      await settle();
    }
  });
}

test("once one side is set, the other keeps what it ran with when New chat's Thinking changes", async () => {
  const page = withDefault(await start(), true);
  for (const pairId of ["before", "after", "plain"]) openSides(page, pairId);
  choose(page, "before", "model2", false);
  for (const pairId of ["before", "after", "plain"]) askSides(page, pairId);
  useCompareReasoningStore.getState().setModel("model1", QWEN35);
  choose(page, "after", "model2", false);
  await settle();
  assert.deepEqual(["before", "after", "plain"].map((pairId) => savedThinking(pairId)), [
    [true, false],
    [true, false],
    [undefined, undefined],
  ]);
  for (const here of [page, withDefault(await open(), false)]) {
    think(here, false);
    for (const pairId of ["before", "after", "plain"]) openSides(here, pairId);
    assert.deepEqual([askSides(here, "before"), askSides(here, "after")], [[true, false], [true, false]]);
    assert.deepEqual(askSides(here, "plain"), [false, false], "nothing was chosen there");
  }
});

test("the side left alone keeps the thinking its own model ran with, not that of the model loaded last", async () => {
  const page = await start();
  useCompareReasoningStore.setState({ byPair: {}, capsByPane: {} });
  const CLOUD = { model1: "external::cloud::high", model2: "external::cloud::low" } as const;
  const EFFORT = { model1: "high", model2: "low" } as const;
  const load = (side: "model1" | "model2") => {
    const caps = {
      supportsReasoning: true, reasoningAlwaysOn: false, reasoningStyle: "reasoning_effort",
      supportsReasoningOff: true, reasoningEffortLevels: ["low", "medium", "high"],
    } as const;
    page.newChat().setCheckpoint(CLOUD[side], null, { pickedInChat: true });
    page.chat.useChatRuntimeStore.setState({ ...caps, reasoningEnabled: side === "model1", reasoningEffort: EFFORT[side] });
    useCompareReasoningStore.getState().setModel(side, CLOUD[side]);
  };
  const askBoth = (pairId: string) =>
    (["model1", "model2"] as const).forEach((side) => {
      load(side);
      askSides(page, pairId, [side]);
    });
  const editRight = (pairId: string) =>
    page.compare.setCompareThinking(pairId, "model2", { enabled: true, effort: "medium" });

  for (const pairId of ["ran", "moved", "switched"]) openSides(page, pairId);
  askBoth("ran");
  editRight("ran");
  await settle();
  assert.deepEqual([savedThinking("ran"), savedThinking("ran", "reasoningEffort")], [[true, true], ["high", "medium"]]);

  for (const side of SIDES) threadRows.rows.set(`unrun-${side}`, {});
  page.compare.adoptCompareSettings("unrun", (["model1", "model2"] as const).map((pane) => (
    { id: `unrun-${pane}`, modelId: CLOUD[pane], pane, settings: {} }
  )));
  editRight("unrun");
  await settle();
  assert.deepEqual(savedThinking("unrun", "reasoningEffort"), [undefined, "medium"], "not known until it runs");
  askBoth("unrun");
  await settle();
  assert.deepEqual(savedThinking("unrun", "reasoningEffort"), ["high", "medium"]);

  askBoth("moved");
  page.newChat().setReasoningEnabled(true);
  page.newChat().setReasoningEnabled(false);
  editRight("moved");
  await settle();
  assert.deepEqual(savedThinking("moved"), [undefined, true], "New chat's Thinking was changed after it ran");

  askBoth("switched");
  useCompareReasoningStore.getState().setModel("model1", "external::cloud::other");
  editRight("switched");
  await settle();
  assert.deepEqual(savedThinking("switched", "reasoningEffort"), [undefined, "medium"], "another model was picked");
});

test("asking in a Compare nobody changed saves nothing, and an old one opens on New chat's Thinking", async () => {
  const page = withDefault(await start(), false);
  for (const side of SIDES) threadRows.rows.set(`old-${side}`, {});
  openSides(page, "old");
  assert.deepEqual(askSides(page, "old"), [false, false]);
  await settle();
  assert.equal(threadRows.writes.length, 0);
});

test("a side's thinking level is kept, and a model that always thinks or never does saves no switch", async () => {
  const page = withDefault(await start(), true);
  const levels = (reasoningStyle: string, supportsReasoningOff: boolean) =>
    page.chat.useChatRuntimeStore.setState({
      supportsReasoning: true, reasoningEffort: "medium", reasoningStyle, supportsReasoningOff,
    } as never);
  const asks = (pairId: string) => {
    openSides(page, pairId);
    page.compare.setCompareThinking(pairId, "model2", { enabled: true, effort: "high" });
    askSides(page, pairId);
  };
  levels("enable_thinking_effort", true);
  asks("levels");
  levels("reasoning_effort", false);
  asks("locked");
  page.chat.useChatRuntimeStore.setState({ supportsReasoning: false });
  asks("never");
  page.chat.useChatRuntimeStore.setState({ supportsReasoning: true, reasoningAlwaysOn: true });
  asks("always");
  await settle();
  const all = (key: string) => ["levels", "locked", "never", "always"].map((pairId) => savedThinking(pairId, key)[0]);
  assert.deepEqual(all("reasoningEffort"), ["medium", "medium", undefined, "medium"]);
  assert.deepEqual(all("reasoningEnabled"), [true, undefined, undefined, undefined]);

  const reloaded = withDefault(await open(), false);
  openSides(reloaded, "levels");
  assert.deepEqual(
    SIDES.map((side) => withComparePaneReasoning(reloaded.newChat(), side, "levels").reasoningEffort),
    ["medium", "high"],
  );
});

test("thinking chosen before the first question survives a reload, for that Compare only", async () => {
  const page = withDefault(await start(), true);
  openSides(page, "unasked");
  choose(page, "unasked", "model2", false);
  const reloaded = withDefault(await open(), true);
  openSides(reloaded, "other");
  assert.deepEqual(askSides(reloaded, "other"), [true, true]);
  reloaded.compare.openCompareSettings("unasked");
  reloaded.heat(0.3);
  openSides(reloaded, "unasked");
  assert.equal(reloaded.shown()[1], 0.3);
  assert.deepEqual(askSides(reloaded, "unasked"), [true, false]);
  assert.equal(session.size, 0, "its rows keep it from the first question on");
  await settle();
  assert.deepEqual([savedThinking("unasked"), savedThinking("unasked", "temperature")], [[true, false], [0.3, 0.3]]);
});

test("settings changed before the Compare was read outlive a reload when thinking is chosen after them", async () => {
  const page = withDefault(await start(), true);
  page.compare.openCompareSettings("unread");
  page.type(FRENCH);
  page.heat(0.3);
  choose(page, "unread", "model2", false);
  const reloaded = withDefault(await open(), true);
  openSides(reloaded, "unread");
  assert.deepEqual(reloaded.shown(), [FRENCH, 0.3]);
  assert.deepEqual(askSides(reloaded, "unread"), [true, false]);
});

test("an older thread for the same pane cannot supply or receive its thinking", async () => {
  const page = withDefault(await start(), true);
  for (const pane of ["model1", "lora"] as const) {
    const active = { id: "current", pane, settings: { reasoningEnabled: false } };
    const older = { id: "older", pane, settings: { reasoningEnabled: true } };
    for (const { id, settings } of [active, older]) threadRows.rows.set(id, settings);
    page.compare.adoptCompareSettings(pane, [active, older]);
    await page.compare.refreshCompareSettings(pane);
    assert.equal(withComparePaneReasoning(page.newChat(), pane, pane).reasoningEnabled, false);
    page.compare.setCompareThinking(pane, pane, { effort: "high" });
    await settle();
    assert.equal(row("current").reasoningEffort, "high");
    assert.deepEqual(row("older"), { reasoningEnabled: true });
  }
});

test("thinking chosen in another tab arrives here, but not over a newer choice", async () => {
  const page = withDefault(await start(), true);
  openSides(page, "tabs");
  choose(page, "tabs", "model2", false);
  askSides(page, "tabs");
  await settle();
  const elsewhere = (on: boolean) =>
    SIDES.forEach((side) => threadRows.rows.set(`tabs-${side}`, { ...row(`tabs-${side}`), reasoningEnabled: on }));
  elsewhere(true);
  await page.compare.refreshCompareSettings("tabs");
  assert.deepEqual(askSides(page, "tabs"), [true, true]);
  choose(page, "tabs", "model2", false);
  await settle();
  assert.deepEqual(savedThinking("tabs"), [true, false]);

  threadRows.duringRead = async () => choose(page, "tabs", "model1", false);
  elsewhere(true);
  await page.compare.refreshCompareSettings("tabs");
  assert.equal(askSides(page, "tabs")[0], false);
});

test("thinking chosen just before a copy, or as the page goes, is saved", async () => {
  const page = withDefault(await start(), true);
  openSides(page, "last");
  askSides(page, "last");
  choose(page, "last", "model1", false);
  await page.copy("last-model1");
  assert.equal(row("last-model1").reasoningEnabled, false);
  choose(page, "last", "model2", false);
  browser.fireWindowEvent("pagehide", {});
  const [, sent] = [...browser.store].find(([, value]) => value.includes("last-model2")) ?? [];
  assert.equal(JSON.parse(sent ?? "{}")["last-model2"].settingsPatch.reasoningEnabled, false);
  await settle();
  useCompareReasoningStore.setState({ byPair: {}, capsByPane: {} });
});
