// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import * as zustand from "zustand";
import * as languages from "../src/features/translate/languages.ts";
import * as models from "../src/features/translate/models.ts";
import * as history from "../src/features/translate/translate-history.ts";
import * as text from "../src/features/translate/translate-text.ts";
import * as settings from "../src/features/translate/translate-settings.ts";
import * as accountTransition from "../src/lib/account-transition.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { keepUnchanged } from "../src/lib/keep-unchanged.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { store: storage, storage: storageFake, fireWindowEvent } = installLocalStorageFake();
const clipboard: string[] = [];
Object.defineProperty(globalThis, "navigator", {
  value: {
    languages: ["en-US"],
    clipboard: { writeText: async (value: string) => void clipboard.push(value) },
  },
  configurable: true,
});

class TranslateRunError extends Error {}
let reply = (input: string) => `FR:${input}`;
type RunOptions = {
  text: string;
  sampling?: Record<string, number>;
  signal: AbortSignal;
  onOutput: (text: string) => void;
};
const answer = async (options: RunOptions) => ({
  output: reply(options.text),
  model: "Hy-MT2 1.8B",
});
let runner: (
  options: RunOptions,
) => Promise<{ output: string; model: string }> = answer;
const streaming = (options: RunOptions) => {
  options.onOutput("partial text");
  return new Promise<never>((_, reject) => {
    options.signal.addEventListener("abort", () =>
      reject(new DOMException("Aborted", "AbortError")),
    );
  });
};
const settle = () => new Promise((resolve) => setTimeout(resolve, 60));

type Entry = history.TranslateHistoryEntry;
let accountPending = false;
const makeEntry = (id: string, at: number, source = "Hi"): Entry => ({
  id, at, source, output: `FR:${source}`, target: "fr", from: "en", model: null,
});
const server = {
  entries: [] as Entry[], fail: false, calls: 0, lastRemoves: [] as string[], capTo: Infinity,
  hook: null as ((op: string) => Promise<void> | void) | null,
  async answer(op: string, change: (entries: Entry[]) => Entry[]) {
    server.calls += 1;
    await server.hook?.(op);
    if (server.fail) throw new Error("offline");
    server.entries = change(server.entries).sort((a, b) => b.at - a.at);
    return structuredClone(server.entries);
  },
};
const historyApi = {
  loadTranslateHistory: () => server.answer("load", (e) => e),
  addTranslateHistory: (entry: Entry, removes: string[]) => ((server.lastRemoves = removes),
    server.answer("add", (e) => ((n) => (n.length > server.capTo ? e : n))([entry, ...e.filter((i) => !removes.includes(i.id))]))),
  importTranslateHistory: (added: Entry[]) =>
    server.answer("import", (e) => [...e.filter((i) => !added.some((a) => a.id === i.id)), ...added]),
  removeTranslateHistory: (id: string) => server.answer("remove", (e) => e.filter((i) => i.id !== id)),
  clearTranslateHistory: (ids: string[]) =>
    server.answer("clear", (e) => e.filter((i) => !ids.includes(i.id))),
  loadTranslateModel: async () => {
    const translate = structuredClone(shared.translate);
    await shared.hook?.();
    return translate;
  },
  saveTranslateModel: async (translate: unknown) => {
    if (shared.failSave) throw new Error("offline");
    shared.saves.push(structuredClone(translate));
    shared.translate = structuredClone(translate);
  },
};
const shared = { translate: null as unknown, saves: [] as unknown[], hook: null as (() => unknown) | null, failSave: false };
const sources = () => state().history.map((entry: Entry) => entry.source);

type Store = {
  getState: () => Record<string, any>;
  setState: (state: Record<string, unknown>) => void;
};
const loadStore = () => loadWithStubs<{
  useTranslateStore: Store;
  AUTO_SOURCE: string;
  translationIsStale: (state: Record<string, any>) => boolean;
}>(new URL("../src/features/translate/translate-store.ts", import.meta.url), {
  zustand,
  "@/lib/account-transition": { ...accountTransition, accountTransitionPending: () => accountPending },
  "./languages": languages,
  "./models": models,
  "./translate-history": history,
  "./history-api": historyApi,
  "./translate-text": text,
  "./translate-settings": settings,
  "@/lib/api-base": { isTauri: false },
  "@/lib/copy-to-clipboard": { copyToClipboard: async () => false },
  "@/lib/keep-unchanged": { keepUnchanged },
  "./translate-runner": {
    TranslateRunError,
    runTranslation: (options: RunOptions) => runner(options),
  },
});
const { useTranslateStore, AUTO_SOURCE, translationIsStale } = loadStore();

const state = () => useTranslateStore.getState();

beforeEach(() => {
  storage.clear();
  accountPending = false;
  Object.assign(server, { entries: [], fail: false, calls: 0, lastRemoves: [], hook: null, capTo: Infinity });
  reply = (input) => `FR:${input}`;
  runner = answer;
  useTranslateStore.setState({
    source: "",
    output: "",
    result: null,
    attempt: null,
    error: null,
    phase: null,
    history: [],
    historyUnsaved: false,
    clipped: false,
    readyModels: [],
  });
  state().setPrefs({ from: "en", target: "fr", saveHistory: true });
});

const gemma = { id: "unsloth/gemma-4-26B-A4B-it-GGUF", name: "Gemma 4 26B", variant: "UD-Q4_K_XL", sizeBytes: 1 };
const resetModel = async () => {
  state().setPrefs({ modelId: models.DEFAULT_TRANSLATE_MODEL, customModel: null });
  await settle();
  Object.assign(shared, { translate: null, saves: [], hook: null, failSave: false });
};

test("a device adopts the Translate model picked on another device without sending it back", async () => {
  await resetModel();
  shared.translate = { modelId: models.CUSTOM_TRANSLATE_MODEL, customModel: gemma };
  await state().syncModel();
  assert.equal(state().prefs.modelId, models.CUSTOM_TRANSLATE_MODEL);
  assert.deepEqual(state().prefs.customModel, gemma);
  assert.deepEqual(shared.saves, []);
  shared.translate = { modelId: models.CHAT_TRANSLATE_MODEL, customModel: null };
  await state().syncModel();
  assert.equal(state().prefs.modelId, models.CUSTOM_TRANSLATE_MODEL, "an unusable record is ignored");
});

test("picking a Translate model shares it, and the first device with a pick seeds the account", async () => {
  await resetModel();
  state().setPrefs({ target: "de" });
  await state().syncModel();
  await settle();
  assert.deepEqual(shared.saves, [], "languages and the default model stay on this device");
  state().setPrefs({ modelId: models.CUSTOM_TRANSLATE_MODEL, customModel: gemma });
  await settle();
  assert.deepEqual(shared.saves, [{ modelId: models.CUSTOM_TRANSLATE_MODEL, customModel: gemma }]);
  Object.assign(shared, { translate: null, saves: [] });
  await state().syncModel();
  assert.deepEqual(shared.translate, { modelId: models.CUSTOM_TRANSLATE_MODEL, customModel: gemma });
});

test("Copy after translating puts the finished result on the clipboard", async () => {
  clipboard.length = 0;
  state().setPrefs({ autoCopy: true });
  state().setSource("Hello");
  await state().translate();
  await settle();
  assert.deepEqual(clipboard, ["FR:Hello"]);
  assert.equal(state().autoCopies > 0, true);
  state().setPrefs({ autoCopy: false });
  state().setSource("Hello again");
  await state().translate();
  await settle();
  assert.deepEqual(clipboard, ["FR:Hello"]);
});

test("a result from other sampling reads as stale and is not the current attempt", async () => {
  state().setSource("Hello");
  await state().translate();
  assert.equal(translationIsStale(state()), false);
  state().setPrefs({ temperature: 0.3 });
  assert.equal(translationIsStale(state()), true);
  assert.notEqual(state().attempt.sampling, JSON.stringify({ temperature: 0.3 }));
  state().setPrefs({ temperature: null });
  assert.equal(translationIsStale(state()), false);
});

test("history keeps runs with other sampling apart and restores their sampling", async () => {
  state().setSource("Sampling");
  state().setPrefs({ temperature: 0.3 });
  await state().translate();
  await settle();
  state().setPrefs({ temperature: null });
  await state().translate();
  await settle();
  const entries = state().history.filter((entry: Entry) => entry.source === "Sampling");
  assert.equal(entries.length, 2);
  const tuned = entries.find((entry: Entry) => entry.settings?.includes("0.3"));
  state().restore(tuned);
  assert.equal(state().prefs.temperature, 0.3);
  state().restore(entries.find((entry: Entry) => entry !== tuned));
  assert.equal(state().prefs.temperature, null);
});

test("temperature and top-p overrides reach the run only when set", async () => {
  const seen: (Record<string, number> | undefined)[] = [];
  runner = async (options) => {
    seen.push(options.sampling);
    return answer(options);
  };
  state().setSource("Hello");
  await state().translate();
  state().setPrefs({ temperature: 0.2, topP: 0.9 });
  await state().translate();
  state().setPrefs({ temperature: null, topP: null });
  assert.deepEqual(seen, [{}, { temperature: 0.2, top_p: 0.9 }]);
});

test("swap moves a current translation into the text box", async () => {
  state().setSource("Hello");
  await state().translate();
  state().swap();
  assert.equal(state().source, "FR:Hello");
  assert.equal(state().prefs.from, "fr");
  assert.equal(state().prefs.target, "en");
});

test("language tabs keep their order when one is picked and take a new language at the front", () => {
  state().setPrefs({ target: "fr", recentTargets: ["fr", "de", "es"] });
  state().setTarget("es");
  assert.deepEqual(state().prefs.recentTargets, ["fr", "de", "es"]);
  state().setTarget("ja");
  assert.deepEqual(state().prefs.recentTargets, ["ja", "fr", "de"]);
  state().setPrefs({ from: AUTO_SOURCE, recentSources: [] });
  state().setFrom("en");
  state().setFrom(AUTO_SOURCE);
  assert.deepEqual(state().prefs.recentSources, ["en"]);
  assert.equal(state().prefs.from, AUTO_SOURCE);
});

test("picking Detect language keeps a source tab that was never saved as recent", () => {
  state().setPrefs({ from: "ja", recentSources: [] });
  state().setFrom(AUTO_SOURCE);
  assert.deepEqual(state().prefs.recentSources, ["ja"]);
});

test("swap keeps an edited draft instead of the old translation", async () => {
  state().setSource("Hello");
  await state().translate();
  state().setSource("Hello, how are you?");
  state().swap();
  assert.equal(state().source, "Hello, how are you?");
  assert.equal(state().prefs.from, "fr");
});

test("with an automatic source, swap uses the detected language", async () => {
  state().setPrefs({ from: AUTO_SOURCE });
  state().setSource("Hello");
  await state().translate();
  state().swap(null);
  assert.equal(state().prefs.from, AUTO_SOURCE);
  assert.equal(state().source, "Hello");
  // Already in the target language: nothing to swap to.
  state().swap("fr");
  assert.equal(state().prefs.from, AUTO_SOURCE);
  state().swap("en");
  assert.equal(state().source, "FR:Hello");
  assert.equal(state().prefs.from, "fr");
  assert.equal(state().prefs.target, "en");
});

test("translating the translation onward sets its language as the source", async () => {
  state().setPrefs({ from: AUTO_SOURCE });
  assert.equal(AUTO_SOURCE, "auto");
  state().setSource("Hello");
  await state().translate();
  state().outputToSource();
  assert.equal(state().source, "FR:Hello");
  assert.equal(state().prefs.from, "fr");
  assert.equal(state().output, "");
});

test("history keeps the same text translated with different models and settings", async () => {
  state().setPrefs({ keepNames: false });
  state().setSource("Hello");
  await state().translate();

  runner = async ({ text }) => ({
    output: `Second: ${text}`,
    model: "Another model",
  });
  await state().translate();
  state().setPrefs({ keepNames: true });
  await state().translate();
  await state().translate();

  const entries: Entry[] = state().history;
  assert.deepEqual(
    entries.map((entry) => entry.model),
    ["Another model", "Another model", "Hy-MT2 1.8B"],
  );
  assert.match(history.exportHistory(entries), /FR:Hello/);
});

test("translating as you type keeps one history entry per draft", async () => {
  for (const draft of ["The quick", "The quick brown", "The quick brown fox"]) {
    state().setSource(draft);
    await state().translate({ auto: true });
  }
  assert.deepEqual(
    state().history.map((entry: { source: string }) => entry.source),
    ["The quick brown fox"],
  );
});

test("translating as you type keeps the entry made before a settings change", async () => {
  state().setSource("Hello");
  await state().translate({ auto: true });
  state().setPrefs({ tone: "formal" });
  await state().translate({ auto: true });
  assert.deepEqual(
    state().history.map((entry: { source: string }) => entry.source),
    ["Hello", "Hello"],
  );
});

test("a typed draft that could not be saved still replaces its saved draft later", async () => {
  state().setSource("The quick");
  await state().translate({ auto: true });
  server.capTo = 0;
  state().setSource("The quick brown");
  await state().translate({ auto: true });
  assert.equal(state().historyUnsaved, true, "the cap kept it out");
  Object.assign(server, { capTo: Infinity, fail: true });
  await state().translate({ auto: true });
  server.fail = false;
  state().setSource("The quick brown fox");
  await state().translate({ auto: true });
  assert.deepEqual(
    state().history.map((entry: { source: string }) => entry.source),
    ["The quick brown fox"],
  );
});

test("a new draft typed after another keeps both in the history", async () => {
  state().setSource("Good morning everyone");
  await state().translate({ auto: true });
  state().setSource("See you tomorrow");
  await state().translate({ auto: true });
  assert.equal(state().history.length, 2);
});

for (const boundary of ["clear", "erase", "clear during save"]) {
  test(`similar translations remain separate after ${boundary}`, async () => {
    const first = "Where is the hotel?";
    const second = "Where is the station?";
    state().setSource(first);
    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    const saving = new Promise<void>((started) => {
      server.hook = (op) => {
        if (op === "add") {
          started();
          return gate;
        }
      };
    });
    const previous = state().translate({ auto: true });
    await saving;
    if (boundary !== "clear during save") {
      release();
      await previous;
    }
    if (boundary === "erase") state().setSource("", false, "deleteContentBackward");
    else state().clear();
    state().setSource(second);
    const next = state().translate({ auto: true });
    release();
    await Promise.all([previous, next]);
    assert.deepEqual(server.lastRemoves, []);
    await state().syncHistory();
    assert.deepEqual(sources(), [second, first]);
  });
}

test("a Translate click is never replaced by a later typed draft", async () => {
  state().setSource("The quick");
  await state().translate();
  state().setSource("The quick brown");
  await state().translate({ auto: true });
  assert.equal(state().history.length, 2);
});

test("a model marked ready can be forgotten without touching the others", () => {
  state().setModelReady("hy-mt3-1.8b", true);
  state().setModelReady("chat", true);
  state().setModelReady("hy-mt3-1.8b", false);
  assert.deepEqual(state().readyModels, ["chat"]);
});

test("a failed save leaves the shared history as it was", async () => {
  state().setSource("First");
  await state().translate();
  server.fail = true;
  state().setSource("Where is the station?");
  await state().translate();
  assert.equal(state().output, "FR:Where is the station?");
  assert.deepEqual(sources(), ["First"]);
  assert.equal(state().historyUnsaved, true);
  server.fail = false;
  await state().translate();
  assert.equal(state().historyUnsaved, false, "a later save clears it");
  assert.deepEqual(sources(), ["Where is the station?", "First"]);
});

test("History comes from Unsloth Studio, so every browser shows the same list", async () => {
  server.entries = [makeEntry("pc", 5)];
  storage.set("unsloth_translate_history", JSON.stringify([makeEntry("phone", 9, "Bye")]));
  await state().syncHistory();
  assert.deepEqual(sources(), ["Bye", "Hi"]);
  assert.equal(storage.has("unsloth_translate_history"), false);
  const shown = state().history;
  server.entries = structuredClone(server.entries);
  await state().syncHistory();
  assert.equal(state().history, shown);
  const now = Date.now;
  Date.now = () => now() + 900_000;
  try {
    await state().syncHistory();
  } finally {
    Date.now = now;
  }
  assert.notEqual(state().history, shown);
  assert.deepEqual(state().history, shown);
  state().removeHistory("pc");
  await settle();
  await state().syncHistory();
  assert.deepEqual(sources(), ["Bye"]);
  storage.set("unsloth_translate_history", JSON.stringify([makeEntry("unsent", 1)]));
  state().clearHistory(state().history.map(({ id }: { id: string }) => id));
  await settle();
  assert.deepEqual(server.entries, []);
  assert.equal(storage.has("unsloth_translate_history"), false, "unsent entries go too");
});

test("Delete all keeps a translation that arrived after the question was asked", async () => {
  server.entries = [makeEntry("pc", 5)];
  await state().syncHistory();
  const asked = state().history.map(({ id }: { id: string }) => id);
  server.entries = [makeEntry("phone", 9, "Bye"), ...server.entries];
  await state().syncHistory();
  state().clearHistory(asked);
  assert.deepEqual(sources(), ["Bye"]);
  await settle();
  assert.deepEqual([server.entries.map(({ id }: { id: string }) => id), sources()], [["phone"], ["Bye"]]);
});

test("with History off, a translation is never sent to Unsloth Studio", async () => {
  state().setPrefs({ saveHistory: false });
  state().setSource("Secret");
  await state().translate();
  assert.deepEqual([server.calls, state().history], [0, []]);
  let release!: () => void;
  server.hook = (op) => (op === "load" ? new Promise<void>((r) => { release = r; }) : undefined);
  state().setPrefs({ saveHistory: true });
  void state().syncHistory();
  const run = state().translate();
  await settle();
  state().setPrefs({ saveHistory: false });
  release();
  await run;
  assert.deepEqual(server.entries, [], "turned off while the save waited");
});

test("an auto-typed draft is still replaced when another device's entry sits above it", async () => {
  state().setSource("The quick");
  await state().translate({ auto: true });
  server.entries.unshift(makeEntry("other", Date.now() + 10_000, "From phone"));
  await state().syncHistory();
  state().setSource("The quick brown");
  await state().translate({ auto: true });
  assert.deepEqual(sources(), ["From phone", "The quick brown"]);
});

test("a failed delete reloads from the server before a queued save runs", async () => {
  state().setSource("Hello");
  await state().translate();
  const id: string = state().history[0].id;
  const ops: string[] = [];
  let release!: () => void;
  const gate = new Promise<void>((r) => { release = r; });
  server.hook = async (op) => { ops.push(op); if (op === "remove") { await gate; throw new Error("offline"); } };
  state().removeHistory(id);
  state().setSource("Hello");
  const save = state().translate();
  await Promise.resolve();
  release();
  await save;
  assert.deepEqual(ops, ["remove", "load", "add"]);
  assert.deepEqual([server.lastRemoves, sources()], [[id], ["Hello"]]);
  Object.assign(server, { hook: null, fail: true });
  state().clearHistory(state().history.map(({ id }: { id: string }) => id));
  await settle();
  assert.deepEqual(sources(), ["Hello"], "an unreachable server puts the list back");
});

test("a failed legacy import loads server history, and account switches block requests", async () => {
  server.entries = [makeEntry("pc", 5)];
  storage.set("unsloth_translate_history", JSON.stringify([makeEntry("phone", 9, "Bye"), makeEntry("old", 1, "Capped")]));
  server.hook = (op) => { if (op === "import") throw new Error("422"); };
  await state().syncHistory();
  assert.deepEqual(sources(), ["Hi"]);
  assert.equal(storage.has("unsloth_translate_history"), true);
  server.hook = (op) => { if (op === "import") { server.entries = [makeEntry("phone", 9, "Bye")]; throw new Error("lost"); } };
  await state().syncHistory();
  assert.equal(storage.has("unsloth_translate_history"), false, "a committed import with a lost reply is not retried");
  storage.set("unsloth_translate_history", JSON.stringify([makeEntry("phone", 9, "Bye")]));
  server.entries = [makeEntry("pc", 5)];
  server.hook = null;
  const orig = storageFake.removeItem;
  storageFake.removeItem = () => { throw new Error("denied"); };
  try { await state().syncHistory(); } finally { storageFake.removeItem = orig; }
  assert.deepEqual(sources(), ["Bye", "Hi"]);
  server.calls = 0;
  storage.set(accountTransition.BROWSER_ACCOUNT_FENCE_KEY, "account:b2:bob");
  state().clearHistory(state().history.map(({ id }: { id: string }) => id));
  state().setSource("After fence");
  await state().translate();
  storage.delete(accountTransition.BROWSER_ACCOUNT_FENCE_KEY);
  accountPending = true;
  await state().syncHistory();
  assert.equal(server.calls, 0);
  assert.deepEqual(sources(), ["Bye", "Hi"]);
});

test("long text is cut into passages a small model translates whole", () => {
  const paragraph =
    "A sentence of about sixty characters to fill the passage. ".repeat(5);
  const source = Array.from({ length: 8 }, () => paragraph.trim()).join("\n\n");
  for (const chunk of text.splitForTranslation(source)) {
    assert.ok(chunk.text.length <= 1000);
  }
});

test("Stop keeps the text that had streamed in", async () => {
  runner = streaming;
  state().setSource("Hello");
  const run = state().translate();
  await Promise.resolve();
  state().stop();
  await run;
  await settle();
  assert.equal(state().output, "partial text");
  assert.equal(state().result, null);
});

test("Clear during a run leaves nothing behind", async () => {
  runner = streaming;
  state().setSource("Hello");
  const run = state().translate();
  await Promise.resolve();
  state().clear();
  await run;
  await settle();
  assert.equal(state().source, "");
  assert.equal(state().output, "");
});

test("a subtitle file cut at the length limit stays marked as cut until another text replaces it", async () => {
  const cue = (n: number) => `${n}\n00:00:${String(n % 60).padStart(2, "0")},000 --> 00:00:${String(n % 60).padStart(2, "0")},900\nLine ${n} of the film.\n`;
  const movie = Array.from({ length: 1300 }, (_, i) => cue(i + 1)).join("\n");
  assert.ok(movie.length > 50_000);
  state().setSource(movie, true);
  assert.equal(state().clipped, true);
  state().setSource(`${state().source.slice(0, -10)}edit`);
  assert.equal(state().clipped, true, "an edit keeps the missing end missing");
  await state().translate();
  assert.equal(state().clipped, true);
  state().outputToSource();
  assert.equal(state().clipped, true, "the translation of a cut file is cut too");
  state().setSource(cue(1), true);
  assert.equal(state().clipped, false);
  state().setSource(`${cue(1)}${"x".repeat(50_000)}`);
  assert.equal(state().clipped, true, "a pasted or dictated text over the limit is cut");
  state().clear();
  assert.equal(state().clipped, false);
  state().restore({ id: "c", at: 1, source: movie.slice(0, 50_000), output: "x", target: "fr", from: "en", model: "m" });
  assert.equal(state().clipped, true, "a saved translation of a cut file");
  state().restore({ id: "d", at: 2, source: cue(1), output: "x", target: "fr", from: "en", model: "m" });
  assert.equal(state().clipped, false);
});

test("a cut subtitle file replaced by a pasted or typed text is no longer marked as cut", () => {
  const cue = (n: number) => `${n}\n00:00:${String(n % 60).padStart(2, "0")},000 --> 00:00:${String(n % 60).padStart(2, "0")},900\nLine ${n} of the film.\n`;
  const movie = Array.from({ length: 1300 }, (_, i) => cue(i + 1)).join("\n");
  const short = [cue(1), cue(2), cue(3)].join("\n");
  state().setSource(movie, true);
  state().setSource(state().source.replace("Line 1 of", "Line one of"));
  assert.equal(state().clipped, true, "a few characters edited keep it cut");
  state().setSource(short);
  assert.equal(state().clipped, false, "select all and paste");
  state().setSource(movie, true);
  for (const typed of ["1", "1\n", "1\n00:00:01,000 --> 00:00:01,900\nHello"]) state().setSource(typed);
  assert.equal(state().clipped, false, "select all and type");
});

test("an edited cut subtitle file reopened from History is still marked as cut", async () => {
  const cue = (n: number) => `${n}\n00:00:${String(n % 60).padStart(2, "0")},000 --> 00:00:${String(n % 60).padStart(2, "0")},900\nLine ${n} of the film.\n`;
  const movie = Array.from({ length: 1300 }, (_, i) => cue(i + 1)).join("\n");
  state().setSource(movie, true);
  state().setSource(state().source.replace("Line 1 of the film.", "Line one."));
  await state().translate();
  await settle();
  const saved = state().history[0];
  assert.equal(saved.source, state().source);
  state().clear();
  state().restore(history.parseHistory(structuredClone(server.entries))[0]);
  assert.equal(state().clipped, true);
  state().restore({ ...makeEntry("old", 1, saved.source) });
  assert.equal(state().clipped, false, "an entry saved before the flag keeps the length rule");
});

test("History saves whether each source was cut, so a complete file at the limit keeps its download", async () => {
  const full = "x".repeat(50_000);
  state().setSource(full, true);
  assert.equal(state().clipped, false);
  await state().translate();
  await settle();
  const saved = history.parseHistory(structuredClone(server.entries))[0];
  assert.equal(saved.clipped, false);
  state().clear();
  state().restore(saved);
  assert.equal(state().clipped, false);
  state().restore(makeEntry("old", 1, full));
  assert.equal(state().clipped, true, "an entry saved before the flag keeps the length rule");
});

test("native undo and redo restore clipping across a paste or replacement", () => {
  const complete = "x".repeat(45_000);
  const full = complete + "y".repeat(5_000);
  state().setSource(complete, true);
  state().setSource(full, false, "insertFromPaste", true);
  assert.equal(state().clipped, true);
  state().setSource(complete, false, "historyUndo");
  assert.equal(state().clipped, false);
  state().setSource(full, false, "historyRedo");
  assert.equal(state().clipped, true);
  state().setSource("different text", false, "insertFromPaste");
  assert.equal(state().clipped, false);
  state().setSource(full, false, "historyUndo");
  assert.equal(state().clipped, true);
});

test("deleting most of a cut draft keeps it marked as cut", () => {
  state().setSource("x".repeat(60_000), true);
  state().setSource(state().source.slice(30_000), false, "deleteContentBackward");
  assert.equal(state().clipped, true);
});

test("only a paste over the whole draft clears the cut flag", () => {
  const cut = "x".repeat(30_000) + "y".repeat(30_000);
  state().setSource(cut, true);
  state().setSource(`short cue\n${state().source.slice(30_000)}`, false, "insertFromPaste", false, false);
  assert.equal(state().clipped, true, "pasted over the first part");
  state().setSource(cut, true);
  state().setSource(`${"x".repeat(30_000)}end`, false, "insertFromPaste", false, true);
  assert.equal(state().clipped, false, "select all and paste a file sharing its start");
  state().setSource(cut, true);
  state().setSource(state().source.slice(100), false, "deleteByCut", false, true);
  assert.equal(state().clipped, true, "a cut with a stale whole-draft selection");
});

test("a one-character textarea edit of an opened CRLF file preserves clipping in History", async () => {
  const file = "1\r\n00:00:00,000 --> 00:00:01,000\r\nHello\r\n\r\n".repeat(1_300);
  state().setSource(file, true);
  const edited = state().source.replace(/\r\n?/g, "\n").replace("Hello", "Jello");
  state().setSource(edited, false, "insertText");
  assert.equal(state().clipped, true);
  await state().translate();
  await settle();
  state().restore(history.parseHistory(structuredClone(server.entries))[0]);
  assert.equal(state().result.clipped, true);
  assert.equal(state().clipped, true);
});

test("reusing output keeps the run's clipping flag after opening a different source", async () => {
  reply = () => "Bonjour";
  const long = "x".repeat(50_001);
  for (const cut of [true, false]) {
    state().setSource(cut ? long : "Hello", true);
    await state().translate();
    state().setSource(cut ? "Hello" : long, true);
    state().outputToSource();
    assert.equal(state().source, "Bonjour");
    assert.equal(state().clipped, cut);
  }
});

test("restoring a history entry during a run shows that entry, not the stopped text", async () => {
  runner = streaming;
  state().setSource("Hello");
  const run = state().translate();
  await Promise.resolve();
  state().restore({
    id: "1",
    at: 1,
    source: "Old",
    output: "Vieux",
    target: "fr",
    from: "en",
    model: "m",
  });
  await run;
  await settle();
  assert.equal(state().output, "Vieux");
});

test("opening a history entry brings back the model, style, tone and names it was made with", async () => {
  const stale = () => translationIsStale({ result: state().result, source: state().source, prefs: state().prefs });
  try {
    state().setPrefs({ modelId: "custom", customModel: gemma, mode: "literal", tone: "formal", keepNames: true });
    state().setSource("Please send the report.");
    await state().translate();
    state().setPrefs({ modelId: "hy-mt3-1.8b", mode: "automatic", tone: "casual", keepNames: false });
    await state().translate();
    assert.equal(state().history.length, 2);
    state().restore(state().history[1]);
    assert.equal(state().prefs.modelId, "custom");
    assert.equal(state().prefs.mode, "literal");
    assert.equal(state().prefs.tone, "formal");
    assert.equal(state().prefs.keepNames, true);
    assert.equal(stale(), false);
    state().setPrefs({ tone: "casual" });
    assert.equal(stale(), true);

    state().restore(state().history[0]);
    assert.equal(state().prefs.modelId, "hy-mt3-1.8b");
    assert.equal(state().prefs.mode, "automatic");
    assert.equal(state().prefs.keepNames, false);
    assert.equal(stale(), false);

    state().setPrefs({ customModel: null });
    state().restore(state().history[1]);
    assert.equal(state().prefs.modelId, "hy-mt3-1.8b", "a custom model no longer picked is not brought back");
    assert.equal(state().prefs.tone, "formal");
    assert.equal(stale(), false);
  } finally {
    state().setPrefs({ modelId: "hy-mt3-1.8b", customModel: null, mode: "automatic", tone: "default", keepNames: false });
  }
});

test("opening a history entry never reads as changed for a setting it cannot bring back", async () => {
  const stale = () => translationIsStale({ result: state().result, source: state().source, prefs: state().prefs });
  try {
    state().setPrefs({ modelId: "chat" });
    state().setSource("Chat model text");
    await state().translate();
    state().setPrefs({ modelId: "hy-mt3-1.8b", customPrompts: { dedicated: "Keep it short." } });
    state().setSource("Custom prompt text");
    await state().translate();
    state().setPrefs({ customPrompts: {} });
    state().restore(state().history[1]);
    assert.equal(state().prefs.modelId, "hy-mt3-1.8b");
    assert.equal(stale(), false);
    state().restore(state().history[0]);
    assert.deepEqual(state().prefs.customPrompts, {});
    assert.equal(stale(), false);
  } finally {
    state().setPrefs({ modelId: "hy-mt3-1.8b", customPrompts: {} });
  }
});

test("opening a history entry changes the model on this device only", async () => {
  await resetModel();
  try {
    state().setPrefs({ modelId: "custom", customModel: gemma });
    state().setSource("Device text");
    await state().translate();
    state().setPrefs({ modelId: "hy-mt3-1.8b" });
    await settle();
    shared.saves = [];
    state().restore(state().history[0]);
    await settle();
    assert.equal(state().prefs.modelId, "custom");
    assert.deepEqual(shared.saves, []);
    await state().syncModel();
    assert.equal(state().prefs.modelId, "custom", "coming back to the window keeps the opened entry's model");
    shared.translate = { modelId: "hy-mt3-7b", customModel: gemma };
    await state().syncModel();
    assert.equal(state().prefs.modelId, "hy-mt3-7b", "a pick made on another device still arrives");
  } finally {
    await resetModel();
  }
});

test("an opened entry's model never reaches the account through a pick saved later", async () => {
  await resetModel();
  try {
    state().setPrefs({ modelId: "custom", customModel: gemma });
    state().setSource("Retry text");
    await state().translate();
    await settle();
    shared.translate = { modelId: "hy-mt3-1.8b", customModel: gemma };
    shared.failSave = true;
    state().setPrefs({ modelId: "hy-mt3-7b" });
    await settle();
    shared.failSave = false;
    state().restore(state().history[0]);
    assert.equal(state().prefs.modelId, "custom");
    await state().syncModel();
    assert.deepEqual(shared.translate, { modelId: "hy-mt3-7b", customModel: gemma });
    assert.equal(state().prefs.modelId, "custom");
  } finally {
    await resetModel();
  }
});

test("an account with no saved model is not seeded with an opened entry's model", async () => {
  await resetModel();
  const fresh = loadStore().useTranslateStore.getState;
  fresh().restore({
    id: "seed", at: 1, source: "Seed text", output: "FR:Seed text", target: "fr", from: "en", model: "Hy-MT3 7B",
    settings: JSON.stringify(["hy-mt3-7b", "automatic", "default", false, null]),
  });
  assert.equal(fresh().prefs.modelId, "hy-mt3-7b");
  await fresh().syncModel();
  assert.deepEqual(shared.saves, []);
  assert.equal(fresh().prefs.modelId, "hy-mt3-7b");
  await resetModel();
});

test("a model read in flight when an entry opens does not undo the entry's model", async () => {
  await resetModel();
  try {
    state().setPrefs({ modelId: "custom", customModel: gemma });
    state().setSource("Focus text");
    await state().translate();
    state().setPrefs({ modelId: "hy-mt3-1.8b" });
    await settle();
    shared.translate = { modelId: "hy-mt3-7b", customModel: gemma };
    let release = () => {};
    shared.hook = () => new Promise<void>((resolve) => (release = resolve));
    const sync = state().syncModel();
    await settle();
    state().restore(state().history[0]);
    shared.hook = null;
    release();
    await sync;
    assert.equal(state().prefs.modelId, "custom");
    await state().syncModel();
    assert.equal(state().prefs.modelId, "hy-mt3-7b", "the other device's pick still arrives on the next sync");
  } finally {
    await resetModel();
  }
});

test("a long typed draft replaces its shorter draft in the history", async () => {
  const first = `${"word ".repeat(1500)}end`;
  state().setSource(first);
  await state().translate({ auto: true });
  assert.equal(state().history.length, 1);
  const longer = `${first} ${"more ".repeat(1500)}`;
  state().setSource(longer);
  await state().translate({ auto: true });
  assert.deepEqual(
    state().history.map((entry: { source: string }) => entry.source),
    [longer],
  );
  assert.equal(server.entries[0].source, longer);
});

test("Hy-MT2 never keeps a chat-only language; a chat model offers it again", async () => {
  const gemma = {
    id: "unsloth/gemma-4-E2B-it-GGUF",
    name: "Gemma 4",
    variant: "Q4_K_M",
    sizeBytes: null,
  };
  try {
    state().setPrefs({ modelId: "custom", customModel: gemma });
    state().setFrom("hmn");
    state().setTarget("de");
    assert.equal(state().prefs.from, "hmn");
    state().setFrom("en");
    state().setTarget("hmn");
    assert.equal(state().prefs.target, "hmn");

    state().setPrefs({ modelId: "hy-mt3-1.8b" });
    assert.equal(state().prefs.target, "de");
    state().setTarget("hmn");
    assert.equal(state().prefs.target, "de");
    state().setFrom("hmn");
    assert.equal(state().prefs.from, AUTO_SOURCE);
    // The tab stays for the next chat model.
    assert.ok(state().prefs.recentTargets.includes("hmn"));

    state().setPrefs({ modelId: "custom", customModel: gemma });
    state().setTarget("hmn");
    assert.equal(state().prefs.target, "hmn");
    state().setSource("Where is the station?");
    await state().translate();
    const entry = state().history[0];
    assert.equal(entry.target, "hmn");
    state().setPrefs({ modelId: "hy-mt3-1.8b", customModel: null });
    state().restore(entry);
    assert.notEqual(state().prefs.target, "hmn");
    // The saved Hmong output is still labelled Hmong, so it reads aloud and moves on as Hmong.
    assert.equal(state().result.target, "hmn");
    // Translating as you type compares `attempt` with the settings: no rerun on opening it.
    assert.equal(state().attempt.target, state().prefs.target);
    assert.equal(
      translationIsStale({
        result: state().result,
        source: state().source,
        prefs: state().prefs,
      }),
      true,
    );

    state().setPrefs({ modelId: "custom", customModel: gemma });
    state().setTarget("hmn");
    // A Hy-MT2 GGUF picked as a custom model is still Hy-MT2.
    state().setPrefs({
      customModel: { ...gemma, id: "unsloth/Hy-MT2-7B-GGUF" },
    });
    assert.notEqual(state().prefs.target, "hmn");
  } finally {
    state().setPrefs({ modelId: "hy-mt3-1.8b", customModel: null });
  }
});

test("a model picked while the shared one loads is kept, and adopting a model fits the languages", async () => {
  await resetModel();
  shared.translate = { modelId: models.DEFAULT_TRANSLATE_MODEL, customModel: null };
  shared.hook = () => state().setPrefs({ modelId: models.CUSTOM_TRANSLATE_MODEL, customModel: gemma });
  await state().syncModel();
  await settle();
  assert.equal(state().prefs.modelId, models.CUSTOM_TRANSLATE_MODEL);
  assert.equal((shared.translate as { modelId: string }).modelId, models.CUSTOM_TRANSLATE_MODEL);
  shared.hook = null;
  const chatOnly = languages.TRANSLATE_LANGUAGES.find((l: { code: string }) => !languages.translatesLanguage(l.code, true));
  assert.ok(chatOnly, "a language only chat models translate");
  state().setPrefs({ target: chatOnly.code });
  await settle();
  shared.translate = { modelId: models.DEFAULT_TRANSLATE_MODEL, customModel: null };
  await state().syncModel();
  assert.equal(state().prefs.modelId, models.DEFAULT_TRANSLATE_MODEL);
  assert.ok(languages.translatesLanguage(state().prefs.target, true), state().prefs.target);
});

test("a model pick that failed to save is sent again instead of being replaced by the account's", async () => {
  await resetModel();
  shared.translate = { modelId: models.DEFAULT_TRANSLATE_MODEL, customModel: null };
  shared.failSave = true;
  state().setPrefs({ modelId: models.CUSTOM_TRANSLATE_MODEL, customModel: gemma });
  await settle();
  shared.failSave = false;
  await state().syncModel();
  assert.equal(state().prefs.modelId, models.CUSTOM_TRANSLATE_MODEL);
  assert.deepEqual(shared.translate, { modelId: models.CUSTOM_TRANSLATE_MODEL, customModel: gemma });
});

test("a sync queued before a model pick does not undo the pick", async () => {
  await resetModel();
  shared.translate = { modelId: models.DEFAULT_TRANSLATE_MODEL, customModel: null };
  let release = () => {};
  server.hook = () => new Promise<void>((resolve) => (release = resolve));
  const busy = state().syncHistory();
  const sync = state().syncModel();
  state().setPrefs({ modelId: models.CUSTOM_TRANSLATE_MODEL, customModel: gemma });
  server.hook = null;
  release();
  await Promise.all([busy, sync]);
  await settle();
  assert.equal(state().prefs.modelId, models.CUSTOM_TRANSLATE_MODEL);
  assert.equal((shared.translate as { modelId: string }).modelId, models.CUSTOM_TRANSLATE_MODEL);
});

test("a model picked in another tab while a sync loads is kept", async () => {
  await resetModel();
  shared.translate = { modelId: models.DEFAULT_TRANSLATE_MODEL, customModel: null };
  shared.hook = () => {
    const prefs = JSON.parse(storage.get("unsloth_translate_prefs") ?? "{}");
    storage.set("unsloth_translate_prefs", JSON.stringify({ ...prefs, modelId: models.CUSTOM_TRANSLATE_MODEL, customModel: gemma }));
    fireWindowEvent("storage", { key: "unsloth_translate_prefs" });
  };
  await state().syncModel();
  assert.equal(state().prefs.modelId, models.CUSTOM_TRANSLATE_MODEL);
  assert.equal(JSON.parse(storage.get("unsloth_translate_prefs") ?? "{}").modelId, models.CUSTOM_TRANSLATE_MODEL);
});

test("a queued model save sends the pick another tab made meanwhile", async () => {
  await resetModel();
  let release = () => {};
  server.hook = () => new Promise<void>((resolve) => (release = resolve));
  const busy = state().syncHistory();
  state().setPrefs({ modelId: models.CUSTOM_TRANSLATE_MODEL, customModel: gemma });
  const prefs = JSON.parse(storage.get("unsloth_translate_prefs") ?? "{}");
  storage.set("unsloth_translate_prefs", JSON.stringify({ ...prefs, modelId: models.DEFAULT_TRANSLATE_MODEL }));
  fireWindowEvent("storage", { key: "unsloth_translate_prefs" });
  server.hook = null;
  release();
  await busy;
  await settle();
  assert.equal((shared.translate as { modelId: string }).modelId, models.DEFAULT_TRANSLATE_MODEL);
});
