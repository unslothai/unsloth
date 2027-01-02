// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { beforeEach, test } from "node:test";

import * as detect from "../src/features/translate/detect-language.ts";
import * as languages from "../src/features/translate/languages.ts";
import * as models from "../src/features/translate/models.ts";
import * as history from "../src/features/translate/translate-history.ts";
import * as overlay from "../src/features/translate/translate-image-overlay.ts";
import * as settings from "../src/features/translate/translate-settings.ts";
import * as subtitles from "../src/features/translate/translate-subtitles.ts";
import * as translateText from "../src/features/translate/translate-text.ts";
import { open, type Props, react, jsxRuntime, zustandCreate } from "./helpers/component-view.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const DIR = new URL("../src/features/translate/", import.meta.url);
const LETTER = "Dear Mrs Laurent, I have two questions about the deposit.";
const { store: storage } = installLocalStorageFake();
Object.assign(globalThis, {
  document: { visibilityState: "visible", querySelector: () => null, addEventListener() {}, removeEventListener() {} },
});
const nothing = () => undefined;
const names = new Proxy({}, { get: (_target, name) => (/^use[A-Z]/.test(String(name)) ? nothing : name) }) as Props;

type Toast = { text: string; action?: { label: string; onClick: () => void } };
type Run = { text: string; signal: AbortSignal; onOutput: (text: string) => void };

function openPage() {
  storage.clear();
  const toasts: Toast[] = [];
  const saves: unknown[] = [];
  const downloads: string[] = [];
  const timers = new Map<number, () => void>();
  const world = {
    runs: [] as (Run & { finish: (output: string) => void })[],
    history: [] as Props[],
    model: Promise.resolve(null) as Promise<unknown>,
    read: { text: "", blocks: [] as Props[] },
  };
  Object.assign(globalThis.window, {
    scrollTo: nothing,
    setTimeout: (run: () => void) => timers.set(timers.size + 1, run).size,
    clearTimeout: (id: number) => timers.set(id, nothing),
  });
  const known: Props = {
    react: { ...react, memo: (component: { name: string }) => (component.name === "TranslateHistoryList" ? component : "Memo"), useDeferredValue: (value: unknown) => value },
    "react/jsx-runtime": jsxRuntime,
    zustand: { create: zustandCreate },
    "zustand/react/shallow": { useShallow: (select: unknown) => select },
    "@/i18n": { useT: () => (key: string) => key, translate: (key: string) => key, useLocale: () => "en" },
    "@/lib/toast": {
      toast: Object.assign((text: string, options: object) => void toasts.push({ text, ...options }), {
        info: nothing, error: nothing, warning: nothing,
      }),
    },
    "@/lib/account-transition": { accountTransitionPending: () => false, sameBrowserAccount: () => true },
    "@/lib/api-base": { isTauri: false },
    "@/features/library/chats/model": { dateBucket: () => ({ kind: "today" }), dateBucketKey: () => "today" },
    "@/lib/time-format": { useTimeFormat: nothing, useTimeZone: nothing, displayDay: String, withTimeFormat: Object },
    "@/lib/native-files": { downloadFile: async (_text: string, name: string) => void downloads.push(name), isDownloadCancelled: () => false },
    "@/lib/utils": { cn: () => "" },
    "@/hooks/use-gpu-info": { useGpuInfo: () => ({ backend: null, checkpointQuantFormats: [] }) },
    "@/hooks/use-scroll-fades": { useScrollFades: () => ({}) },
    "@/features/native-intents": { useNativeFileDrop: () => ({ dragHandlers: {} }) },
    "@/features/rag/api/rag-api": { extractDocumentText: async () => world.read },
    "@/lib/audio-utils": { isAudioAttachmentFile: () => false, AUDIO_ATTACHMENT_ACCEPT: "", AUDIO_ACCEPT_EXTENSIONS: [] },
    "@tanstack/react-router": { useNavigate: () => nothing },
    "./detect-language": detect,
    "./languages": languages,
    "./models": models,
    "./translate-history": history,
    "./translate-image-overlay": overlay,
    "./translate-settings": settings,
    "./translate-subtitles": subtitles,
    "./translate-text": translateText,
    "./history-api": {
      loadTranslateHistory: async () => world.history,
      loadTranslateModel: () => world.model,
      saveTranslateModel: async (model: unknown) => void saves.push(model),
      addTranslateHistory: async (entry: Props) => (world.history = [entry, ...world.history]),
    },
    "./translate-runner": {
      TranslateRunError: Error,
      sharedCachedModelsListing: nothing,
      translateModelDownloaded: async () => null,
      runTranslation: (run: Run) =>
        new Promise((resolve, reject) => {
          run.signal.addEventListener("abort", () => reject(new DOMException("", "AbortError")));
          world.runs.push({ ...run, finish: (output) => resolve({ output, model: "m" }) });
        }),
    },
    "./use-translate-voice": {
      useDictation: () => ({}),
      useReadAloud: () => ({ stop: nothing }),
    },
    "./image-overlay-dialog": { ImageOverlayDialog: "Overlay" },
    "./translate-options": { useTranslateSettingsOpen: () => [false, nothing], TranslateSettingsButton: "Settings", TranslateSettingsPanel: "Settings" },
  };
  const stubs: Props = new Proxy(known, {
    has: () => true,
    get: (_target, path: string) => {
      const file = [".ts", ".tsx"].map((end) => new URL(path + end, DIR)).find(existsSync);
      if (!known[path] && path.startsWith("./") && file) known[path] = loadWithStubs<Props>(file, stubs);
      return known[path] ?? names;
    },
  });
  const { TranslatePage } = stubs["./translate-page"];
  const { useTranslateStore } = stubs["./translate-store"];
  const state = () => useTranslateStore.getState();
  const view = open(TranslatePage);
  const box = () => view.find("Textarea", { "aria-label": "translate.sourceLabel" })[0].props;
  return {
    ...world, world, toasts, saves, downloads, state, view,
    text: () => box().value,
    set: async (prefs: Props, history: Props[] = []) => {
      state().setPrefs(prefs);
      state().setModelReady(models.translateModelKey("custom", CUSTOM), true);
      world.history = history;
      useTranslateStore.setState({ history });
      await view.settle();
      saves.length = 0;
    },
    type: async (value: string) => {
      box().onChange({ target: { value }, nativeEvent: { inputType: "insertText" } });
      await view.settle();
    },
    click: async (source: string) => {
      const row = view.find("button").find(({ props }) => JSON.stringify(props.children ?? "").includes(source))!;
      row.props.onClick();
      await view.settle();
    },
    openFile: async (name: string, text: string) => {
      view.find("input", { type: "file" })[0].props.onChange({ target: { files: [new File([text], name)], value: "" } });
      await new Promise((done) => setTimeout(done, 20));
      await view.settle();
    },
    undo: async () => {
      const [last] = toasts.splice(-1);
      assert.equal(last?.text, "translate.textReplaced", "the replaced text is offered back");
      assert.equal(last.action!.label, "shell.sections.undo");
      last.action!.onClick();
      await view.settle();
    },
    pause: async () => {
      for (const [id, run] of timers) {
        timers.delete(id);
        run();
      }
      await view.settle();
    },
  };
}

const entry = (source: string, settings?: unknown[]) => ({
  id: source, at: 1, source, output: `FR:${source}`, target: "fr", from: "en", model: "m",
  ...(settings && { settings: JSON.stringify(settings) }),
});
const OLD = entry("Good morning", ["hy-mt3-7b", "literal", "formal", true, null, { temperature: 0.3, top_p: 0.5 }]);
const CUSTOM = { id: "unsloth/gemma-4-E2B-it-GGUF", name: "Gemma 4", variant: "Q4_K_M", sizeBytes: null };
const MINE = { from: "de", target: "es", modelId: "custom", customModel: CUSTOM, mode: "automatic", tone: "casual", keepNames: false, temperature: 0.9, topP: null };

let page: ReturnType<typeof openPage>;
beforeEach(async () => {
  page = openPage();
  await page.set(MINE, [OLD]);
});

for (const [how, replace] of [
  ["an old translation", () => page.click("Good morning")],
  ["a file", () => page.openFile("note.txt", "Note from the file")],
] as const) {
  test(`text typed before opening ${how} comes back with its languages, model and style`, async () => {
    await page.type(LETTER);
    const before = page.state().prefs;
    await replace();
    assert.notEqual(page.text(), LETTER);
    await page.undo();
    assert.equal(page.text(), LETTER);
    assert.deepEqual(page.state().prefs, before);
    assert.deepEqual(JSON.parse(storage.get("unsloth_translate_prefs")!), before);
    assert.deepEqual(page.toasts, []);
    assert.deepEqual(page.saves, [], "the account's model is not touched");
  });
}

test("a model read already under way does not replace the model that came back", async () => {
  await page.type(LETTER);
  await page.click("Good morning");
  let arrive: (model: unknown) => void;
  page.world.model = new Promise((resolve) => (arrive = resolve));
  const read = page.state().syncModel();
  await page.view.settle();
  await page.undo();
  arrive!({ modelId: "hy-mt3-1.8b", customModel: null });
  await read;
  assert.equal(page.state().prefs.modelId, "custom");
});

test("a file cut at the limit comes back still marked as cut, under its own name", async () => {
  const cue = "1\n00:00:01,000 --> 00:00:01,900\nHello\n\n";
  await page.openFile("short.srt", cue);
  await page.openFile("film.srt", cue.repeat(2000));
  assert.equal(page.state().clipped, true);
  await page.click("Good morning");
  assert.equal(page.state().clipped, false);
  await page.undo();
  assert.equal(page.state().clipped, true);

  await page.type("Something else entirely");
  await page.undo();
  assert.equal(page.text(), cue);
  void page.state().translate();
  page.runs[0].finish(cue);
  await page.view.settle();
  page.view.find("Button", { "aria-label": "translate.downloadSubtitles" })[0].props.onClick();
  await page.view.settle();
  assert.deepEqual(page.downloads, ["short.es.srt"]);
});

const subtitleName = async () => {
  void page.state().translate();
  page.world.runs.at(-1)!.finish("1\n00:00:01,000 --> 00:00:01,900\nHola\n");
  await page.view.settle();
  page.view.find("Button", { "aria-label": "translate.downloadSubtitles" })[0].props.onClick();
  await page.view.settle();
  return page.downloads.at(-1);
};

const srt = (text: string) => `1\n00:00:01,000 --> 00:00:01,900\n${text}\n`;

test("a History download does not take the open video's name", async () => {
  const film = { ...entry(srt("Welcome")), output: srt("Bonjour") };
  await page.set(MINE, [film]);
  await page.openFile("science.srt", srt("Lab"));
  await page.click("Welcome");
  page.view.find("Button", { "aria-label": "translate.downloadSubtitles" })[0].props.onClick();
  await page.view.settle();
  assert.deepEqual(page.downloads, ["subtitles.fr.srt"]);
  await page.undo();
  assert.equal(await subtitleName(), "science.es.srt");
});

test("a second translation of the open file keeps its name when opened from History", async () => {
  const lab = srt("Lab");
  await page.set(MINE, [{ ...entry(lab), output: srt("Labo") }]);
  await page.openFile("science.srt", lab);
  assert.equal(await subtitleName(), "science.es.srt");
  await page.click("Labo");
  page.view.find("Button", { "aria-label": "translate.downloadSubtitles" })[0].props.onClick();
  await page.view.settle();
  assert.equal(page.downloads.at(-1), "science.fr.srt");
});

test("clearing a file and pasting captions starts an unnamed track", async () => {
  await page.openFile("science.srt", srt("Lab"));
  page.state().clear();
  page.state().setSource(srt("Welcome"), false, "insertFromPaste");
  assert.equal(await subtitleName(), "subtitles.es.srt");
});

test("only replacing the whole file drops its name, and native Undo and Redo follow the text", async () => {
  const original = srt("Lab");
  const edited = srt("Lab session");
  const pasted = srt("Museum");
  await page.openFile("science.srt", original.replaceAll("\n", "\r\n"));
  page.state().setSource(edited, false, "insertFromPaste", false, false);
  assert.equal(page.state().sourceFile, "science.srt");
  page.state().setSource(pasted, false, "insertFromPaste", false, true);
  assert.equal(page.state().sourceFile, null);
  page.state().setSource(edited, false, "historyUndo");
  assert.equal(page.state().sourceFile, "science.srt");
  page.state().setSource(pasted, false, "historyRedo");
  assert.equal(page.state().sourceFile, null);
  page.state().setSource(edited, false, "historyUndo");
  page.state().setSource("", false, "deleteByCut");
  assert.equal(page.state().sourceFile, null);
  page.state().setSource(edited, false, "historyUndo");
  assert.equal(page.state().sourceFile, "science.srt");
});

test("reusing a translation after opening another file keeps the translation's own name", async () => {
  await page.openFile("science.srt", srt("Lab"));
  void page.state().translate();
  page.world.runs.at(-1)!.finish(srt("Laboratorio"));
  await page.view.settle();
  await page.openFile("museum.srt", srt("Museum"));
  page.view.find("Button", { "aria-label": "translate.useAsSource" })[0].props.onClick();
  await page.view.settle();
  assert.equal(await subtitleName(), "science.es.srt");

  page.state().clear();
  page.state().setSource(srt("Welcome"), false, "insertFromPaste");
  void page.state().translate();
  page.world.runs.at(-1)!.finish(srt("Bienvenido"));
  await page.view.settle();
  await page.openFile("museum.srt", srt("Museum"));
  page.view.find("Button", { "aria-label": "translate.useAsSource" })[0].props.onClick();
  await page.view.settle();
  assert.equal(await subtitleName(), "subtitles.es.srt");
});

test("reopening a CRLF file's History entry keeps its name after a textarea edit and undo", async () => {
  const crlf = srt("Lab").replaceAll("\n", "\r\n");
  await page.set(MINE, [{ ...entry(crlf), output: srt("Labo") }]);
  await page.openFile("science.srt", crlf);
  page.state().setSource(srt("Lab 2"), false, "insertText", false, false);
  page.state().setSource(srt("Lab"), false, "historyUndo");
  assert.equal(page.state().sourceFile, "science.srt");
  await page.click("Labo");
  page.view.find("Button", { "aria-label": "translate.downloadSubtitles" })[0].props.onClick();
  await page.view.settle();
  assert.equal(page.downloads.at(-1), "science.fr.srt");
});

test("an empty file does not name subtitles pasted or dictated afterward", async () => {
  await page.openFile("blank.srt", "  \n");
  assert.equal(page.state().sourceFile, null);
  page.state().setSource(srt("Welcome"));
  assert.equal(await subtitleName(), "subtitles.es.srt");
});

test("selecting all visible text except a trailing newline still counts as replacing the whole file", async () => {
  const original = srt("Lab");
  await page.openFile("science.srt", original);
  const listeners: Array<(event: { inputType: string }) => void> = [];
  const box = {
    value: original,
    selectionStart: 0,
    selectionEnd: original.length - 1,
    addEventListener: (_type: string, fn: (event: { inputType: string }) => void) => listeners.push(fn),
    removeEventListener: () => undefined,
  };
  const textarea = page.view.find("Textarea", { "aria-label": "translate.sourceLabel" })[0];
  textarea.props.ref(box);
  listeners[0]({ inputType: "insertFromPaste" });
  textarea.props.onChange({ target: { value: srt("Museum") }, nativeEvent: { inputType: "insertFromPaste" } });
  await page.view.settle();
  assert.equal(page.state().sourceFile, null);
  assert.equal(await subtitleName(), "subtitles.es.srt");
});

test("undoing an Undo brings the edited file back under its own name", async () => {
  await page.openFile("a.srt", srt("Hello"));
  await page.openFile("b.srt", srt("Goodbye"));
  await page.type(srt("Goodbye now"));
  await page.undo();
  assert.equal(await subtitleName(), "a.es.srt");
  await page.undo();
  assert.equal(page.text(), srt("Goodbye now"));
  assert.equal(await subtitleName(), "b.es.srt");
});

test("Undo of an opened translation brings the file's name back after another file was opened", async () => {
  await page.openFile("a.srt", srt("Hello"));
  await page.click("Good morning");
  const [first] = page.toasts.splice(0);
  await page.openFile("b.srt", srt("Goodbye"));
  page.toasts.splice(0, Infinity, first);
  await page.undo();
  assert.equal(page.text(), srt("Hello"));
  assert.equal(await subtitleName(), "a.es.srt");
});

test("a picture's text comes back with the picture", async () => {
  const picture = (text: string) => {
    page.world.read = { text, blocks: [{ text, lines: 1, box: [0, 0, 1, 1] }] };
    return page.openFile(`${text}.png`, "");
  };
  const overlaySource = () => page.view.find("Overlay")[0].props.source;
  await picture("Menu");
  await picture("Bill");
  await page.undo();
  assert.equal(page.text(), "Menu");
  void page.state().translate();
  page.runs[0].finish("Carta");
  await page.view.settle();
  page.view.find("Button", { "aria-label": "translate.imageOverlay.show" })[0].props.onClick();
  await page.view.settle();
  assert.equal(overlaySource().file.name, "Menu.png");
});

test("a stopped translation comes back with what it had written, and is not started again", async () => {
  await page.set({ ...MINE, autoTranslate: true }, [OLD]);
  await page.type(LETTER);
  await page.pause();
  page.runs[0].onOutput("Estimada");
  page.state().stop();
  await page.view.settle();
  await page.click("Good morning");
  assert.equal(page.state().output, "FR:Good morning");
  await page.undo();
  assert.equal(page.state().output, "Estimada");
  await page.pause();
  assert.equal(page.runs.length, 1);
});

test("translating as you type goes on with a text whose run the click cut off", async () => {
  await page.set({ ...MINE, autoTranslate: true }, [OLD]);
  await page.type(LETTER);
  await page.pause();
  await page.click("Good morning");
  assert.equal(page.runs[0].signal.aborted, true);
  await page.pause();
  assert.equal(page.runs.length, 1, "an opened translation is not translated again");
  await page.undo();
  await page.pause();
  assert.deepEqual(page.runs.map(({ text }) => text), [LETTER, LETTER]);
});

test("a translation that finishes after a file was opened is still there after Undo", async () => {
  await page.type(LETTER);
  void page.state().translate();
  page.runs[0].onOutput("Estimada");
  await page.openFile("note.txt", "Note from the file");
  page.runs[0].finish("Estimada señora Laurent");
  await page.view.settle();
  await page.undo();
  assert.equal(page.text(), LETTER);
  assert.equal(page.state().output, "Estimada señora Laurent");
  assert.notEqual(page.state().result, null);
});

test("nothing is offered when no text would be lost", async () => {
  await page.click("Good morning");
  await page.type(" ");
  await page.click("Good morning");
  await page.openFile("note.txt", "Note from the file");
  assert.deepEqual(page.toasts, []);
});

test("Undo keeps a text typed since, and the settings an opened translation leaves alone", async () => {
  await page.type(LETTER);
  await page.click("Good morning");
  await page.type("Good morning to both of you");
  page.state().setPrefs({ saveHistory: false, autoCopy: true });
  await page.undo();
  assert.equal(page.text(), LETTER);
  assert.equal(page.state().prefs.saveHistory, false);
  assert.equal(page.state().prefs.autoCopy, true);
  await page.undo();
  assert.equal(page.text(), "Good morning to both of you");
  assert.equal(page.state().prefs.target, "fr");
  assert.deepEqual(page.toasts, []);
});

test("with two languages set to translate both ways, a target picked by hand comes back too", async () => {
  await page.set({ ...MINE, from: "auto", bidirectional: true, languagePair: ["en", "es"] }, [OLD]);
  await page.type("Where is the train station and when does the next train leave?");
  assert.equal(page.state().prefs.target, "es");
  page.state().setTarget("it");
  await page.view.settle();
  await page.click("Good morning");
  await page.undo();
  assert.equal(page.state().prefs.target, "it");
  await page.type("¿Dónde está la estación de tren y cuándo sale el próximo tren?");
  assert.equal(page.state().prefs.target, "en");
});

test("a translation the click cut off comes back with its latest words", async () => {
  await page.type(LETTER);
  void page.state().translate();
  page.runs[0].onOutput("Estimada");
  await page.click("Good morning");
  await page.undo();
  assert.equal(page.state().output, "Estimada");
});

test("an older Undo does not show another text's translation", async () => {
  await page.set({ ...MINE, autoTranslate: true }, [OLD]);
  await page.type(LETTER);
  await page.openFile("note.txt", "Note from the file");
  const [first] = page.toasts.splice(0);
  await page.pause();
  page.runs[0].onOutput("Nota");
  await page.click("Good morning");
  await page.undo();
  assert.equal(page.state().output, "Nota");
  page.state().setPrefs({ autoTranslate: false });
  page.toasts.splice(0, Infinity, first);
  await page.undo();
  assert.equal(page.text(), LETTER);
  assert.equal(page.state().output, "");
});

test("text edited after its translation comes back when the translation is used as the source", async () => {
  await page.type(LETTER);
  void page.state().translate();
  page.runs[0].finish("Estimada");
  await page.view.settle();
  await page.type(`${LETTER} And one more.`);
  page.view.find("Button", { "aria-label": "translate.useAsSource" })[0].props.onClick();
  await page.view.settle();
  assert.equal(page.text(), "Estimada");
  await page.undo();
  assert.equal(page.text(), `${LETTER} And one more.`);
  assert.equal(page.state().output, "Estimada");
  assert.equal(page.state().prefs.from, "de");
});
