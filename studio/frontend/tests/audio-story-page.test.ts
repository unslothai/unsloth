// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */

import assert from "node:assert/strict";
import test, { beforeEach } from "node:test";

import type { VoiceCard } from "../src/features/audio/records/voice-cards.ts";
import * as storyAdd from "../src/features/audio/story/story-add.ts";
import * as storyLines from "../src/features/audio/story/story-lines.ts";
import * as storyLook from "../src/features/audio/story/story-look.ts";
import * as storyText from "../src/features/audio/story/story-text.ts";
import * as storyVoices from "../src/features/audio/story/story-voices.ts";
import * as storyWords from "../src/features/audio/story/story-words.ts";
import { languageOf } from "../src/features/audio/text-language.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const make = (init: (set: any, get: any) => any) => {
  const heard = new Set<(now: any, was: any) => void>();
  let state: any;
  const set = (patch: any) => {
    const was = state;
    state = { ...state, ...(typeof patch === "function" ? patch(state) : patch) };
    for (const listener of heard) listener(state, was);
  };
  state = init(set, () => state);
  return Object.assign((select = (all: any) => all) => select(state), {
    getState: () => state,
    setState: set,
    subscribe: (listener: (now: any, was: any) => void) => {
      heard.add(listener);
      return () => heard.delete(listener);
    },
  });
};

let failing: (text: string) => string | null = () => null;
let toasts: { title: string; description?: string; action?: { label: string; onClick: () => void } }[] = [];
const say = (title: string, more = {}) => void toasts.push({ title, ...more });
const toast = Object.assign(say, { error: say, success: say });
const run = loadWithStubs<typeof import("../src/features/audio/story/story-run.ts")>(
  new URL("../src/features/audio/story/story-run.ts", import.meta.url),
  {
    zustand: { create: (init: any) => (init ? make(init) : make) },
    "zustand/middleware": { persist: (create: unknown) => create, createJSONStorage: () => undefined },
    "@/features/characters/guarded-storage": {},
    "./story-lines": storyLines,
    "./story-voices": storyVoices,
    "../api": {
      runAudio: async ({ text }: { text: string }) => {
        const problem = failing(text);
        if (problem) throw new Error(problem);
        return { clips: [{ id: text, url: text }] };
      },
      deleteAudioClip: async () => undefined,
    },
    "../records/sound-tools-api": { joinClips: async () => ({ id: "story", duration_s: 9 }) },
    "../records/when-ready": { greetNewClip: async () => undefined },
  },
);

const { useStoryNews } = loadWithStubs<typeof import("../src/features/audio/story/story-news.ts")>(
  new URL("../src/features/audio/story/story-news.ts", import.meta.url),
  {
    react,
    "@tanstack/react-router": { useNavigate: () => ({ to }: { to: string }) => void went.push(to) },
    "@/lib/native-notifications": { notifyNative: async () => undefined },
    "@/lib/toast": { toast },
    "./story-run": run,
  },
);
let went: string[] = [];

const looks = new Proxy({}, { get: (_all, name) => String(name) });
const { StoryStage } = loadWithStubs<{ StoryStage: (props: any) => unknown }>(
  new URL("../src/features/audio/story/story-stage.tsx", import.meta.url),
  {
    react: {
      ...react,
      // Once with the value from before, as React does.
      useDeferredValue: (value: unknown) => {
        const [late, setLate] = react.useState(value);
        react.useEffect(() => void setLate(value), [value]);
        return late;
      },
      useContext: () => null,
    },
    "react/jsx-runtime": jsxRuntime,
    "@hugeicons/core-free-icons": looks,
    "@hugeicons/react": { HugeiconsIcon: "Icon" },
    "radix-ui": { Dialog: { Root: "Dialog", Portal: "Portal", Content: "Content", Title: "Title", Close: "Close" } },
    "@/components/ui/popover": { Popover: "Popover", PopoverContent: "PopoverContent", PopoverTrigger: "PopoverTrigger" },
    "@/features/library/audio-playback": { usePlayback: () => ({ playing: false, track: null }) },
    "@/features/native-intents/use-native-file-drop": { useNativeFileDrop: () => ({ ref: () => undefined, dragging: false, dragHandlers: {} }) },
    "@/lib/toast": { toast },
    "@/lib/utils": { cn: () => "" },
    "../api": {},
    "../components/waveform-peaks": { formatSeconds: String },
    "../records/record-name": { clipTitle: (text: string) => text.split("\n")[0] },
    "../records/sound-tools-api": { readPronunciations: async () => [] },
    "../records/clock": { useElapsed: () => 0 },
    "../text-language": { languageOf },
    "../stores/audio-voices-store": {
      useAudioVoicesStore: Object.assign((select: (state: object) => unknown) => select({ voices: [], loaded: true, error: null }), {
        getState: () => ({ refresh: async () => undefined }),
      }),
    },
    "@/features/create": { RunArrow: "RunArrow" },
    "../simple/box": { Getting: "Getting" },
    "../simple/look": { ...looks, colourAt: () => "", SmallButton: "SmallButton" },
    "./story-add": storyAdd,
    "./story-cast": { AddVoice: "AddVoice", CastMember: "CastMember" },
    "./story-document": { STORY_FILES: ".txt" },
    "./story-hear": { StoryPane: { Provider: "Pane" }, useHear: () => ({}) },
    "./story-lines": storyLines,
    "./story-look": storyLook,
    "../simple/popup-list": { PICK: {}, PopupList: "PopupList", popupKeys: () => undefined },
    "../simple/use-edge-fade": { useEdgeFade: () => undefined },
    "./story-run": run,
    "./story-sheet": { SpeakerMenu: "SpeakerMenu", StorySheet: "StorySheet" },
    "./story-text": storyText,
    "./story-voices": storyVoices,
    "./story-words": storyWords,
    "../simple/row-buttons": { AddButton: "AddButton" },
    "../simple/tool-boxes": { BARE: {} },
    "../simple/simple.css": {},
    "./story.css": {},
  },
);

const { StorySheet } = loadWithStubs<{ StorySheet: (props: any) => unknown }>(
  new URL("../src/features/audio/story/story-sheet.tsx", import.meta.url),
  {
    react: { ...react, memo: (view: unknown) => view, useContext: () => null },
    "react/jsx-runtime": jsxRuntime,
    "@/components/ui/popover": { Popover: "Popover", PopoverAnchor: "PopoverAnchor", PopoverContent: "PopoverContent" },
    "@/lib/utils": { cn: () => "" },
    "../simple/look": { colourAt: () => "" },
    "../simple/popup-list": { PICK: {}, PopupList: "PopupList", popupKeys: () => undefined },
    "./story-hear": { StoryPane: {} },
    "./story-text": storyText,
    "./story-words": storyWords,
  },
);

const voice = (name: string, ...tags: string[]): VoiceCard => ({ id: `made:${name}`, name, line: "", tags, saved: null, option: name });
const ready = [voice("Heart", "Female"), voice("Bella", "Female"), voice("Adam", "Male"), voice("Leo", "Male")];

/** The story page, wide enough for everything on it. */
async function page(text: string) {
  Object.assign(globalThis, {
    ResizeObserver: class {
      observe() {}
      disconnect() {}
    },
    requestAnimationFrame: () => 0,
  });
  const shown = { text };
  const view = open(StoryStage, () => ({
    host: { model: "kokoro", voiceOption: "voice", clones: false, ready, busy: false, onGetVoices: () => undefined, picker: null, getting: null, get: "" },
    way: "podcast",
    text: shown.text,
    onText: (next: string) => {
      shown.text = next;
    },
    onClose: () => undefined,
    onMade: () => undefined,
  }));
  await view.settle();
  view.find("Content")[0].props.ref({ clientWidth: 1200, clientHeight: 900, querySelector: () => null });
  await view.settle();
  const buttons = (label: string) => view.find("button").filter(({ props }) => [props.children].flat().join("") === label);
  const press = async (label: string) => {
    const [button] = buttons(label);
    assert.ok(button, `no button "${label}"`);
    button.props.onClick();
    await view.settle();
  };
  return {
    shown,
    view,
    press,
    has: (label: string) => buttons(label).length > 0,
    write: async (next: string) => {
      shown.text = next;
      await view.settle();
    },
    voices: () => Object.fromEntries(view.find("CastMember").map(({ props }) => [props.one.name, props.voice?.name])),
  };
}

const SHOW = "Host 1: Welcome.\nHost 2: Hello.\nHost 1: Today, cats.\nHost 2: Good.";

beforeEach(() => {
  run.startOver();
  run.useStoryDesk.setState({ text: "", choices: {}, picks: {}, skipped: [], added: [], voices: {} });
  failing = () => null;
  toasts = [];
  went = [];
});

test("nobody's voice changes when somebody is added", async () => {
  const { voices, write, view } = await page(SHOW);
  assert.deepEqual(voices(), { "Host 1": "Heart", "Host 2": "Bella" });
  await write(`Ben: First of all, hello.\n${SHOW}\nAnna: I am the guest.`);
  assert.deepEqual(voices(), { Ben: "Adam", "Host 1": "Heart", "Host 2": "Bella", Anna: "Leo" });
  view.find("CastMember")[1].props.onPick(ready[1]);
  await view.settle();
  assert.deepEqual(voices(), { Ben: "Adam", "Host 1": "Bella", "Host 2": "Bella", Anna: "Leo" });
  await write("Host 2: A new show.\nHost 1: With other people.\nHost 2: Yes.");
  assert.deepEqual(voices(), { "Host 2": "Heart", "Host 1": "Bella" });
});

const until = async (phase: string) => {
  for (let i = 0; i < 400 && run.useStoryRun.getState().phase !== phase; i += 1) await new Promise((go) => setTimeout(go, 1));
  assert.equal(run.useStoryRun.getState().phase, phase);
};

test("a story that stopped is still there after something else was written", async () => {
  const { shown, voices, press, has, write, view } = await page(SHOW);
  view.find("CastMember")[1].props.onPick(ready[3]);
  await view.settle();
  failing = (text) => (text === "Hello." ? "No sound." : null);
  view.find("RunArrow")[0].props.onClick();
  await until("trouble");
  await view.settle();
  assert.ok(has("Finish without it"));
  await write("Anna: Buy milk and eggs tomorrow.\nBen: And some bread as well.");
  assert.ok(!has("Finish without it"));
  await press("Go back to it");
  assert.equal(shown.text, SHOW);
  assert.ok(has("Finish without it"));
  assert.deepEqual(voices(), { "Host 1": "Heart", "Host 2": "Leo" });
  assert.equal(toasts.at(-1)?.action?.label, "Undo");
  toasts.at(-1)?.action?.onClick();
  await view.settle();
  assert.match(shown.text, /milk/);
  assert.ok(has("Go back to it"));
  await write("");
  assert.ok(has("Go back to it"));
  // An edit of the story itself is no other story.
  await press("Go back to it");
  await write(`${SHOW}\nHost 1: Bye.`);
  assert.ok(!has("Go back to it"));
});

test("a story gone back to keeps the voices it had, whoever came later", async () => {
  const { shown, voices, press, write, view } = await page(SHOW);
  await write(`Ben: First of all, hello.\n${SHOW}\nAnna: I am the guest.`);
  const before = voices();
  assert.deepEqual(before, { Ben: "Adam", "Host 1": "Heart", "Host 2": "Bella", Anna: "Leo" });
  failing = (text) => (text === "Hello." ? "No sound." : null);
  view.find("RunArrow")[0].props.onClick();
  await until("trouble");
  await view.settle();
  await write("Zoe: Buy milk and eggs tomorrow.\nKim: And some bread as well.\nHost 9: Fine.");
  await press("Go back to it");
  assert.match(shown.text, /I am the guest/);
  assert.deepEqual(voices(), before);
});

test("a story that stops while its page is closed says so, and opens from there", async () => {
  let opened = "";
  const closed = { onPage: false };
  const news = open(() => {
    useStoryNews(closed.onPage, (way) => {
      opened = way;
    });
    return null;
  });
  await news.settle();
  const { view } = await page(SHOW);
  failing = (text) => (text === "Hello." ? "No sound." : null);
  view.find("RunArrow")[0].props.onClick();
  await until("trouble");
  assert.deepEqual(toasts.map(({ title, description }) => [title, description]), [["Your podcast stopped", "One line could not be read."]]);
  toasts[0].action?.onClick();
  assert.deepEqual([opened, went], ["podcast", ["/audio"]]);
  closed.onPage = true;
  await news.settle();
  run.startOver();
  view.find("RunArrow")[0].props.onClick();
  await until("trouble");
  assert.equal(toasts.length, 1);
  news.close();
});

test("Arabic and Hebrew run from right to left", async () => {
  const story = storyText.readStory("عنوان\n\nأحمد: مرحبا.\nفاطمة: شكرا.");
  const sheet = open(StorySheet, () => ({
    story,
    colours: new Map(),
    sense: storyWords.wordSense(""),
    sayings: [],
    word: null,
    locked: true,
    now: [],
    failed: new Set(),
    out: new Set(),
    onWord: () => undefined,
    onChoose: () => undefined,
  }));
  await sheet.settle();
  const lines = [...sheet.find("p"), ...sheet.find("h3")].filter(({ props }) => props["data-out"] === undefined && Array.isArray(props.children));
  assert.equal(lines.length, 3);
  assert.ok(lines.every(({ props }) => props.dir === "auto"));
  const { view } = await page("");
  assert.equal(view.find("textarea")[0].props.dir, "auto");
});

test("says who shares a voice when there are too few", async () => {
  const { view } = await page(Array.from({ length: 6 }, (_, i) => `Host ${i + 1}: Hello.`).join("\n"));
  const said = view.find("p").map(({ props }) => [props.children].flat().join(""));
  assert.ok(said.some((text) => /Host 5 and Host 6 share one/.test(text)), said.join("|"));
});
