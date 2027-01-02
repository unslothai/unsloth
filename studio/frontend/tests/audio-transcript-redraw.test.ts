// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
/* eslint-disable @typescript-eslint/no-explicit-any */

import assert from "node:assert/strict";
import test, { beforeEach } from "node:test";

import { type TranscriptContent, fixWord, spokenOf } from "../src/features/audio/transcript/spoken-words.ts";
import { isImeKey } from "../src/lib/ime-key.ts";
import { jsxRuntime, open, react as hooks } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const alike = (was: any, is: any) =>
  Object.keys(is).length === Object.keys(was).length && Object.keys(is).every((name) => Object.is(was[name], is[name]));
const react = {
  ...hooks,
  memo: (component: (props: any) => unknown, same = alike) =>
    function Kept(props: any) {
      const kept = hooks.useRef(null);
      if (!kept.current || !same(kept.current.props, props)) kept.current = { props, made: component(props) };
      return kept.current.made;
    },
};

let drawn: string[] = [];
let reads = 0;
let sound: any = null;

const jsx = (type: any, props: any, key?: string) => {
  if (/\btranscript-word\b/.test(props.className ?? "")) drawn.push(props.children);
  return jsxRuntime.jsx(type, props, key);
};
const load = (path: string) =>
  loadWithStubs<any>(
    new URL(`../src/features/audio/${path}`, import.meta.url),
    {
      react,
      "react/jsx-runtime": { ...jsxRuntime, jsx, jsxs: jsx },
      "@/lib/ime-key": { isImeKey },
      "@/lib/utils": { cn: (...parts: unknown[]) => parts.filter(Boolean).join(" ") },
      "@/features/library/audio-playback": { playbackSeconds: () => 0 },
      "../simple/source-context": { useAudioPageShown: () => true },
      "@/features/settings": { prefersReducedMotion: () => true },
      "../simple/use-edge-fade": { useEdgeFade: () => undefined },
    },
    { relativePassthrough: true },
  );

beforeEach(() => {
  drawn = [];
});

const segments = Array.from({ length: 40 }, (_, i) => ({ text: `This is turn number ${i} here.`, start: i * 5, end: i * 5 + 5, speaker: `S${i % 2}` }));
const details = { segments, words: [], speakers: [{ id: "S0" }, { id: "S1" }], source: { kind: "clip" }, duration: 200, language: "en" };

function transcript() {
  const words = load("transcript/transcript-words.tsx");
  const real = loadWithStubs<any>(new URL("../src/features/audio/transcript/spoken-words.ts", import.meta.url), {}, { relativePassthrough: true });
  const named = new Proxy({}, { get: (_all, name) => String(name) });
  return loadWithStubs<any>(
    new URL("../src/features/audio/simple/transcript-details.tsx", import.meta.url),
    {
      react,
      "react/jsx-runtime": jsxRuntime,
      "@hugeicons/core-free-icons": named,
      "@hugeicons/react": { HugeiconsIcon: "Icon" },
      "@/components/ui/dropdown-menu": named,
      "@/hooks/use-steady-actions": { useSteadyActions: (actions: object) => hooks.useState(actions)[0] },
      "@/lib/copy-icon": named,
      "@/lib/hugeicons-derived": named,
      "@/lib/tick-icon": named,
      "@/lib/utils": { cn: () => "" },
      "../components/waveform-peaks": { formatSeconds: String },
      "../records/colours": { speakerColour: String },
      "../records/getting-ready": { modelLabel: String },
      "../transcript-gallery": named,
      "../transcript/name-hints": { nameHints: () => [] },
      "../transcript/speaker-name": named,
      "../transcript/spoken-words": {
        ...real,
        spokenOf: (...args: unknown[]) => {
          reads += 1;
          return real.spokenOf(...args);
        },
      },
      "../transcript/transcript-document": { languageName: String, transcriptTitle: String },
      "../transcript/transcript-words": words,
      "../transcript/use-source-sound": { useSourceSound: () => sound },
      "../transcript/transcript.css": {},
      "./clip-details": { bringIntoView: () => undefined },
      "./look": named,
      "./use-keeps-focus": { useKeepsFocus: () => undefined },
      "./wave": named,
    },
    { relativePassthrough: true },
  ).TranscriptDetails;
}
const textOf = (all: typeof segments) => all.map(({ text }) => text).join(" ");
const heard = (over: object) => ({ sound: null, length: 200, playing: false, loaded: false, missing: false, toggle: () => undefined, jump: () => undefined, ...over });

async function shown(over: object = {}) {
  reads = 0;
  sound = heard({});
  const props: any = {
    seed: "a", title: "A", text: textOf(segments), details, names: {}, model: "m", saved: true, busy: false, menu: null, canFix: true, canUndo: false,
    onRename: () => undefined, onFix: () => undefined, onUndo: () => undefined, onSave: () => undefined, onCopy: () => undefined, onChat: () => undefined, onClose: () => undefined,
    ...over,
  };
  const view = open(transcript(), () => props);
  await view.settle();
  drawn = [];
  return { view, props };
}

test("the sound of a transcript arrives without drawing its words again", async () => {
  const { view } = await shown();
  assert.equal(reads, 1);
  sound = heard({ sound: { peaks: [], pauses: [] }, length: 200.01 });
  await view.settle();
  assert.equal(reads, 1);
  assert.deepEqual(drawn, []);
  sound = heard({ sound: { peaks: [], pauses: [[4, 5]] } });
  await view.settle();
  assert.equal(reads, 2);
  view.close();
});

test("the sound still times words that came without times", async () => {
  const { view } = await shown({ details: { ...details, segments: [], speakers: [], duration: 0 } });
  sound = heard({ sound: { peaks: [], pauses: [] }, length: 90 });
  await view.settle();
  assert.equal(reads, 2);
  view.close();
});

test("a fixed word draws its own turn, the others stay", async () => {
  const { view, props } = await shown();
  const next = segments.map((one, i) => (i === 7 ? { ...one, text: "This was turn number 7 here." } : one));
  props.text = textOf(next);
  props.details = { ...details, segments: next };
  await view.settle();
  assert.deepEqual(new Set(drawn), new Set("This was turn number 7 here.".split(" ")));
  const words = () => view.find("span").filter(({ props }) => props["data-word"] !== undefined).map(({ props }) => props.children).join(" ");
  assert.equal(words(), textOf(next));
  drawn = [];
  const longer = next.map((one, i) => (i === 38 ? { ...one, text: "This is a longer turn number 38 here." } : one));
  props.text = textOf(longer);
  props.details = { ...details, segments: longer };
  await view.settle();
  assert.equal(words(), textOf(longer));
  assert.ok(!drawn.includes("37") && drawn.includes("38") && drawn.includes("39"));
  view.close();
});

test("a turn is drawn again when only the confidence of a word changed", async () => {
  const timed = segments.flatMap(({ text, start }) => text.split(" ").map((word, i) => ({ word, start: start + i, end: start + i + 1, confidence: 0.9 })));
  const { view, props } = await shown({ details: { ...details, words: timed } });
  props.details = { ...details, words: timed.map((word, i) => (i === 3 ? { ...word, confidence: 0.2 } : word)) };
  await view.settle();
  assert.deepEqual(new Set(drawn), new Set(segments[0].text.split(" ")));
  assert.equal(view.find("span").filter(({ props }) => /decoration-dotted/.test(props.className ?? "")).length, 1);
  view.close();
});

const said = (text: string, speaker: string, start: number) => ({ text, speaker, start, end: start + 1 });
for (const [where, segments] of [
  ["in the same turn", []],
  ["in the next turn", [said("Jon", "S0", 0), said("Jon", "S1", 1), said("tomorrow", "S0", 2)]],
] as const)
  test(`Tab after deleting a word opens an identical word ${where} with its own text`, async () => {
    let content: TranscriptContent = { text: "Jon Jon tomorrow", segments: [...segments], words: [] };
    const edits: string[] = [];
    const view = open(load("transcript/transcript-words.tsx").TranscriptWords, () => {
      const spoken = spokenOf(content.text, { ...content, duration: 3 });
      return {
        spoken, plainText: segments.length === 0, fixing: true, playing: false, loaded: false, canPlay: false,
        colorOf: () => "", nameOf: null,
        onFix: (index: number, typed: string) => {
          edits.push(typed);
          content = fixWord(content, spoken, index, typed);
        },
      };
    });
    const field = () => view.find("input")[0].props;
    const typeAndFinish = async (value: string, key: string) => {
      field().onChange({ target: { value } });
      await view.settle();
      const input = field();
      input.onKeyDown({ key, nativeEvent: {}, stopPropagation() {}, preventDefault() {} });
      input.onBlur();
      await view.settle();
    };

    await view.settle();
    view.find("div", { role: "group" })[0].props.onClick({ target: { closest: () => ({ dataset: { word: "0" } }) } });
    await view.settle();
    await typeAndFinish("", "Tab");
    assert.equal(content.text, "Jon tomorrow");
    assert.equal(field().value, "Jon");
    await typeAndFinish("John", "Enter");
    assert.deepEqual(edits, ["", "John"]);
    assert.equal(content.text, "John tomorrow");
    assert.equal(view.find("input").length, 0);
    view.close();
  });

test("each turn of a long transcript keeps the height of its words", async () => {
  const { view } = await shown({ text: "First paragraph.\nSecond paragraph.", details: { ...details, segments: [], speakers: [], duration: 0 } });
  const said = view.find("div", { role: "group", "aria-label": "What was said" })[0];
  // WebKit 18 shrinks auto rows of content-visibility: auto turns to fit the scroll box.
  assert.match(said.props.className, /\bauto-rows-max\b/);
  assert.equal(view.find("div").filter(({ props }) => /\btranscript-turn\b/.test(props.className ?? "")).length, 2);
  view.close();
});
