// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { beforeEach } from "node:test";
import * as zustand from "zustand";
import * as middleware from "zustand/middleware";

import type { VoiceCard } from "../src/features/audio/records/voice-cards.ts";
import * as storyLines from "../src/features/audio/story/story-lines.ts";
import * as storyVoices from "../src/features/audio/story/story-voices.ts";
import type { StoryJob } from "../src/features/audio/story/story-run.ts";
import { settleEach } from "../src/lib/settle-each.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Asked = { workflow: string; text: string; options: object; inputs?: { reference: object }; part?: boolean };
let asked: Asked[] = [];
let joined: { lines: { clip_id: string; text: string; voice_id?: string }[]; title: string; kind: string }[] = [];
let deleted: string[] = [];
const lost = new Set<string>();
let checking: Promise<void> | undefined;
let session = 0;
const deletes = { open: 0, peak: 0 };
let greeted: string[] = [];
let failing: (text: string) => string | null = () => null;
let refusedWith: number | undefined;
let joinFails: () => string | null = () => null;
let hold: (text: string) => Promise<void> | null = () => null;
let count = 0;

const disk = new Map<string, string>();
const load = () => loadWithStubs<typeof import("../src/features/audio/story/story-run.ts")>(
  new URL("../src/features/audio/story/story-run.ts", import.meta.url),
  {
    zustand,
    "zustand/middleware": middleware,
    "@/features/characters/guarded-storage": {
      guardedLocalStorage: {
        getItem: (name: string) => disk.get(name) ?? null,
        setItem: (name: string, value: string) => void disk.set(name, value),
        removeItem: (name: string) => void disk.delete(name),
      },
    },
    "@/features/auth": { getAuthSessionEpoch: () => session },
    "@/lib/settle-each": { settleEach },
    "./story-lines": storyLines,
    "./story-voices": storyVoices,
    "../api": {
      runAudio: async (request: Asked) => {
        asked.push(request);
        const id = `clip${++count}`;
        await hold(request.text);
        const problem = failing(request.text);
        if (problem) throw Object.assign(new Error(problem), { status: refusedWith });
        return { clips: [{ id, url: `/${id}` }] };
      },
      deleteAudioClip: async (id: string) => {
        deleted.push(id);
        deletes.open += 1;
        deletes.peak = Math.max(deletes.peak, deletes.open);
        await Promise.resolve();
        deletes.open -= 1;
      },
      fetchAudioBlob: async () => new Blob(["x"]),
      audioFileAlive: async (id: string) => {
        await checking;
        return !lost.has(id);
      },
    },
    "../audio-run-request": { sourceFileUrl: ({ id }: { id: string }) => id },
    "../records/sound-tools-api": {
      joinClips: async (body: (typeof joined)[number]) => {
        const problem = joinFails();
        if (problem) throw new Error(problem);
        joined.push(body);
        return { id: `story${joined.length}`, duration_s: 9 };
      },
    },
    "../records/when-ready": { greetNewClip: async (id: string) => void greeted.push(id) },
  },
);
const run = load();
const { useStoryRun, useStoryDesk, readTheStory, pauseTheStory, stopTheStory, storyModelIs, tryAgain, finishWithout, startOver, timeLeft, onStoryMade, deskFor } = run;
const state = () => useStoryRun.getState();

const HEART = { id: "made:heart", name: "Heart", option: "af_heart", saved: null } as unknown as VoiceCard;
const WALTER = { id: "w1", name: "Walter", option: null, saved: { id: "w1", transcript: "Morning." } } as unknown as VoiceCard;
const line = (id: string, spoken: string, voice = HEART) => ({ id, spans: [id], text: `“${spoken}”`, spoken, speaker: "Iris", voice, gap: 0.1 });
const job = (...parts: ReturnType<typeof line>[][]): StoryJob => ({
  text: "t",
  kind: "story",
  model: "m",
  voiceOption: "voice",
  sayings: [],
  parts: parts.map((lines, i) => ({ title: `Part ${i + 1}`, prompt: "p", lines })),
});
const holdAt = (words: string) => {
  let release: () => void = () => undefined;
  const gate = new Promise<void>((go) => {
    release = go;
  });
  hold = (text) => (text === words ? gate : null);
  return () => release();
};
const until = async (phase: string) => {
  for (let i = 0; i < 400 && state().phase !== phase; i += 1) await new Promise((go) => setTimeout(go, 1));
  assert.equal(state().phase, phase);
};

beforeEach(() => {
  startOver();
  onStoryMade(null);
  storyModelIs(null);
  asked = [];
  joined = [];
  deleted = [];
  lost.clear();
  checking = undefined;
  greeted = [];
  failing = () => null;
  refusedWith = undefined;
  joinFails = () => null;
  hold = () => null;
});

test("reads each line in its voice and joins them in order", async () => {
  const made: string[] = [];
  onStoryMade((id) => made.push(id));
  readTheStory(job([line("a", "One."), line("b", "Two.", WALTER), line("c", "One.")]));
  await until("done");
  assert.deepEqual(asked.map(({ workflow, text }) => [workflow, text]), [["speak", "One."], ["clone", "Two."]]);
  assert.deepEqual(asked[0].options, { voice: "af_heart" });
  assert.deepEqual(asked[1].inputs?.reference, { voice_id: "w1" });
  assert.ok(asked.every(({ part }) => part));
  assert.deepEqual(joined[0].lines.map(({ text }) => text), ["“One.”", "“Two.”", "“One.”"]);
  assert.deepEqual(joined[0].lines.map(({ voice_id }) => voice_id), [HEART.id, WALTER.id, HEART.id]);
  assert.equal(joined[0].lines[0].clip_id, joined[0].lines[2].clip_id);
  assert.deepEqual([made, greeted, state().made], [["story1"], [], {}]);
});

test("stops, keeps what is made, and goes on from there", async () => {
  let release = () => {};
  const gate = new Promise<void>((go) => {
    release = go;
  });
  hold = (text) => (text === "Two." ? gate : null);
  readTheStory(job([line("a", "One."), line("b", "Two."), line("c", "Three.")]));
  while (asked.length < 2) await new Promise((go) => setTimeout(go, 1));
  stopTheStory();
  assert.equal(state().phase, "stopped");
  readTheStory(job([line("a", "One."), line("b", "Two."), line("c", "Three.")]));
  release();
  await until("done");
  assert.equal(asked.length, 3);
  assert.equal(joined[0].lines.length, 3);
  assert.deepEqual(greeted, ["story1"]);
});

test("a line that fails is tried twice, then left for the reader to decide", async () => {
  failing = (text) => (text === "Two." ? "Out of memory." : null);
  const three = job([line("a", "One."), line("b", "Two."), line("c", "Three.")]);
  readTheStory(three);
  await until("trouble");
  assert.equal(asked.filter(({ text }) => text === "Two.").length, 2);
  assert.deepEqual(state().failed, { b: "Out of memory." });
  assert.equal(joined.length, 0);
  failing = () => null;
  tryAgain(three, "b");
  await until("done");
  assert.equal(asked.length, 5);
  assert.equal(joined[0].lines.length, 3);
});

test("a line that failed is tried in the voice chosen since", async () => {
  failing = (text) => (text === "Two." ? "Out of memory." : null);
  readTheStory(job([line("a", "One."), line("b", "Two.")]));
  await until("trouble");
  failing = () => null;
  tryAgain(job([line("a", "One."), line("b", "Two.", WALTER)]));
  await until("done");
  assert.deepEqual(asked.map(({ workflow, text }) => [workflow, text]).slice(-1), [["clone", "Two."]]);
  assert.equal(asked.length, 4);
});

test("a new voice in one chapter leaves the finished ones alone", async () => {
  failing = (text) => (text === "Three." ? "No." : null);
  readTheStory(job([line("a", "One.")], [line("b", "Two."), line("c", "Three.")]));
  await until("trouble");
  failing = () => null;
  readTheStory(job([line("a", "One.")], [line("b", "Two.", WALTER), line("c", "Three.")]));
  await until("done");
  assert.deepEqual(joined.map(({ title }) => title), ["Part 1", "Part 2"]);
  assert.deepEqual(state().clips.map(({ id, part }) => [id, part]), [["story1", 0], ["story2", 1]]);
});

test("another model stops the reading before it changes voice", async () => {
  hold = (text) => {
    if (text === "Two.") storyModelIs("other");
    return null;
  };
  readTheStory(job([line("a", "One."), line("b", "Two."), line("c", "Three.")]));
  await until("stopped");
  assert.deepEqual([asked.length, state().error, state().ready], [2, "Another model was loaded.", 2]);
});

test("a line refused for another model stops the reading at once, and it goes on from there", async () => {
  failing = (text) => (text === "Two." ? "The audio model changed." : null);
  refusedWith = 409;
  const story = job([line("a", "One."), line("b", "Two."), line("c", "Three.")]);
  readTheStory(story);
  await until("stopped");
  assert.deepEqual([asked.length, state().error, state().ready, state().failed], [2, "The audio model changed.", 1, {}]);
  failing = () => null;
  readTheStory(story);
  await until("done");
  assert.deepEqual(asked.map(({ text }) => text), ["One.", "Two.", "Two.", "Three."]);
});

test("makes way for another model once its line is read, and goes on from there", async () => {
  const release = holdAt("One.");
  const story = job([line("a", "One."), line("b", "Two.")]);
  readTheStory(story);
  let clear = false;
  const paused = pauseTheStory().then(() => {
    clear = true;
  });
  await new Promise((go) => setTimeout(go, 5));
  assert.equal(clear, false);
  release();
  await paused;
  assert.deepEqual([state().phase, state().ready, asked.length], ["stopped", 1, 1]);
  readTheStory(story);
  await until("done");
  assert.equal(asked.length, 2);
});

test("what was decided for one story stays through an edit and leaves with it", () => {
  const story = `"Yes," said Tom.\n\n"No."\n\nIt rained on the old town all day long.`;
  deskFor(story);
  useStoryDesk.setState({ choices: { "no#0": "Old Tom" }, skipped: ["Chapter 1"], picks: { tom: "w1" } });
  deskFor(`${story} Then it stopped.`);
  assert.deepEqual(useStoryDesk.getState().choices, { "no#0": "Old Tom" });
  deskFor(`"Will you?" asked Anna.\n\n"No."\n\n"Please," said Anna.`);
  const { choices, skipped, picks } = useStoryDesk.getState();
  assert.deepEqual([choices, skipped, picks], [{}, [], { tom: "w1" }]);
});

test("a reload keeps what was decided for the story, and only for it", () => {
  const story = Array.from({ length: 3000 }, (_, i) => `"Line ${i} of the lamp story," said Tom.`).join("\n\n");
  const decided = { choices: { "no|#0": "Mina" }, picks: { tom: "w1" }, skipped: ["Chapter 1#0"], added: ["Old man"], voices: { tom: "w1" }, episode: { model: "kokoro", lines: [], swaps: { tom: "w1" } } };
  deskFor(story);
  useStoryDesk.setState(decided);
  const again = load();
  const { text, ...kept } = again.useStoryDesk.getState();
  assert.deepEqual(kept, decided);
  assert.ok(text.length < story.length);
  again.deskFor(`${story}\n\nThe end.`);
  assert.deepEqual(again.useStoryDesk.getState().choices, decided.choices);
  load().deskFor(`"Will you?" asked Anna.\n\n"No."\n\nOld man: Rain.`);
  assert.deepEqual(load().useStoryDesk.getState(), {
    text: `"Will you?" asked Anna.\n\n"No."\n\nOld man: Rain.`,
    choices: {},
    picks: { tom: "w1" },
    skipped: [],
    added: ["Old man"],
    voices: {},
    episode: null,
  });
});

test("can finish without a line", async () => {
  failing = (text) => (text === "Two." ? "Out of memory." : null);
  readTheStory(job([line("a", "One."), line("b", "Two.")]));
  await until("trouble");
  finishWithout();
  await until("done");
  assert.deepEqual(joined[0].lines.map(({ text }) => text), ["“One.”"]);
});

test("stops when the model is gone instead of failing every line", async () => {
  failing = () => "No model is loaded.";
  readTheStory(job([..."abcdefgh"].map((id) => line(id, `Line ${id}.`))));
  await until("stopped");
  assert.equal(asked.length, 6);
  assert.deepEqual([state().error, state().failed], ["No model is loaded.", {}]);
});

test("a chapter at a time, and a finished one is not read again", async () => {
  failing = (text) => (text === "Two." ? "No." : null);
  const both = job([line("a", "One.")], [line("b", "Two.")]);
  readTheStory(both);
  await until("trouble");
  assert.deepEqual(joined.map(({ title }) => title), ["Part 1"]);
  failing = () => null;
  readTheStory(both);
  await until("done");
  assert.deepEqual(joined.map(({ title }) => title), ["Part 1", "Part 2"]);
  assert.equal(asked.filter(({ text }) => text === "One.").length, 1);
});

test("a page opened again reads on after the finished chapters", async (t) => {
  const store = new Map<string, string>();
  const real = Object.getOwnPropertyDescriptor(globalThis, "window");
  const localStorage = {
    getItem: (name: string) => store.get(name) ?? null,
    setItem: (name: string, value: string) => void store.set(name, value),
    removeItem: (name: string) => void store.delete(name),
  };
  Object.defineProperty(globalThis, "window", { configurable: true, value: { localStorage } });
  t.after(() => (real ? Object.defineProperty(globalThis, "window", real) : Reflect.deleteProperty(globalThis, "window")));
  const both = job([line("a", "One.")], [line("b", "Two.")]);
  const finish = async (page: ReturnType<typeof load>) => {
    for (let i = 0; i < 400 && page.useStoryRun.getState().phase !== "done"; i += 1) await new Promise((go) => setTimeout(go, 1));
    assert.equal(page.useStoryRun.getState().phase, "done");
  };
  const release = holdAt("Two.");
  const closed = load();
  closed.readTheStory(both);
  for (let i = 0; i < 400 && closed.useStoryRun.getState().joined.length < 1; i += 1) await new Promise((go) => setTimeout(go, 1));
  hold = () => null;
  const opened = load();
  opened.readTheStory(both);
  assert.deepEqual(opened.useStoryRun.getState().clips.map(({ id, title }) => [id, title]), [["story1", "Part 1"]]);
  await finish(opened);
  assert.deepEqual(joined.map(({ title }) => title), ["Part 1", "Part 2"]);
  assert.equal(asked.filter(({ text }) => text === "One.").length, 1);

  const again = load();
  again.readTheStory(both);
  await finish(again);
  assert.equal(asked.filter(({ text }) => text === "One.").length, 2);
  release();
});

test("a finished chapter deleted from the history is read again", async () => {
  failing = (text) => (text === "Two." ? "No." : null);
  const both = job([line("a", "One.")], [line("b", "Two.")]);
  readTheStory(both);
  await until("trouble");
  lost.add(state().clips[0].id);
  failing = () => null;
  readTheStory(both);
  await until("done");
  assert.deepEqual(joined.map(({ title }) => title), ["Part 1", "Part 1", "Part 2"]);
  assert.deepEqual(state().clips.map(({ part }) => part), [0, 1]);
});

test("a check that ends after Stop leaves the next run's chapters alone", async () => {
  failing = (text) => (text === "Three." ? "No." : null);
  const three = job([line("a", "One.")], [line("b", "Two.")], [line("c", "Three.")]);
  readTheStory(three);
  await until("trouble");
  lost.add(state().clips[0].id);
  let answer = () => {};
  checking = new Promise((done) => (answer = done));
  readTheStory(three);
  stopTheStory();
  readTheStory({ ...three, parts: three.parts.slice(1) });
  stopTheStory();
  answer();
  await new Promise((go) => setTimeout(go, 5));
  assert.deepEqual(state().joined, [0]);
});

test("a part deleted from the history is made again", async () => {
  let once = true;
  joinFails = () => {
    if (!once) return null;
    once = false;
    return "The audio for line 2 is no longer in your history.";
  };
  readTheStory(job([line("a", "One."), line("b", "Two.")]));
  await until("done");
  assert.deepEqual(asked.map(({ text }) => text), ["One.", "Two.", "Two."]);
});

test("a join that fails keeps the lines", async () => {
  joinFails = () => "The disk is full.";
  readTheStory(job([line("a", "One.")]));
  await until("stopped");
  assert.equal(state().error, "The disk is full.");
  assert.equal(state().ready, 1);
  joinFails = () => null;
  readTheStory(job([line("a", "One.")]));
  await until("done");
  assert.equal(asked.length, 1);
});

test("starting over deletes the parts", async () => {
  joinFails = () => "The disk is full.";
  readTheStory(job([line("a", "One.")]));
  await until("stopped");
  startOver();
  assert.equal(deleted.length, 1);
  assert.equal(state().phase, "idle");
});

test("the parts of a long story are deleted a few at a time", async () => {
  joinFails = () => "The disk is full.";
  readTheStory(job(Array.from({ length: 300 }, (_, i) => line(`l${i}`, `Line ${i}.`))));
  await until("stopped");
  deletes.peak = 0;
  startOver();
  await until("idle");
  while (deletes.open > 0 || deleted.length < 300) await new Promise((go) => setTimeout(go, 1));
  assert.equal(new Set(deleted).size, 300);
  assert.ok(deletes.peak <= 16, `${deletes.peak} at once: a browser drops requests past about a thousand`);
});

test("parts still waiting at a sign-out are not deleted for the next account", async () => {
  joinFails = () => "The disk is full.";
  readTheStory(job(Array.from({ length: 300 }, (_, i) => line(`l${i}`, `Line ${i}.`))));
  await until("stopped");
  deleted = [];
  startOver();
  session += 1;
  await new Promise((go) => setTimeout(go, 20));
  assert.ok(deleted.length <= 16, `${deleted.length} deleted`);
});

test("a stopped story keeps its lines while another is read", async () => {
  const release = holdAt("Four.");
  const book = { ...job([line("a", "One."), line("b", "Two."), line("c", "Three."), line("d", "Four.")]), text: "book" };
  readTheStory(book);
  while (asked.length < 4) await new Promise((go) => setTimeout(go, 1));
  stopTheStory();
  release();
  readTheStory({ ...job([line("a", "Short.")]), text: "short" });
  await until("done");
  assert.deepEqual(deleted, []);
  asked = [];
  readTheStory(book);
  await until("done");
  assert.deepEqual(asked.map(({ text }) => text), []);
  assert.equal(joined.at(-1)?.lines.length, 4);
});

test("time left comes only from lines that were timed", () => {
  const all = job([line("a", "x".repeat(100)), line("b", "y".repeat(200))]);
  const measured = { letters: 100, ms: 1000, lines: 2 };
  assert.equal(timeLeft({ job: all, measured, made: {}, joined: [] }), null);
  assert.equal(timeLeft({ job: all, measured: { ...measured, lines: 3 }, made: {}, joined: [] }), 3000);
});
