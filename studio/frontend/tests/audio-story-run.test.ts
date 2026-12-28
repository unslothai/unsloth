// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { beforeEach } from "node:test";
import * as zustand from "zustand";

import type { VoiceCard } from "../src/features/audio/records/voice-cards.ts";
import * as storyLines from "../src/features/audio/story/story-lines.ts";
import type { StoryJob } from "../src/features/audio/story/story-run.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Asked = { workflow: string; text: string; options: object; inputs?: { reference: object }; part?: boolean };
let asked: Asked[] = [];
let joined: { lines: { clip_id: string; text: string }[]; title: string; kind: string }[] = [];
let deleted: string[] = [];
let greeted: string[] = [];
let failing: (text: string) => string | null = () => null;
let joinFails: () => string | null = () => null;
let hold: (text: string) => Promise<void> | null = () => null;
let count = 0;

const run = loadWithStubs<typeof import("../src/features/audio/story/story-run.ts")>(
  new URL("../src/features/audio/story/story-run.ts", import.meta.url),
  {
    zustand,
    "zustand/middleware": { persist: (create: unknown) => create },
    "./story-lines": storyLines,
    "../api": {
      runAudio: async (request: Asked) => {
        asked.push(request);
        const id = `clip${++count}`;
        await hold(request.text);
        const problem = failing(request.text);
        if (problem) throw new Error(problem);
        return { clips: [{ id, url: `/${id}` }] };
      },
      deleteAudioClip: async (id: string) => void deleted.push(id),
      fetchAudioBlob: async () => new Blob(["x"]),
    },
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
const { useStoryRun, useStoryDesk, readTheStory, stopTheStory, storyModelIs, tryAgain, finishWithout, startOver, timeLeft, onStoryMade, deskFor } = run;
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
  greeted = [];
  failing = () => null;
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

test("time left comes only from lines that were timed", () => {
  const all = job([line("a", "x".repeat(100)), line("b", "y".repeat(200))]);
  const measured = { letters: 100, ms: 1000, lines: 2 };
  assert.equal(timeLeft({ job: all, measured, made: {}, joined: [] }), null);
  assert.equal(timeLeft({ job: all, measured: { ...measured, lines: 3 }, made: {}, joined: [] }), 3000);
});
