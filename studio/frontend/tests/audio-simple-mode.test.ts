// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  AUDIO_CPP_REPO,
  audioCppModelFor,
  speaksInCopiedVoices,
} from "../src/features/audio/audio-cpp-catalog.ts";
import {
  DESIGN_LINE,
  JOB_WORKFLOW,
  fitsJob,
  isDesigned,
  isJob,
  jobOfModel,
  nameFitsJob,
  nameSings,
  toolOf,
} from "../src/features/audio/simple/jobs.ts";
import { leadRows } from "../src/features/model-picker/components/model-selector/recommended-fit.ts";
import { readSrc } from "./helpers/kit.ts";

const read = (path: string) => readSrc(`features/audio/${path}`);
const host = read("audio-page.tsx");
const starters = read("records/starter-models.ts");

const clip = (workflow: string, rest: object = {}, prompt = "") => ({
  audio: { workflow, role: null, mode: null, style: null, ...rest },
  media: { prompt },
});

test("a clip is listed under the tool that made it", () => {
  assert.equal(toolOf(clip("speak")), "speak");
  assert.equal(toolOf(clip("music", { mode: "song" })), "music");
  assert.equal(toolOf(clip("music", { mode: "sfx" })), "sounds");
  assert.equal(toolOf(clip("separate", { role: "vocals" })), "separate");
  assert.equal(toolOf(clip("separate", { role: "voice" })), "clean");
  assert.equal(toolOf(clip("separate", { role: "restored" })), "clean");
  assert.equal(toolOf({ audio: null }), null);
});

test("only a voice made from a description counts as one", () => {
  const made = clip("speak", { style: "An old sailor" }, DESIGN_LINE);
  assert.ok(isDesigned(made));
  assert.equal(toolOf(made), "design");
  assert.equal(toolOf(clip("speak", { style: "An old sailor" }, "Hello")), "speak");
  assert.equal(toolOf(clip("speak", {}, DESIGN_LINE)), "speak");
});

test("a model fits the very job, not only the page it belongs to", () => {
  const music = (...ids: string[]) => ({
    active_model: "x",
    audio_music: { modes: ids.map((id) => ({ id })) },
  });
  assert.ok(fitsJob(music("song"), "music", null));
  assert.ok(!fitsJob(music("song"), "music", "sounds"));
  assert.ok(fitsJob(music("sfx"), "music", "sounds"));
  assert.ok(!fitsJob(music("sfx"), "music", null));
  assert.ok(fitsJob(music("song", "sfx"), "music", "sounds"));
  assert.ok(fitsJob({ active_model: "x" }, "music", null));
  assert.ok(!fitsJob({ active_model: "x" }, "music", "sounds"));

  const splits = (goal: string) => ({ active_model: "x", audio_separation: { goal } });
  assert.ok(fitsJob(splits("stems"), "separate", null));
  assert.ok(!fitsJob(splits("stems"), "separate", "clean"));
  assert.ok(fitsJob(splits("voice"), "separate", "clean"));
  assert.ok(fitsJob(splits("restore"), "separate", "clean"));

  const speaks = (active_model: string, needs: string[] = []) => ({
    active_model,
    audio_required_inputs: needs,
  });
  assert.ok(fitsJob(speaks("PocketTTS-GGUF"), "speak", null));
  assert.ok(!fitsJob(speaks("PocketTTS-GGUF"), "speak", "design"));
  assert.ok(fitsJob(speaks("VoxCPM2-GGUF"), "speak", null));
  assert.ok(fitsJob(speaks("VoxCPM2-GGUF"), "speak", "design"));
  assert.ok(fitsJob(speaks("Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF"), "speak", "design"));
  assert.ok(!fitsJob(speaks("Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF"), "speak", null));
  assert.ok(!fitsJob(speaks("Maya1-GGUF", ["instruct"]), "speak", null));
  assert.ok(!fitsJob(null, "speak", null));
});

const starterIds = (part: string) =>
  [...part.matchAll(/starter\(\s*(?:"([^"]+)"|VOICE_ISOLATOR)/g)].map(([, id]) =>
    id
      ? `${AUDIO_CPP_REPO}/${id}`
      : (/const VOICE_ISOLATOR = "([^"]+)"/.exec(starters)?.[1] ?? ""),
  );

test("every suggested model exists", () => {
  const ids = starterIds(starters);
  assert.ok(ids.length > 24, String(ids.length));
  for (const id of ids) {
    const known = audioCppModelFor(id);
    assert.ok(known, `${id} is not in the catalogue`);
  }
});

test("the models suggested for a job can do it by their name", () => {
  const jobs = starters.slice(starters.indexOf("export const JOB_STARTERS"));
  for (const job of Object.keys(JOB_WORKFLOW)) {
    assert.ok(isJob(job));
    const from = jobs.indexOf(`  ${job}: [`);
    const ids = starterIds(jobs.slice(from, jobs.indexOf("\n  ],", from)));
    assert.ok(ids.length > 1, job);
    for (const id of ids)
      assert.ok(
        nameFitsJob(id, JOB_WORKFLOW[job], job, audioCppModelFor(id)?.goal ?? null),
        `${id} for ${job}`,
      );
  }
});

test("a model that does one job only opens that job's page", () => {
  assert.equal(jobOfModel("Stable-Audio-3-Small-SFX-GGUF", "music"), "sounds");
  assert.equal(jobOfModel("Stable-Audio-3-Medium-GGUF", "music"), null);
  assert.equal(jobOfModel("x", "separate", "voice"), "clean");
  assert.equal(jobOfModel("x", "separate", "stems"), null);
  assert.equal(jobOfModel("Qwen3-TTS-VoiceDesign", "speak"), "design");
  assert.equal(jobOfModel("PocketTTS-GGUF", "speak"), null);
});

test("a model's name says what it can do before it is open", () => {
  const id = (name: string) => `${AUDIO_CPP_REPO}/${name}`;
  assert.ok(nameFitsJob(id("Irodori-TTS-600M-v3-VoiceDesign-GGUF"), "speak", null));
  assert.ok(!nameFitsJob(id("Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF"), "speak", null));
  assert.ok(!nameSings(id("MiDashengLM-Gen-GGUF")));
  assert.ok(nameSings(id("ACE-Step1.5-GGUF")));
  assert.ok(speaksInCopiedVoices(id("KugelAudio-0-Open-GGUF")));
});

test("the models that copy voices are the ones the catalogue says do", () => {
  const id = (name: string) => `${AUDIO_CPP_REPO}/${name}`;
  assert.ok(speaksInCopiedVoices(id("PocketTTS-GGUF")));
  assert.ok(speaksInCopiedVoices(id("VoxCPM2-GGUF")));
  assert.ok(!speaksInCopiedVoices(id("Kokoro-82M-GGUF")));
  assert.ok(!speaksInCopiedVoices(id("Chatterbox-GGUF")));
});

test("the last choice of a voice or a connection is the one that speaks", () => {
  assert.equal(host.match(/setSpeakConnectionId\(null\);[^}]{0,120}?setVoiceToUse\(/g)?.length, 2);
  assert.match(host, /setVoiceToUse\(null\);\s*setSpeakConnectionId\(id\);/);
});

test("a page's own suggestions lead the shared model list", () => {
  const rows = ["a", "Repo/B", "c", "d"].map((id) => ({ id }));
  const ids = (lead?: string[]) => leadRows(lead, rows).map(({ id }) => id);
  assert.deepEqual(ids(["d", "repo/b", "missing"]), ["d", "Repo/B", "a", "c"]);
  assert.deepEqual(ids(), ["a", "Repo/B", "c", "d"]);
});
