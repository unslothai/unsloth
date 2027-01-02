// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  AUDIO_CPP_MODELS,
  AUDIO_CPP_REPO,
  audioCppModelFor,
} from "../src/features/audio/audio-cpp-catalog.ts";
import {
  DESIGN_LINE,
  JOB_WORKFLOW,
  isDesigned,
  isJob,
  jobOfTools,
  toolOf,
} from "../src/features/audio/simple/jobs.ts";
import { leadRows } from "../src/features/model-picker/components/model-selector/recommended-fit.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { servesTool, singsLyrics, speaksInCopiedVoices, toolForLoaded, toolsOf, toolsOfLoaded } =
  await import("../src/features/audio/model-tools.ts");
const { ALL_AUDIO_TOOLS, INTENTS, SIMPLE_TOOLS, clipGroupOf, intentsFor, tabOf } = await import(
  "../src/features/audio/simple/tools.ts"
);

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

test("an open model serves what its file serves, not all of its page", () => {
  const open = (...audio_tools: string[]) => ({ audio_tools });
  assert.deepEqual(toolsOfLoaded(open("sounds")), ["sounds"]);
  assert.deepEqual(toolsOfLoaded(open("music", "sounds")), ["music", "sounds"]);
  assert.equal(toolForLoaded(open("sounds"), "sounds"), "sounds");
  assert.equal(toolForLoaded(open("sounds"), "music"), "sounds");
  assert.equal(toolForLoaded(open("clean"), "separate"), "clean");
  assert.equal(toolForLoaded(open("design"), "speak"), "design");
  assert.equal(toolForLoaded(open("speak", "clone", "design"), "design"), "design");
  assert.equal(toolForLoaded(open("speak", "clone"), "design"), "speak");
  assert.equal(toolForLoaded(open("clone", "transcribe"), "transcribe"), "clone");
  assert.deepEqual(toolsOfLoaded({ audio_workflows: ["music"] }), ["music"]);
  assert.deepEqual(toolsOfLoaded({ audio_type: "minimax_music3" }), ["music"]);
  assert.deepEqual(toolsOfLoaded({}), ["speak"]);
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

test("the models suggested for a job can do it", () => {
  const jobs = starters.slice(starters.indexOf("export const JOB_STARTERS"));
  for (const job of Object.keys(JOB_WORKFLOW)) {
    assert.ok(isJob(job));
    const from = jobs.indexOf(`  ${job}: [`);
    const ids = starterIds(jobs.slice(from, jobs.indexOf("\n  ],", from)));
    assert.ok(ids.length > 1, job);
    for (const id of ids) assert.ok(servesTool({ id }, job), `${id} for ${job}`);
  }
});

test("a model that does one job only opens that job's page", () => {
  assert.equal(jobOfTools(["sounds"], "music"), "sounds");
  assert.equal(jobOfTools(["music", "sounds"], "music"), null);
  assert.equal(jobOfTools(["clean"], "separate"), "clean");
  assert.equal(jobOfTools(["separate"], "separate"), null);
  assert.equal(jobOfTools(["design"], "speak"), "design");
  assert.equal(jobOfTools(["clone", "design"], "clone"), null);
  assert.equal(jobOfTools(["clean"], "music"), null);
  assert.equal(jobOfTools(null, "speak"), null);
});

test("the bundled list says what a model does before the backend answers", () => {
  const id = (name: string) => `${AUDIO_CPP_REPO}/${name}`;
  assert.deepEqual(toolsOf({ id: id("Stable-Audio-3-Small-SFX-GGUF") }), ["sounds"]);
  assert.deepEqual(toolsOf({ id: id("Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF") }), ["design"]);
  assert.ok(servesTool({ id: id("Irodori-TTS-600M-v3-VoiceDesign-GGUF") }, "speak"));
  assert.ok(servesTool({ id: id("VoxCPM2-GGUF") }, "design"));
  assert.ok(!servesTool({ id: id("PocketTTS-GGUF") }, "design"));
  assert.ok(!singsLyrics(id("MiDashengLM-Gen-GGUF")));
  assert.ok(singsLyrics(id("ACE-Step1.5-GGUF")));
});

test("the models that copy voices are the ones the catalogue says do", () => {
  const speaks = (name: string) => speaksInCopiedVoices({ id: `${AUDIO_CPP_REPO}/${name}` });
  assert.ok(speaks("PocketTTS-GGUF"));
  assert.ok(speaks("VoxCPM2-GGUF"));
  assert.ok(speaks("KugelAudio-0-Open-GGUF"));
  assert.ok(!speaks("Kokoro-82M-GGUF"));
  assert.ok(!speaks("Chatterbox-GGUF"));
});

test("every tool a model can serve has a way in on the page", () => {
  const shown = new Set<string>([
    ...SIMPLE_TOOLS.map(({ id }) => id),
    ...Object.values(INTENTS).flatMap((group) => group.map(({ id }) => id)),
    ...ALL_AUDIO_TOOLS.map(({ id }) => id),
  ]);
  for (const { id } of AUDIO_CPP_MODELS) {
    const tools = toolsOf({ id }) ?? [];
    assert.deepEqual(tools.filter((tool) => !shown.has(tool)), [], id);
  }
});

test("every pillar surfaces its sub-modes in the intent strip and scopes clips cleanly", () => {
  assert.deepEqual(
    intentsFor("speak")?.map(({ id }) => id),
    ["speak", "story", "podcast", "clone"],
  );
  assert.deepEqual(
    intentsFor("voices")?.map(({ id }) => id),
    ["voices", "design"],
  );
  assert.deepEqual(
    intentsFor("music")?.map(({ id }) => id),
    ["music", "remix"],
  );
  assert.deepEqual(
    intentsFor("separate")?.map(({ id }) => id),
    ["clean", "separate"],
  );
  assert.equal(intentsFor("sounds"), null);
  assert.equal(intentsFor("convert"), null);
  assert.equal(intentsFor("edit"), null);
  assert.equal(intentsFor("transcribe"), null);

  assert.equal(tabOf("story"), "speak");
  assert.equal(tabOf("podcast"), "speak");
  assert.equal(tabOf("remix"), "music");
  assert.equal(tabOf("sounds"), "sounds");
  assert.equal(tabOf("convert"), "convert");
  assert.equal(tabOf("edit"), "edit");
  assert.equal(tabOf("clean"), "separate");
  assert.equal(tabOf("separate"), "separate");

  assert.equal(clipGroupOf("speak"), "speak");
  assert.equal(clipGroupOf("clone"), "speak");
  assert.equal(clipGroupOf("music"), "music");
  assert.equal(clipGroupOf("sounds"), "sounds");
  assert.equal(clipGroupOf("edit"), "edit");
  assert.equal(clipGroupOf("convert"), "convert");
  assert.equal(clipGroupOf("clean"), "separate");
  assert.equal(clipGroupOf("separate"), "separate");

  const base = { id: `${AUDIO_CPP_REPO}/Qwen3-TTS-12Hz-0.6B-Base-GGUF` };
  assert.ok(!servesTool(base, "speak"));
  assert.ok(servesTool(base, "clone"));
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
