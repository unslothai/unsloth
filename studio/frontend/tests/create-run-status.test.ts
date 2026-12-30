// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { runText } = loadWithStubs<{
  runText: (tile: { label: string; progress: number | null; run?: string; steps?: [number, number]; left?: string }) => string;
}>(new URL("../src/features/create/run-viewer.tsx", import.meta.url), {
  "@/components/media-viewer": {},
  "./composer": {},
  "react/jsx-runtime": {},
});

test("a running picture says its step and the time left, and no time before there is one", () => {
  assert.equal(runText({ label: "", progress: 0.1, steps: [1, 12] }), "Step 1 of 12");
  assert.equal(runText({ label: "", progress: 0.5, steps: [8, 12], left: "17s left" }), "Step 8 of 12 · 17s left");
  assert.equal(runText({ label: "Starting…", progress: null }), "Starting…");
  assert.equal(runText({ label: "", progress: 0.1, run: "Cell 1/2: Steps: 3", steps: [1, 3] }), "Cell 1/2: Steps: 3 · Step 1 of 3");
  assert.equal(runText({ label: "Starting…", progress: null, run: "Run 2/4" }), "Run 2/4 · Starting…");
  assert.equal(runText({ label: "Decoding… \u2022 40% · ~3s left", progress: 0.9 }), "Decoding… · 40% · ~3s left");
  assert.equal(runText({ label: "OpenAI is making the clip…", progress: 0.4 }), "OpenAI is making the clip… · 40%");
});

test("Images and Video hand the server's time left to the picture and to the prompt bar", () => {
  for (const [page, part] of [["images/images-page", "images"], ["video/video-page", "video"]]) {
    const text = readSrc(`features/${page}.tsx`);
    assert.match(text, /const timeLeft = [\s\S]{0,90}eta_seconds \?/);
    assert.match(text, /left: [^\n]*timeLeft\(step\) \?\? undefined/);
    assert.match(text, new RegExp(`data-testid="${part}-time-left"`));
  }
  assert.doesNotMatch(readSrc("features/create/create.css"), /data-count/);
});

test("Images, Video and Audio carry the same way to each other", () => {
  for (const page of ["images/images-page", "video/video-page", "audio/audio-page"])
    assert.match(readSrc(`features/${page}.tsx`), /<CreateHeader\s/);
  const header = readSrc("features/create/create-layout.tsx");
  assert.match(header.slice(header.indexOf("export function CreateHeader(")), /<MediaSwitch kind=\{kind\}/);
});

test("a compare grid names its cell where Create shows the run", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /const runTitle =[\s\S]{0,80}compareRun\?\.title\(genDone\)/);
  assert.match(page.slice(page.indexOf("<RunWall")), /^<RunWall[\s\S]{0,300}run=\{runTitle\}/);
});

test("the tools of Images and Video say what they do", () => {
  assert.match(readSrc("features/images/images-page.tsx"), /WORKFLOW_TABS\.map\(\(\{ id, label, icon, hint \}\)/);
  const video = readSrc("features/video/video-page.tsx");
  for (const id of ["create", "animate", "continue", "restyle"])
    assert.match(video, new RegExp(`id: "${id}",[\\s\\S]{0,90}hint: "`));
});
