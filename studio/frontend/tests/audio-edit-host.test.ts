// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("the recording to edit is one person, as long as Edit takes, and never a saved voice", () => {
  const boxes = readSrc("features/audio/simple/tool-boxes.tsx");
  const ask = boxes.slice(boxes.indexOf("  edit: {"), boxes.indexOf("  separate: {"));
  assert.match(ask, /up to \$\{EDIT_SOURCE_MAX_SECONDS\} seconds/);
  assert.doesNotMatch(ask, /voice: true/);
  assert.match(boxes, /ask=\{ASKS\.edit\}[\s\S]{0,400}?seconds=\{EDIT_SOURCE_MAX_SECONDS\}/);
});

test("a history pick fills the transcript only with speech, not a Music description or a file name", async () => {
  const { clipReference } = await import(
    "../src/features/audio/audio-run-request.ts"
  );
  const clip = { id: "c1", duration_s: 4, reference_name: "take.wav" };
  const rows: [string, string, string | null][] = [
    ["Hello there.", "edit", "Hello there."],
    ["calm piano", "music", null],
    ["take.wav", "edit", null],
    ["Golden Hour.mp3", "separate", null],
  ];
  for (const [prompt, workflow, transcript] of rows) {
    const ref = clipReference({ ...clip, prompt, workflow });
    assert.equal(ref.transcript, transcript, prompt);
  }
  assert.equal(clipReference({ ...clip, prompt: "take.wav" }).name, "take.wav");
});

test("a new recording cancels the previous one's transcription", () => {
  const hook = readSrc("features/audio/hooks/use-edit-generation.ts");
  assert.match(
    hook,
    /useEffect\(\(\) => cancelTranscribe, \[sourceId, cancelTranscribe\]\);/,
  );
});
