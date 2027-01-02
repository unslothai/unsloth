// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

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

const EDIT_TRANSCRIPTION = /useReferenceTranscribe\(\{[^}]*purpose: "edit"/;

test("Edit Words identifies its temporary transcription", () => {
  assert.match(readSrc("features/audio/hooks/use-edit-generation.ts"), EDIT_TRANSCRIPTION);
});

test("a new recording cancels the previous one's transcription", () => {
  const hook = readSrc("features/audio/hooks/use-edit-generation.ts");
  assert.match(
    hook,
    /useEffect\(\(\) => cancelTranscribe, \[sourceId, cancelTranscribe\]\);/,
  );
});
