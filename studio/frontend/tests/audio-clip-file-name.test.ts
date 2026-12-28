// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { clipFileName } = await import(
  "../src/features/audio/clip-file-name.ts"
);

test("clip file names read '<prompt> - <Workflow>.wav' instead of the clip id", () => {
  const cases: [Parameters<typeof clipFileName>[0], string][] = [
    [
      { prompt: "Hello there.", workflow: "speak" },
      "Hello there - Speech.wav",
    ],
    [{ prompt: "lofi beat", workflow: "music" }, "lofi beat - Music.wav"],
    [
      { prompt: "song.wav → Alice", workflow: "convert" },
      "song.wav → Alice - Change voice.wav",
    ],
    [{ prompt: "Hi", audio_type: "orpheus" }, "Hi - Speech.wav"],
    [
      { prompt: "Line one\n\n  line two", workflow: "clone" },
      "Line one line two - Copied voice.wav",
    ],
    [{ prompt: 'a/b:c*?"<>|', workflow: "edit" }, "a_b_c______ - Edit words.wav"],
    [{ prompt: "  ", workflow: "speak" }, "Audio - Speech.wav"],
    [{ prompt: null, workflow: "separate" }, "Audio - Clean & split.wav"],
  ];
  for (const [clip, want] of cases) {
    assert.equal(clipFileName(clip), want);
  }
  const long = clipFileName({ prompt: "語".repeat(500), workflow: "speak" });
  assert.equal(long, `${"語".repeat(60)} - Speech.wav`);
  assert.ok(new TextEncoder().encode(long).byteLength <= 255);
});

test("audio downloads go through the native save boundary, never a raw anchor", async () => {
  const { readdir, readFile } = await import("node:fs/promises");
  const root = new URL("../src/features/audio/", import.meta.url);
  const files = (await readdir(root, { recursive: true })).filter((name) =>
    /\.tsx?$/.test(name),
  );
  for (const name of files) {
    const source = await readFile(new URL(name, root), "utf8");
    assert.doesNotMatch(
      source,
      /createElement\(["']a["']\)|\.download\s*=/,
      name,
    );
  }
});
