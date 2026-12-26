// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";
import { loadFailureToastParts } from "../src/features/chat/lib/load-failure-message.ts";

test("runtime output and log path stay out of the toast", () => {
  const message =
    "Couldn't allocate memory. Try lowering the context length.\n\nllama-server output:\ncudaMalloc failed: out of memory\n\nFull log: /tmp/llama.log";
  assert.deepEqual(loadFailureToastParts(message), {
    summary: "Couldn't allocate memory. Try lowering the context length.",
    detail: "",
  });
  assert.ok(
    message.includes("cudaMalloc failed"),
    "the original error remains copyable",
  );
});

test("a log path without output is also kept out of the toast", () => {
  assert.deepEqual(
    loadFailureToastParts("Couldn't start.\n\nFull log: /tmp/llama.log"),
    {
      summary: "Couldn't start.",
      detail: "",
    },
  );
});

test("ordinary multiline guidance is preserved", () => {
  assert.deepEqual(
    loadFailureToastParts(
      "Load refused.\nTry again after the current task finishes.",
    ),
    {
      summary: "Load refused.",
      detail: "Try again after the current task finishes.",
    },
  );
});

test("only diagnostic block boundaries are stripped", () => {
  const message = "Check llama-server output: for details.";
  assert.deepEqual(loadFailureToastParts(message), {
    summary: message,
    detail: "",
  });
});

const TRACK = "trackLoadFailureToast(";

function assertTimedTrackedErrorToasts(file: string, start: string, end: string, count: number) {
  const src = readSrc(file);
  const from = src.indexOf(start);
  assert.ok(from >= 0, `${file}: ${start}`);
  const region = src.slice(from, src.indexOf(end, from));
  const calls = [...region.matchAll(/toast\.error\(|modelErrorToast\(/g)];
  assert.equal(calls.length, count, `${file}: error toasts in the load failure path`);
  for (const { index } of calls) {
    const args = region.slice(index, region.indexOf(");", index));
    assert.match(args, /duration: LOAD_FAILURE_TOAST_DURATION/, `${file}: ${args.slice(0, 80)}`);
    assert.equal(src.slice(from + index - TRACK.length, from + index), TRACK, `${file}: ${args.slice(0, 80)}`);
  }
}

test("failed model loads use the 30 s timer and are tracked for the next successful load (#21169)", () => {
  const chat = "features/chat/hooks/use-chat-model-runtime.ts";
  assertTimedTrackedErrorToasts(chat, "loadFailureToastParts(message)", "throw err;", 2);
  assertTimedTrackedErrorToasts(chat, "modelErrorToast(message, {", "finally {", 1);
  for (const page of ["features/images/images-page.tsx", "features/video/video-page.tsx"]) {
    const start = "function reportLoadFailure(";
    assertTimedTrackedErrorToasts(page, start, "\n}\n", page.includes("video") ? 4 : 3);
  }
  assertTimedTrackedErrorToasts(
    "features/audio/hooks/use-audio-model-slot.ts",
    "const failure = audioFailureOf(error);",
    "} finally {",
    3,
  );
});

test("every successful load clears earlier load failures", () => {
  const pins: [string, RegExp][] = [
    ["features/chat/hooks/use-chat-model-runtime.ts", /dismissLoadFailureToasts\(\);\s*if \(loadToastDismissedRef\.current\) \{\s*showLoadedToast/],
    ["features/chat/hooks/use-chat-model-runtime.ts", /dismissLoadFailureToasts\(\);\s*toast\.success\(`\$\{displayName\} loaded on the NPU`/],
    ["features/images/images-page.tsx", /dismissLoadFailureToasts\(\);\s*toast\.success\("Model loaded"/],
    ["features/video/video-page.tsx", /dismissLoadFailureToasts\(\);\s*toast\.success\("Model loaded"/],
    ["features/audio/hooks/use-audio-model-slot.ts", /isTtsAudioType\(res\.audio_type\)\) \|\| chatModelReadsAloud\(res\)\) \{\s*dismissLoadFailureToasts\(\);/],
  ];
  for (const [file, pin] of pins) assert.match(readSrc(file), pin, file);
});
