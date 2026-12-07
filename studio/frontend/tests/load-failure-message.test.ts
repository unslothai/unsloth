// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";
import { loadFailureToastParts } from "../src/features/chat/lib/load-failure-message.ts";
import { LOAD_FAILURE_TOAST_DURATION } from "../src/lib/model-error-message.ts";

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

// Every error toast between the markers must outlive a window left in the background.
function assertPersistentErrorToasts(file: string, start: string, end: string, count: number) {
  const src = readSrc(file);
  const from = src.indexOf(start);
  assert.ok(from >= 0, `${file}: ${start}`);
  const region = src.slice(from, src.indexOf(end, from));
  const calls = [...region.matchAll(/toast\.error\(|modelErrorToast\(/g)].map((m) =>
    region.slice(m.index),
  );
  assert.equal(calls.length, count, `${file}: error toasts in the load failure path`);
  for (const call of calls) {
    const args = call.slice(0, call.indexOf(");"));
    assert.match(args, /duration: LOAD_FAILURE_TOAST_DURATION/, `${file}: ${args.slice(0, 80)}`);
  }
}

test("failed model loads stay on screen until they are closed (#21169)", () => {
  // Sonner never starts a close timer for an infinite duration.
  assert.equal(LOAD_FAILURE_TOAST_DURATION, Number.POSITIVE_INFINITY);
  const chat = "features/chat/hooks/use-chat-model-runtime.ts";
  assertPersistentErrorToasts(chat, "loadFailureToastParts(message)", "throw err;", 2);
  assertPersistentErrorToasts(chat, "modelErrorToast(message, {", "finally {", 1);
  for (const page of ["features/images/images-page.tsx", "features/video/video-page.tsx"]) {
    const start = "function reportLoadFailure(";
    assertPersistentErrorToasts(page, start, "\n}\n", page.includes("video") ? 4 : 3);
  }
  assertPersistentErrorToasts(
    "features/audio/hooks/use-audio-model-slot.ts",
    "const failure = audioFailureOf(error);",
    "} finally {",
    3,
  );
});
