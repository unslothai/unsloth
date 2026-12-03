// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  isContextOrMemoryLoadFailure,
  loadFailureToastParts,
} from "../src/features/chat/lib/load-failure-message.ts";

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

test("detects OOM and context-length load failures for quick-adjust recovery", () => {
  const memoryFailures = [
    "Couldn't allocate memory. Try lowering the context length.\n\nllama-server output:\ncudaMalloc failed: out of memory",
    "A context of 80,000 tokens does not fit in this Mac's unified memory with this model. Lower the context to 16,384 or less.",
    "No context fits in this Mac's unified memory with this model.",
    "llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers",
    "common_init_: failed to create context with model '/m/model.gguf'",
    "vk::OutOfDeviceMemoryError while allocating KV cache",
    "Not enough memory to load model at 65536 context window",
  ];
  for (const message of memoryFailures) {
    assert.equal(
      isContextOrMemoryLoadFailure(message),
      true,
      `expected memory failure match for: ${message}`,
    );
  }

  const unrelatedFailures = [
    "",
    "Failed to load model: file not found",
    "401 Unauthorized: Hugging Face token is required for this gated repository",
    "llama-server binary is missing or could not be started",
    "Load refused.\nTry again after the current task finishes.",
  ];
  for (const message of unrelatedFailures) {
    assert.equal(
      isContextOrMemoryLoadFailure(message),
      false,
      `did not expect memory failure match for: ${message}`,
    );
  }
});
