// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
  INITIAL_STARTUP_MESSAGE, MODELS_STARTUP_MESSAGE, SERVER_STARTUP_MESSAGE,
  UPDATE_STARTUP_MESSAGE, startupMessageFromLog,
} from "../src/components/tauri/startup-messages.ts";
import {
  BACKEND_LOG_LINE_LIMIT,
  BackendLogBuffer,
  appendLogLines,
} from "../src/hooks/backend-log-lines.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const hook = readFileSync(path.join(ROOT, "src/hooks/use-tauri-backend.ts"), "utf8");

const lines = (from: number, count: number) => Array.from({ length: count }, (_, i) => `line ${from + i}`);

test("a burst keeps the newest 500 lines in order", () => {
  const kept = appendLogLines(lines(0, 100), lines(100, 600));
  assert.equal(kept.length, BACKEND_LOG_LINE_LIMIT);
  assert.equal(kept[0], "line 200");
  assert.equal(kept.at(-1), "line 699");

  const buffer = new BackendLogBuffer();
  for (const line of lines(0, 600)) buffer.push(line, false);
  const flushed = buffer.flush();
  assert.equal(flushed?.kept.length, BACKEND_LOG_LINE_LIMIT);
  assert.equal(flushed?.kept[0], "line 100");
  assert.equal(buffer.flush(), null, "an empty queue flushes nothing");
});

test("a copy between a flush and React's commit misses no line", () => {
  const buffer = new BackendLogBuffer();
  for (const line of lines(56, 5)) buffer.push(line, false);
  const committed = buffer.flush()?.kept ?? [];
  for (const line of lines(61, 2)) buffer.push(line, false);
  // Flushed, but React has not committed it: the rendered state still holds `committed`.
  buffer.flush();
  buffer.push("line 63", false);
  assert.deepEqual(committed, lines(56, 5));
  assert.deepEqual(buffer.snapshot(), lines(56, 8));
});

test("wrapped bursts preserve startup transitions even after their lines leave the tail", () => {
  const buffer = new BackendLogBuffer();
  for (const marker of ["- loading PyTorch, Unsloth and Transformers...", "- Starting server..."]) {
    buffer.push(marker, true);
    const burst = lines(0, 1503);
    for (const line of burst) buffer.push(line, true);
    const copy = buffer.snapshot();
    assert.deepEqual(copy, burst.slice(-500));
    buffer.push("last", false);
    const flushed = buffer.flush()!;
    assert.deepEqual(flushed.kept, [...burst.slice(-499), "last"]);
    assert.deepEqual(flushed.startupLines, [marker]);
    assert.deepEqual(copy, burst.slice(-500));
    for (const state of [INITIAL_STARTUP_MESSAGE, MODELS_STARTUP_MESSAGE,
      SERVER_STARTUP_MESSAGE, UPDATE_STARTUP_MESSAGE] as const) {
      assert.equal(flushed.startupLines.reduce(startupMessageFromLog, state), startupMessageFromLog(state, marker));
    }
  }
});

test("only server lines move the startup message, and resets drop what was kept", () => {
  const buffer = new BackendLogBuffer();
  buffer.push("installer", false);
  buffer.push("- Starting server...", true);
  assert.deepEqual(buffer.flush()?.startupLines, ["- Starting server..."]);
  buffer.replace([]);
  buffer.push("after reset", false);
  assert.deepEqual(buffer.snapshot(), ["after reset"]);
});

test("copied diagnostics read the buffer, not the rendered log state", () => {
  assert.match(hook, /lastUiLogLines: logBuffer\.snapshot\(\)/);
  assert.doesNotMatch(hook, /slice\(-499\)|slice\(-500\)/);
});

test("the running shell keeps diagnostic lines without scheduling startup renders", () => {
  const provider = readFileSync(path.join(ROOT, "src/app/provider.tsx"), "utf8");
  assert.match(provider, /useTauriBackend\(desktopAuthReady && appShellReady\)/);
  assert.match(hook, /const showApp = shellReady && status === "running"/);
  assert.match(hook, /logsHidden.current = showApp;\s*if \(showApp\) cancelLogFlush\(\);\s*else flushLogLines\(\)/);
  assert.match(hook, /logBuffer.push\(line, startup\);\s*if \(logsHidden.current \|\| lineFlushRef.current\) return/);
});
