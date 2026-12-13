// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  ANY_ENGINE,
  engineAcceptsRepo,
  hubEngineOptions,
} from "../src/features/hub/lib/engine-filters.ts";

const VERDICTS = {
  strata: { "unsloth/Qwen4-35B-A3B-GGUF": true, "someone/other": false },
  tabbyapi: { "org/bnb": false },
};

test("only an explicit false hides a row (#23159)", () => {
  assert.equal(engineAcceptsRepo(VERDICTS, "strata", "unsloth/Qwen4-35B-A3B-GGUF"), true);
  assert.equal(engineAcceptsRepo(VERDICTS, "strata", "someone/other"), false);
  // No opinion (absent engine or repo) keeps the row.
  assert.equal(engineAcceptsRepo(VERDICTS, "strata", "org/plain"), true);
  assert.equal(engineAcceptsRepo(VERDICTS, "vllm", "someone/other"), true);
  assert.equal(engineAcceptsRepo(VERDICTS, "tabbyapi", "org/bnb"), false);
});

test("no engine selected or no verdicts yet keeps every row", () => {
  assert.equal(engineAcceptsRepo(VERDICTS, ANY_ENGINE, "someone/other"), true);
  assert.equal(engineAcceptsRepo(VERDICTS, null, "someone/other"), true);
  assert.equal(engineAcceptsRepo(null, "strata", "someone/other"), true);
  assert.equal(engineAcceptsRepo(undefined, "strata", "someone/other"), true);
});

test("facet options mirror the engines list with install state", () => {
  const options = hubEngineOptions([
    { engine: "strata", name: "Strata", installed: true },
    { engine: "tabbyapi", installed: false },
  ]);
  assert.deepEqual(options, [
    { value: "strata", label: "Strata", installed: true },
    { value: "tabbyapi", label: "tabbyapi", installed: false },
  ]);
  assert.deepEqual(hubEngineOptions([]), []);
});
