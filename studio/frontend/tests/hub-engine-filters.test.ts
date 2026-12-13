// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  ANY_ENGINE,
  engineAcceptsRepo,
  engineVerdictsSettled,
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

test("datasets bypass the engine facet even when a model verdict rejects the id", () => {
  assert.equal(engineAcceptsRepo(VERDICTS, "strata", "someone/other", false), false);
  assert.equal(engineAcceptsRepo(VERDICTS, "strata", "someone/other", true), true);
});

test("verdicts settle only once every current row has an opinion", () => {
  const ids = ["unsloth/Qwen4-35B-A3B-GGUF", "someone/other"];
  assert.equal(engineVerdictsSettled(VERDICTS, "strata", ids), true);
  // A freshly fetched page row has no verdict yet: still pending.
  assert.equal(engineVerdictsSettled(VERDICTS, "strata", [...ids, "org/new"]), false);
  assert.equal(engineVerdictsSettled(null, "strata", ids), false);
  assert.equal(engineVerdictsSettled({}, "strata", []), true);
});

test("no facet, no engine, or dataset mode settles immediately", () => {
  assert.equal(engineVerdictsSettled(null, ANY_ENGINE, ["org/new"]), true);
  assert.equal(engineVerdictsSettled(null, null, ["org/new"]), true);
  assert.equal(engineVerdictsSettled(null, "strata", ["org/new"], true), true);
});

test("an explicit null keeps the row but counts as looked up", () => {
  const verdicts = { vllm: { "org/plain": null } };
  assert.equal(engineAcceptsRepo(verdicts, "vllm", "org/plain"), true);
  assert.equal(engineVerdictsSettled(verdicts, "vllm", ["org/plain"]), true);
  // Absent (not yet fetched) is still pending.
  assert.equal(engineVerdictsSettled(verdicts, "vllm", ["org/plain", "org/new"]), false);
});
