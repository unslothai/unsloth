// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

import { loadPathForEngine } from "../src/lib/managed-engine.ts";

const SNAPSHOT =
  "/home/me/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/abc";

test("a cached Qwen4 row loads on Strata by repo id, not by its snapshot path", () => {
  // Strata refuses a local copy of its catalog builds; the backend links the cached shards.
  assert.equal(
    loadPathForEngine("strata", "unsloth/Qwen4-35B-A3B-GGUF", SNAPSHOT),
    "unsloth/Qwen4-35B-A3B-GGUF",
  );
  assert.equal(
    loadPathForEngine("strata", "unsloth/qwen4-35b-a3b-gguf", SNAPSHOT),
    "unsloth/qwen4-35b-a3b-gguf",
  );
});

test("other engines and other repos keep the picked path", () => {
  assert.equal(loadPathForEngine("auto", "unsloth/Qwen4-35B-A3B-GGUF", SNAPSHOT), SNAPSHOT);
  assert.equal(loadPathForEngine("vllm", "unsloth/Qwen4-35B-A3B-GGUF", SNAPSHOT), SNAPSHOT);
  assert.equal(loadPathForEngine(undefined, "unsloth/Qwen4-35B-A3B-GGUF", SNAPSHOT), SNAPSHOT);
  const other = SNAPSHOT.replace("Qwen4-35B-A3B", "Other");
  assert.equal(loadPathForEngine("strata", "unsloth/Other-GGUF", other), other);
});

test("the chat load names, cancels and records the path /load was sent", () => {
  const runtime = readSrc("features/chat/hooks/use-chat-model-runtime.ts");
  assert.match(
    runtime,
    /model_path: loadPathForEngine\(\s*engineForModel\(loadEngineFields\.engine, isGguf\),\s*modelId,\s*loadPath,\s*\),/,
  );
  assert.match(
    runtime,
    /const loadedPath = loadRequest\(\)\.model_path;\s*loadRun\.loadAttemptPath = loadedPath;/,
  );
  assert.match(runtime, /activeLoadId: loadedPath === modelId \? null : loadedPath,/);
  // A pick of the resident Strata model adopts it rather than reloading by path.
  assert.match(
    runtime,
    /const adoptPath = loadPathForEngine\(comparedConfig\.engine, modelId, loadPath\);/,
  );
  assert.match(runtime, /loadPath: adoptPath,/);
  assert.match(runtime, /activeLoadId: adoptPath === modelId \? null : adoptPath,/);
});
