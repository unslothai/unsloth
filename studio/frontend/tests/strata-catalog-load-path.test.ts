// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

import { loadPathForEngine } from "../src/lib/managed-engine.ts";

const SNAPSHOT =
  "/home/me/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/abc";

test("a cached Qwen4 row loads on Strata by repo id, not by its snapshot path", () => {
  assert.equal(
    loadPathForEngine("strata", "unsloth/Qwen4-35B-A3B-GGUF", SNAPSHOT, "UD-Q4_K_XL"),
    "unsloth/Qwen4-35B-A3B-GGUF",
  );
  assert.equal(
    loadPathForEngine("strata", "unsloth/qwen4-35b-a3b-gguf", SNAPSHOT, "ud-iq3_xxs"),
    "unsloth/qwen4-35b-a3b-gguf",
  );
});

test("other quants of the repo keep the picked path and Strata's local import check", () => {
  for (const variant of ["UD-IQ1_S", "Q8_0", null, undefined]) {
    assert.equal(
      loadPathForEngine("strata", "unsloth/Qwen4-35B-A3B-GGUF", SNAPSHOT, variant),
      SNAPSHOT,
    );
  }
});

test("other engines and other repos keep the picked path", () => {
  for (const engine of ["auto", "vllm", undefined]) {
    assert.equal(
      loadPathForEngine(engine, "unsloth/Qwen4-35B-A3B-GGUF", SNAPSHOT, "UD-Q4_K_XL"),
      SNAPSHOT,
    );
  }
  const other = SNAPSHOT.replace("Qwen4-35B-A3B", "Other");
  assert.equal(loadPathForEngine("strata", "unsloth/Other-GGUF", other, "UD-Q4_K_XL"), other);
});

test("the chat load names, cancels and records the path /load was sent", () => {
  const runtime = readSrc("features/chat/hooks/use-chat-model-runtime.ts");
  assert.match(
    runtime,
    /model_path: loadPathForEngine\(\s*engineForModel\(loadEngineFields\.engine, isGguf\),\s*modelId,\s*loadPath,\s*ggufVariant,\s*\),/,
  );
  assert.match(
    runtime,
    /const loadedPath = loadRequest\(\)\.model_path;\s*loadRun\.loadAttemptPath = loadedPath;/,
  );
  assert.match(runtime, /activeLoadId: loadedPath === modelId \? null : loadedPath,/);
  assert.match(
    runtime,
    /const adoptPath = loadPathForEngine\(\s*comparedConfig\.engine,\s*modelId,\s*loadPath,\s*ggufVariant,\s*\);/,
  );
  assert.match(runtime, /loadPath: adoptPath,/);
  assert.match(runtime, /activeLoadId: adoptPath === modelId \? null : adoptPath,/);
});
