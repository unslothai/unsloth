// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();

const { dropShadowedExtraArgs } = await import(
  "../src/features/model-picker/model-config/llama-extra-args.ts"
);
const { DEFAULT_PER_MODEL_CONFIG } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);

const drop = (flags: string, config: object) =>
  dropShadowedExtraArgs(flags.split(" "), { ...DEFAULT_PER_MODEL_CONFIG, ...config }).join(" ");

test("a saved flag gives way to the saved setting it would override", () => {
  const flags = "--batch-size 2 -ctk f16 --cache-type-v f16 --top-k 20 --no-warmup";
  assert.equal(drop(flags, { nBatch: 512, kvCacheDtype: "q8_0" }), "--top-k 20 --no-warmup");
  assert.equal(drop("--spec-type mtp -sm none", { speculativeType: "off", tensorParallel: true }), "");
});

test("a saved flag stays while its setting is at the default", () => {
  const flags = "--batch-size 512 -ctk f16 -sm none -c 8192";
  assert.equal(drop(flags, {}), flags);
  assert.equal(drop("-sm none", { tensorParallel: false }), "-sm none");
  const reasoning = "--reasoning-budget 128 --reasoning-budget-message done";
  assert.equal(drop(reasoning, {}), reasoning);
  assert.equal(drop(reasoning, { reasoningBudget: 0 }), "--reasoning-budget-message done");
  assert.equal(drop(reasoning, { reasoningBudgetMessage: "stop" }), "--reasoning-budget 128");
});

test("only a context flag equal to the saved context stays", () => {
  assert.equal(drop("-c 4096 --no-warmup", { customContextLength: 32768 }), "--no-warmup");
  assert.equal(drop("--ctx-size 4096 -c 32768", { customContextLength: 32768 }), "--ctx-size 4096 -c 32768");
  assert.equal(drop("--ctx-size=32768", { maxSeqLength: 32768 }), "--ctx-size=32768");
});
