// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";
registerBundlerResolver();
const { StagedRun, stagedEntryKey } = await import(
  "../src/features/hub/download-manager/staged-run.ts"
);

type Entry = { repoId: string; files: string[]; ggufVariant?: string | null };
type Handlers = {
  onComplete?: (variant: string | null, bytes: number) => void;
  onError?: (variant: string | null) => void;
  onCancelled?: (variant: string | null) => void;
};

// The model of the report (#21768): three repos, all needed before it can run.
const MODEL = { repoId: "MOSS-Image-SFT-GGUF", files: ["model.gguf"] };
const DECODER = { repoId: "MOSS-Image-SFT-FP8", files: ["vae/model.safetensors"] };
const ENCODER = { repoId: "Qwen3.5-9B-GGUF", files: ["encoder.gguf"] };
const PLAN: Entry[] = [MODEL, DECODER, ENCODER];

function stage(
  plan: Entry[],
  { limit = 3, outcome = "started" as "started" | "error" | "busy" } = {},
) {
  const log: string[] = [];
  const handlers = new Map<string, Handlers>();
  let queue = plan;
  let release: () => void = () => {};
  const preflight = new Promise<void>((resolve) => (release = resolve));
  const run = new StagedRun<Entry>({
    start: async (entry, first) => {
      log.push(`start ${entry.repoId}${first ? " first" : ""}`);
      await preflight;
      return entry === plan[0] ? "started" : outcome;
    },
    cancel: (entry) => log.push(`cancel ${entry.repoId}`),
    isBlocked: () => false,
    subscribe: (entry, listener) => {
      handlers.set(entry.repoId, listener as Handlers);
      return () => handlers.delete(entry.repoId);
    },
    onDone: (entry) => {
      log.push(`done ${entry.repoId}`);
      queue = queue.filter((e) => stagedEntryKey(e) !== stagedEntryKey(entry));
      run.advance(queue, limit);
    },
    onStopped: (reason) => log.push(`stopped ${reason}`),
  });
  run.advance(queue, limit);
  return {
    log,
    run,
    listening: () => [...handlers.keys()],
    preflightDone: async () => {
      release();
      await new Promise((resolve) => setImmediate(resolve));
    },
    complete: (entry: Entry) => handlers.get(entry.repoId)?.onComplete?.(null, 0),
    cancelled: (entry: Entry) => handlers.get(entry.repoId)?.onCancelled?.(null),
    failed: (entry: Entry) => handlers.get(entry.repoId)?.onError?.(null),
  };
}

test("the three repos of an image model start at once, and any order of finishing ends the plan", async () => {
  const plan = stage(PLAN);
  await plan.preflightDone();
  assert.deepEqual(plan.log, [
    "start MOSS-Image-SFT-GGUF first",
    "start MOSS-Image-SFT-FP8",
    "start Qwen3.5-9B-GGUF",
  ]);
  for (const entry of [DECODER, ENCODER, MODEL]) plan.complete(entry);
  assert.deepEqual(plan.log.slice(3), [
    "done MOSS-Image-SFT-FP8",
    "done Qwen3.5-9B-GGUF",
    "done MOSS-Image-SFT-GGUF",
  ]);
  assert.deepEqual(plan.listening(), []);
});

test("a speed limit keeps one download at a time", () => {
  const plan = stage(PLAN, { limit: 1 });
  assert.equal(plan.log.length, 1);
  plan.complete(MODEL);
  assert.deepEqual(plan.log.slice(1), ["done MOSS-Image-SFT-GGUF", "start MOSS-Image-SFT-FP8"]);
});

test("two entries of one repo stay in order", () => {
  const vae = { repoId: MODEL.repoId, files: ["vae/model.safetensors"] };
  const plan = stage([MODEL, vae, ENCODER]);
  assert.deepEqual(plan.log, ["start MOSS-Image-SFT-GGUF first", "start Qwen3.5-9B-GGUF"]);
  plan.complete(MODEL);
  assert.deepEqual(plan.log.slice(2), ["done MOSS-Image-SFT-GGUF", "start MOSS-Image-SFT-GGUF"]);
});

test("cancelling one file cancels the plan, also one that is still being asked for", async () => {
  const plan = stage(PLAN);
  plan.cancelled(DECODER);
  assert.deepEqual(plan.log.slice(3), [
    "cancel MOSS-Image-SFT-GGUF",
    "cancel Qwen3.5-9B-GGUF",
    "stopped cancelled",
  ]);
  await plan.preflightDone();
  // Their requests had no job to stop yet, so they are stopped when they start.
  assert.ok(plan.log.slice(6).includes("cancel MOSS-Image-SFT-GGUF"));
  assert.ok(plan.log.slice(6).includes("cancel Qwen3.5-9B-GGUF"));
  assert.deepEqual(plan.listening(), []);
});

test("a failure ends the plan once and leaves the other bytes for the next try", async () => {
  const plan = stage(PLAN);
  await plan.preflightDone();
  plan.failed(MODEL);
  plan.failed(DECODER);
  assert.deepEqual(plan.log.slice(3), ["stopped failed"]);
  const refused = stage(PLAN, { outcome: "busy" });
  await refused.preflightDone();
  assert.deepEqual(refused.log.slice(3), ["stopped busy"]);
});

test("stopping a viewer download cancels all unfinished jobs, including late starts", async () => {
  const plan = stage(PLAN);
  plan.complete(MODEL);
  plan.run.close(true);
  assert.deepEqual(plan.listening(), []);
  const cancelled = () => plan.log.filter((line) => line.startsWith("cancel "));
  const rest = [DECODER, ENCODER].map(({ repoId }) => `cancel ${repoId}`);
  assert.deepEqual(cancelled(), rest);
  await plan.preflightDone();
  assert.deepEqual(cancelled().slice(2), rest);
});

test("a replaced plan hears nothing more", async () => {
  const plan = stage(PLAN);
  await plan.preflightDone();
  plan.run.close();
  plan.complete(MODEL);
  assert.equal(plan.log.length, 3);
});
