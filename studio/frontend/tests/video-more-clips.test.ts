// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { VideoGenerateProgress, VideoQueueJob } from "../src/features/video/api.ts";
import * as moreClips from "../src/features/video/more-clips.ts";
import * as videoQueue from "../src/features/video/video-queue.ts";

import { open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { newClip, progressReading, queueReading, runSeeds } = moreClips;

const job = (id: string, status: VideoQueueJob["status"], error: string | null = null) =>
  ({ video_id: id, status, queue_position: 2, eta_seconds: 90, prompt: "a fox", error }) as VideoQueueJob;
const progress = (extra: Partial<VideoGenerateProgress>) =>
  ({ active: false, step: 0, total: 0, ...extra }) as VideoGenerateProgress;

test("a waiting clip takes its place and wait from the queue", () => {
  const clip = newClip("a", null);
  const waiting = { videoId: "a", prompt: "a fox", status: "waiting", position: 2, etaSeconds: 90, missed: 0, provider: null, canCancel: true };
  for (const [queued, reading] of [
    [job("a", "queued"), { kind: "keep", clip: waiting }],
    [job("a", "failed", "no memory"), { kind: "failed", error: "no memory" }],
    [job("a", "cancelled"), { kind: "gone" }],
    [job("b", "queued"), null],
  ] as const) {
    assert.deepEqual(queueReading(clip, [queued]), reading);
  }
});

test("a clip out of the queue is read by its own progress, never another clip's", () => {
  const clip = newClip("a", "a fox");
  const other = progressReading(clip, progress({ phase: "completed", video_id: "b" }));
  assert.deepEqual(other, { kind: "keep", clip: { ...clip, missed: 1 } });
  const running = progressReading(clip, progress({ active: true, phase: "denoise", video_id: "a", eta_seconds: 30 }));
  assert.equal(running.kind === "keep" && running.clip.status, "rendering");
  assert.equal(progressReading(clip, progress({ phase: "completed", video_id: "a" })).kind, "completed");
  assert.deepEqual(progressReading(clip, progress({ phase: "failed", video_id: "a", error: "x" })), {
    kind: "failed",
    error: "x",
    progress: progress({ phase: "failed", video_id: "a", error: "x" }),
  });
});

test("a provider's clip is known as one, and whether it can be stopped comes from its own progress", () => {
  const cloud = newClip("a", "a fox", { provider: "OpenRouter" });
  assert.deepEqual([cloud.provider, cloud.canCancel], ["OpenRouter", false]);
  const running = progressReading(cloud, progress({ active: true, video_id: "a", provider: "Gemini", can_cancel: true }));
  assert.deepEqual(running.kind === "keep" && [running.clip.provider, running.clip.canCancel], ["Gemini", true]);
  const queued = queueReading(newClip("a", null), [{ ...job("a", "queued"), provider: "Gemini" }]);
  assert.equal(queued?.kind === "keep" && queued.clip.provider, "Gemini");
});

test("a clip found nowhere is dropped only after several polls", () => {
  let clip = newClip("a", null);
  for (let i = 0; i < 4; i++) {
    const reading = progressReading(clip, progress({}));
    assert.equal(reading.kind, "keep");
    if (reading.kind === "keep") clip = reading.clip;
  }
  assert.deepEqual(progressReading(clip, progress({})), { kind: "gone" });
});

test("each run takes the next seed and wraps instead of passing the largest one", () => {
  assert.deepEqual(runSeeds(7, 3), [7, 8, 9]);
  assert.deepEqual(runSeeds(Number.MAX_SAFE_INTEGER, 2), [Number.MAX_SAFE_INTEGER, 0]);
});

test("Cancel all takes the waiting clips first, so none starts, and is charged, in a freed place", async () => {
  const order: string[] = [];
  const { useMoreClips } = loadWithStubs<typeof import("../src/features/video/use-more-clips.ts")>(
    new URL("../src/features/video/use-more-clips.ts", import.meta.url),
    {
      react,
      "./more-clips": moreClips,
      "./video-queue": videoQueue,
      "./api": {
        cancelVideoGeneration: async (id: string) => {
          order.push(`ask ${id}`);
          await new Promise((done) => setImmediate(done));
          order.push(`done ${id}`);
        },
      },
    },
  );
  let hook!: ReturnType<typeof useMoreClips>;
  const view = open(() => {
    hook = useMoreClips({ onCompleted: () => undefined, onFailed: () => undefined });
    return null;
  });
  await view.settle();
  hook.add("runs", null, { status: "rendering" });
  hook.add("waits", null, { position: 1 });
  await hook.cancelAll();
  view.close();
  assert.deepEqual(order, ["ask waits", "done waits", "ask runs", "done runs"]);
});

test("a paid clip that could not be fetched offers Try again, which follows the same clip and orders none", async () => {
  const asked: string[] = [];
  let refuse = false;
  const { useMoreClips } = loadWithStubs<typeof import("../src/features/video/use-more-clips.ts")>(
    new URL("../src/features/video/use-more-clips.ts", import.meta.url),
    {
      react,
      "./more-clips": moreClips,
      "./video-queue": videoQueue,
      "./api": {
        fetchVideoAgain: async (id: string) => {
          asked.push(id);
          if (refuse) throw new Error("Restart Studio.");
        },
      },
    },
  );
  const failures: unknown[][] = [];
  let hook!: ReturnType<typeof useMoreClips>;
  const view = open(() => {
    hook = useMoreClips({ onCompleted: () => undefined, onFailed: (...given) => failures.push(given) });
    return null;
  });
  await view.settle();
  const failed = progress({ phase: "failed", video_id: "paid", error: "x", provider: "MiniMax" });
  assert.equal(hook.tryAgain(failed), undefined);
  const again = hook.tryAgain({ ...failed, can_fetch_again: true });
  assert.ok(again);
  again();
  await view.settle();
  assert.deepEqual(hook.clips.map((c) => [c.videoId, c.status, c.provider]), [["paid", "rendering", "MiniMax"]]);
  hook.drop("paid");
  refuse = true;
  again();
  await view.settle();
  view.close();
  assert.deepEqual(asked, ["paid", "paid"]);
  assert.equal(failures[0]?.[0], "Restart Studio.");
});
