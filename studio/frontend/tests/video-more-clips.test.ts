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
  const waiting = { videoId: "a", prompt: "a fox", status: "waiting", position: 2, etaSeconds: 90, missed: 0, provider: null };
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

test("a provider's clip is known as one, and one stopped too late stays listed until it is saved", () => {
  const cloud = newClip("a", "a fox", { provider: "OpenRouter" });
  assert.equal(cloud.provider, "OpenRouter");
  const rendering = progress({ active: true, phase: "rendering", video_id: "a", provider: "Gemini" });
  const running = progressReading(cloud, rendering);
  assert.deepEqual(running.kind === "keep" && [running.clip.provider, running.clip.late], ["Gemini", false]);
  const late = progressReading(cloud, { ...rendering, stopped_late: true });
  assert.equal(late.kind === "keep" && late.clip.late, true);
  const queued = queueReading(newClip("a", null), [{ ...job("a", "queued"), provider: "Gemini" }]);
  assert.equal(queued?.kind === "keep" && queued.clip.provider, "Gemini");
});

test("a clip stopped too late is told once, never followed as the next one and not cancelled again", async () => {
  const asked: string[] = [];
  const told: number[] = [];
  const { useMoreClips } = loadWithStubs<typeof import("../src/features/video/use-more-clips.ts")>(
    new URL("../src/features/video/use-more-clips.ts", import.meta.url),
    {
      react,
      "./more-clips": moreClips,
      "./video-queue": { ...videoQueue, VIDEO_QUEUE_POLL_MS: 1 },
      "./api": {
        cancelVideoGeneration: async (id: string) => void asked.push(id),
        getVideoQueueState: async () => ({ jobs: [], running: [{ video_id: "paid", prompt: "a fox" }], failedUnseen: [] }),
        getVideoQueue: async () => [],
        getVideoGenerateProgress: async (id: string) =>
          progress({ active: true, phase: "rendering", video_id: id, provider: "MiniMax", stopped_late: true }),
      },
    },
  );
  let hook!: ReturnType<typeof useMoreClips>;
  const view = open(() => {
    hook = useMoreClips({ onCompleted: () => undefined, onFailed: () => undefined, onLate: (count) => told.push(count) });
    return null;
  });
  await view.settle();
  await hook.keepLate("paid", "MiniMax");
  await view.settle();
  assert.deepEqual(hook.clips.map((c) => [c.videoId, c.prompt, c.late]), [["paid", "a fox", true]]);
  hook.add("other", null, { status: "rendering", provider: "MiniMax" });
  await new Promise((done) => setTimeout(done, 40));
  await view.settle();
  assert.equal(hook.takeNext(), null);
  await hook.cancelAll();
  view.close();
  assert.deepEqual(asked, []);
  assert.deepEqual(told, [1, 2]);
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
    hook = useMoreClips({ onCompleted: () => undefined, onFailed: () => undefined, onLate: () => undefined });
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
    hook = useMoreClips({ onCompleted: () => undefined, onFailed: (...given) => failures.push(given), onLate: () => undefined });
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

test("an idle record that keeps a deleted clip's id is not that clip any more", () => {
  const { clipUnknown } = moreClips;
  for (const [answer, unknown] of [
    [{}, true],
    [{ video_id: "a" }, true],
    [{ active: true, phase: "denoise", video_id: "b" }, true],
    [{ active: true, video_id: "a" }, false],
    [{ phase: "completed", video_id: "a" }, false],
    [{ phase: "failed" }, false],
  ] as const)
    assert.equal(clipUnknown(progress(answer), "a"), unknown, JSON.stringify(answer));
  let clip = newClip("a", null, { status: "rendering" });
  let reading = progressReading(clip, progress({ video_id: "a" }));
  for (let i = 0; i < 4 && reading.kind === "keep"; i++) {
    clip = reading.clip;
    reading = progressReading(clip, progress({ video_id: "a" }));
  }
  assert.equal(reading.kind, "gone");
});

test("a round that brings nothing new leaves the waiting clips alone", async (t) => {
  let queued = job("a", "queued");
  let sets = 0;
  const counting = {
    ...react,
    useState: (init: unknown) => {
      const [value, set] = react.useState(init);
      return [value, (next: unknown) => ((sets += 1), set(next))];
    },
  };
  const { useMoreClips } = loadWithStubs<typeof import("../src/features/video/use-more-clips.ts")>(
    new URL("../src/features/video/use-more-clips.ts", import.meta.url),
    {
      react: counting,
      "./more-clips": moreClips,
      "./video-queue": { ...videoQueue, VIDEO_QUEUE_POLL_MS: 1 },
      "./api": { getVideoQueue: async () => [queued], getVideoGenerateProgress: async () => progress({}) },
    },
  );
  let hook!: ReturnType<typeof useMoreClips>;
  const view = open(() => {
    hook = useMoreClips({ onCompleted: () => undefined, onFailed: () => undefined, onLate: () => undefined });
    return null;
  });
  t.after(() => view.close());
  const rounds = async () => {
    sets = 0;
    await new Promise((done) => setTimeout(done, 40));
    await view.settle();
    return sets;
  };
  await view.settle();
  hook.add("a", "a fox", { position: 2, etaSeconds: 90 });
  await view.settle();
  assert.equal(await rounds(), 0);
  queued = { ...queued, queue_position: 1, eta_seconds: 60 };
  assert.equal(await rounds(), 1);
  assert.deepEqual([hook.clips[0].position, hook.clips[0].etaSeconds], [1, 60]);
});
