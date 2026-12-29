// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import type { VideoGenerateProgress, VideoQueueJob } from "../src/features/video/api.ts";
import { clipUnknown, watchForLoss } from "../src/features/video/more-clips.ts";
import { progressIsForVideo } from "../src/features/video/video-queue.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const page = readSrc("features/video/video-page.tsx");
const start = page.indexOf("const startGenPoll = useCallback(") + "const startGenPoll = useCallback(".length;
const poller = stripTypeScriptTypes(`(${page.slice(start, page.indexOf("}, [setGenStep, endFollowed, keepLateClip", start))}})`);

type Answer = Partial<VideoGenerateProgress> | Error;
const RUNNING: Answer = { active: true, phase: "denoise", step: 3, total: 10, video_id: "a" };
const IDLE: Answer = {};

/** Follows clip "a" with the page's own poll; each answer comes `every` ms after the one before it. */
function follow({ jobs = [], gallery = [] }: { jobs?: Partial<VideoQueueJob>[]; gallery?: { id: string }[] } = {}) {
  const did: string[] = [];
  let now = 0;
  let tick = () => undefined as unknown;
  let answer: Answer = RUNNING;
  const world: Record<string, unknown> = {
    stopGenPoll: () => {
      (world.genPollTimer as { current: unknown }).current = null;
    },
    genVideoId: { current: null },
    genPollTimer: { current: null },
    genVisibilityListener: { current: null },
    isMounted: { current: true },
    startQueuePollRef: { current: (job: { videoId: string }) => did.push(`waits ${job.videoId}`) },
    getVideoGenerateProgress: async () => {
      if (answer instanceof Error) throw answer;
      return { active: false, step: 0, total: 0, ...answer };
    },
    getVideoQueue: async () => jobs,
    getVideoGallery: async () => ({ videos: gallery, has_more: false }),
    clipUnknown,
    watchForLoss: () => watchForLoss(() => now),
    progressIsForVideo,
    storeVideoJob: () => undefined,
    endFollowed: () => did.push("ended"),
    showNewClip: (clip: { id: string }) => did.push(`shown ${clip.id}`),
    showVideoFailureToast: () => did.push("failed"),
    tryClipAgain: () => undefined,
    keepLateClip: () => undefined,
    resyncAfterGenerateRefusal: () => did.push("status read"),
    toast: { info: (text: string) => did.push(text) },
    CLIP_LOST: "lost",
    setGenStep: () => undefined,
    setFollowed: () => undefined,
    document: { visibilityState: "visible", addEventListener: () => undefined },
    setInterval: (poll: () => unknown) => {
      tick = poll;
      return 1;
    },
  };
  new Function(...Object.keys(world), `return ${poller}`)(...Object.values(world))("a");
  const answers = async (next: Answer, times: number, every = 300) => {
    answer = next;
    for (let i = 0; i < times; i++) {
      now += every;
      tick();
      await new Promise((done) => setImmediate(done));
    }
    return did;
  };
  return { answers, following: () => (world.genPollTimer as { current: unknown }).current !== null };
}

test("a clip the restarted server does not know ends with a sentence, and the model is read again", async () => {
  const { answers, following } = follow();
  await answers(RUNNING, 3);
  assert.deepEqual(await answers(IDLE, 30), []);
  assert.deepEqual(await answers(IDLE, 10), ["ended", "lost", "status read"]);
  assert.equal(following(), false);
});

test("a clip archived in another tab ends too, also while the next one is made", async () => {
  for (const answer of [{ video_id: "a" }, { active: true, phase: "denoise", video_id: "b" }]) {
    assert.deepEqual(await follow().answers(answer, 40), ["ended", "lost", "status read"]);
  }
});

test("one that was finished just before the restart is shown, not called lost", async () => {
  assert.deepEqual(await follow({ gallery: [{ id: "a" }] }).answers(IDLE, 40), ["ended", "shown a", "status read"]);
});

test("one that is back in the queue is followed there", async () => {
  assert.deepEqual(await follow({ jobs: [{ video_id: "a" }] }).answers(IDLE, 40), ["waits a"]);
});

test("a slow server does not end a clip that still runs", async () => {
  const { answers, following } = follow();
  await answers(RUNNING, 20, 30_000);
  // One empty answer between two clips of the queue, however late it comes.
  await answers(IDLE, 1, 60_000);
  assert.deepEqual(await answers(RUNNING, 20, 30_000), []);
  assert.equal(following(), true);
});

test("a minute without a network does not end a clip that still runs", async () => {
  const { answers, following } = follow();
  await answers(IDLE, 1);
  await answers(new TypeError("Failed to fetch"), 200);
  await answers(IDLE, 1);
  assert.deepEqual(await answers(RUNNING, 5), []);
  assert.equal(following(), true);
});

test("a 502 of the tunnel is no answer about the clip", async () => {
  const names: unknown = new Proxy(() => names, { get: (_, name) => (name === "then" ? undefined : names) });
  const { getVideoGenerateProgress } = loadWithStubs<typeof import("../src/features/video/api.ts")>(
    new URL("../src/features/video/api.ts", import.meta.url),
    new Proxy(
      {
        "@/features/auth": { authFetch: async () => new Response("<html>Bad gateway</html>", { status: 502 }) },
      } as Record<string, unknown>,
      { has: () => true, get: (known, name) => known[name as string] ?? names },
    ),
  );
  const refused = await getVideoGenerateProgress("a").then(
    () => null,
    (error: unknown) => error,
  );
  assert.ok(refused instanceof Error);
  const { answers, following } = follow();
  assert.deepEqual(await answers(refused, 200), []);
  assert.equal(following(), true);
});
