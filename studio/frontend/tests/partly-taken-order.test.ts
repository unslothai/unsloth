// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { newRequestId, partlyTaken, requestToSend, sendClip } from "../src/features/video/clip-order.ts";
import { runSeeds } from "../src/features/video/more-clips.ts";
import { remainingSeed } from "../src/lib/remaining-seed.ts";
import { handler } from "./helpers/page-code.ts";

const VIDEO = "features/video/video-page.tsx";
const IMAGES = "features/images/images-page.tsx";

function orders(start: Record<string, unknown>) {
  const form: Record<string, unknown> = { ...start };
  const taken: Record<string, unknown>[] = [];
  const said: string[] = [];
  const server = { room: 0, refuse: () => new Error("The queue is full") as Error };
  const set = (name: string) => (next: unknown) => {
    form[name] = typeof next === "function" ? next(form[name]) : next;
  };
  const take = async (body: Record<string, unknown>) => {
    if (server.room === 0) throw server.refuse();
    server.room -= 1;
    taken.push(body);
    return { id: `j${taken.length}`, video_id: `v${taken.length}`, status: "queued" };
  };
  const toast = { info: (text: string) => said.push(text), error: (text: string) => said.push(text) };
  return { form, taken, said, server, set, take, toast };
}

function video(start: { seed: string; runs: number }, hosted: { supports_seed: boolean } | null = null) {
  const page = orders(start);
  const unanswered = { current: null };
  const ordered = { current: [] as string[] };
  const press = async (room: number) => {
    page.server.room = room;
    await handler<(confirmed: boolean) => Promise<void>>(VIDEO, "handleGenerate", {
      clipForm: { ...page.form, prompt: "a boat", numFrames: 49 },
      admitting: { current: false },
      isSecondClick: () => false,
      heldStart: null,
      supportsReferences: false,
      supportsContinuation: false,
      hosted,
      generating: true,
      RUNS_MAX: 16,
      connectedVideoRequest: () => ({ prompt: "a boat" }),
      continuationRequest: () => ({}),
      generateCanvas: {},
      firstFrame: null,
      lastFrame: null,
      referenceImages: [],
      referenceVideos: [],
      referenceAudios: [],
      continued: { current: null },
      status: { loaded: true, model_ref: "m" },
      unanswered,
      orderedClips: ordered,
      runsStopped: { current: false },
      runsQueued: { current: null },
      allStopped: { current: 0 },
      isMounted: { current: true },
      submittedAt: { current: 0 },
      fixedNote: null,
      runSeeds,
      newRequestId,
      requestToSend,
      sendClip: (request: never, send: never) => sendClip(request, send, async () => undefined),
      isUnanswered: (err: Error) => err.message === "lost",
      generateVideo: page.take,
      partlyTaken,
      remainingSeed,
      setRuns: page.set("runs"),
      setSeed: page.set("seed"),
      showVideoFailureToast: () => false,
      toast: page.toast,
    })(true);
  };
  return { ...page, press, ordered };
}

test("Video: the clips left after a refusal go on at their own seeds", async () => {
  const page = video({ seed: "175", runs: 4 });
  await page.press(2);
  assert.deepEqual([page.form.seed, page.form.runs], ["177", 2]);
  await page.press(9);
  assert.deepEqual(page.taken.map((clip) => clip.seed), [175, 176, 177, 178]);
  assert.deepEqual(page.ordered.current, ["v1", "v2", "v3", "v4"]);
});

test("Video: a random seed, a refused first clip and a model without seeds change nothing", async () => {
  const random = video({ seed: "", runs: 4 });
  await random.press(2);
  assert.deepEqual([random.form.seed, random.form.runs], ["", 2]);
  const none = video({ seed: "175", runs: 4 });
  await none.press(0);
  assert.deepEqual([none.form.seed, none.form.runs], ["175", 4]);
  const hosted = video({ seed: "175", runs: 4 }, { supports_seed: false });
  await hosted.press(2);
  assert.deepEqual([hosted.form.seed, hosted.form.runs], ["175", 2]);
});

test("Video: Reuse last seed is the newest clip's, in whatever order the clips report", () => {
  const seen: (number | null)[] = [];
  const show = handler<(clip: { id?: string; seed: number | null; created_at: string }) => void>(VIDEO, "showNewClip", {
    sessionSeedOf: { current: { at: "", place: -1 } },
    orderedClips: { current: ["a", "b", "c", "d"] },
    setSessionSeed: (seed: number) => seen.push(seed),
    notifyGalleryChanged: () => undefined,
  });
  for (const n of [1, 3, 4, 2]) show({ seed: 100 + n, created_at: `2026-12-31T10:0${n}:00Z` });
  assert.deepEqual(seen, [101, 103, 104]);
  show({ seed: null, created_at: "2026-12-31T10:09:00Z" });
  show({ seed: 105, created_at: "2026-12-31T10:05:00Z" });
  assert.equal(seen.at(-1), 105);
  const batch = { a: 175, b: 176, c: 40, d: 41 };
  for (const id of ["b", "d", "a", "c"] as const) show({ id, seed: batch[id], created_at: "2026-12-31T10:06:00Z" });
  assert.equal(seen.at(-1), 41);
});

function images(start: { seed: string; count: number; batch: number; variationSeed?: string }) {
  const page = orders({ seed: start.seed, count: start.count, sdChoice: { variationSeed: start.variationSeed ?? "", variationStrength: 0.2 } });
  const varying = start.variationSeed !== undefined;
  const press = async (room: number) => {
    page.server.room = room;
    await handler<(toQueue: boolean) => Promise<void>>(IMAGES, "handleGenerate", {
      generateForm: { ...page.form, workflow: "create", prompt: "a boat", pickedBatchSize: start.batch, steps: 4, loras: [], input: null, referenceImages: [] },
      maxSteps: null,
      maxBatch: 8,
      exactCaption: { current: null },
      varyOnce: { current: null },
      oversizedOnce: { current: false },
      compareOnce: { current: null },
      usedPrompts: { current: {} },
      queuedHere: { current: new Set() },
      quantRevert: { current: null },
      computerProblem: null,
      external: null,
      cloud: null,
      hosted: null,
      explainedEdit: () => null,
      loraReloadFor: () => null,
      allowOversizedField: () => false,
      draftCapable: false,
      isWorkflowEnabled: () => true,
      sdCaps: varying ? { variation_seed: true } : null,
      parseVariationSeed: (text: string) => (text.trim() ? Number(text) : null),
      randomVariationSeed: () => 5,
      fitSize: () => ({ width: 1024, height: 1024 }),
      compareRequest: (_: null, __: number, ___: number, body: Record<string, unknown>) => body,
      sdControlsRequestFields: (_: unknown, __: unknown, variation_seed: number | null) => ({ variation_seed }),
      enqueueDiffusionImage: page.take,
      remainingSeed,
      setCount: page.set("count"),
      setSeed: page.set("seed"),
      setSdChoice: page.set("sdChoice"),
      toast: page.toast,
    })(true);
  };
  return { ...page, press };
}

test("Images: the pictures left after the queue filled up go on at their own seeds", async () => {
  const page = images({ seed: "40", count: 4, batch: 2 });
  await page.press(3);
  assert.deepEqual([page.form.seed, page.form.count], ["46", 1]);
  assert.match(page.said[0]!, /^6 of 8 images were queued\. The number of images is now set to the 2 that are left\.$/);
  await page.press(9);
  assert.deepEqual(page.taken.map((run) => run.seed), [40, 42, 44, 46]);

  const random = images({ seed: "", count: 4, batch: 1 });
  await random.press(3);
  assert.deepEqual([random.form.seed, random.form.count], ["", 1]);

  const full = images({ seed: "40", count: 4, batch: 1 });
  await full.press(0);
  assert.deepEqual([full.form.seed, full.form.count, full.said], ["40", 4, ["The queue is full"]]);
});

test("Images: a variation order goes on at its own variation seeds, with the same seed", async () => {
  const page = images({ seed: "40", count: 3, batch: 1, variationSeed: "7" });
  await page.press(1);
  assert.deepEqual([page.form.seed, page.form.count, (page.form.sdChoice as { variationSeed: string }).variationSeed], ["40", 2, "8"]);
  await page.press(9);
  assert.deepEqual(page.taken.map((run) => [run.seed, run.variation_seed]), [[40, 7], [40, 8], [40, 9]]);
});

test("a seed typed since the order was sent is left alone", () => {
  assert.equal(remainingSeed("175", "175", 177), "177");
  assert.equal(remainingSeed("52", "175", 177), "52");
  assert.equal(remainingSeed("", "175", 177), "");
  assert.equal(remainingSeed("", "", 177), "");
});
