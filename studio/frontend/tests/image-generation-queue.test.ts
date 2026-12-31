// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ImageQueueJob } from "../src/features/images/api.ts";
import {
  newlyFinished,
  pickReleased,
  promptSnippet,
  queueBusy,
  queuedJobs,
  queueJobSummary,
  runningJob,
  runningJobs,
  shownQueue,
} from "../src/features/images/lib/generation-queue.ts";
import { readSrc } from "./helpers/kit.ts";

function job(id: string, status: ImageQueueJob["status"], extra: Partial<ImageQueueJob> = {}): ImageQueueJob {
  return {
    id,
    status,
    position: null,
    prompt: `prompt ${id}`,
    width: 1024,
    height: 768,
    steps: 9,
    seed: 42,
    batch_size: 1,
    workflow: null,
    loras: [],
    created_at: 0,
    started_at: null,
    finished_at: null,
    error: null,
    image_ids: [],
    seed_used: null,
    ...extra,
  };
}

test("the running job and the waiting ones are told apart; finished jobs are neither", () => {
  const jobs = [job("a", "running"), job("b", "queued"), job("c", "queued"), job("d", "done")];
  assert.equal(runningJob(jobs)?.id, "a");
  assert.deepEqual(queuedJobs(jobs).map((j) => j.id), ["b", "c"]);
  assert.equal(queueBusy(jobs), true);
  assert.equal(queueBusy([job("d", "done"), job("e", "cancelled")]), false);
  assert.equal(runningJob([job("b", "queued")]), null);
});

test("a waiting job shows its place in the whole line, other accounts' jobs included", () => {
  assert.match(readSrc("features/images/generation-queue-panel.tsx"), /label=\{\(job\.place \?\? index\) \+ 1\}/);
});

test("two jobs that render at once are both running, and the page follows the first", () => {
  const jobs = [job("a", "running"), job("b", "running"), job("c", "queued")];
  assert.deepEqual(runningJobs(jobs).map((j) => j.id), ["a", "b"]);
  assert.equal(runningJob(jobs)?.id, "a");
  assert.deepEqual(queuedJobs(jobs).map((j) => j.id), ["c"]);
  const panel = readSrc("features/images/generation-queue-panel.tsx");
  assert.match(panel, /running\.map\(\(job\) => \(/);
});

test("a job pending on the last poll, or queued and finished since, counts as newly finished", () => {
  const prev = [job("a", "running"), job("b", "queued"), job("old", "done")];
  const next = [job("b", "running"), job("a", "done"), job("api", "failed"), job("old", "done")];
  assert.deepEqual(newlyFinished(prev, next).map((j) => j.id), ["a", "api"]);
  // The first poll after a reload reports history, not news.
  assert.deepEqual(newlyFinished(null, next), []);
  assert.deepEqual(
    newlyFinished([job("b", "queued")], [job("b", "cancelled")]).map((j) => j.status),
    ["cancelled"],
  );
});

test("a row shows a one-line prompt snippet and the settings that tell jobs apart", () => {
  assert.equal(promptSnippet("a  red\n fox"), "a red fox");
  const long = promptSnippet("x".repeat(100), 20);
  assert.equal(long.length, 20);
  assert.ok(long.endsWith("…"));
  assert.equal(queueJobSummary(job("a", "queued")), "1024×768 · 9 steps · seed 42");
  assert.equal(
    queueJobSummary(job("a", "queued", { steps: null, seed: null, batch_size: 4 })),
    "1024×768 · model steps · random seed · ×4",
  );
});

test("while a render runs the page offers Queue beside Stop, and Generate queues behind waiting jobs", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /\{canQueue && compareRun === null && \(\s*<RunArrow label="Queue" onClick=\{queueAnother\}/);
  assert.match(page, /const queueAnother = \(\) => \{[\s\S]{0,400}?void handleQueue\(\);/);
  assert.match(page, /if \(generateButton\.action === "queue"\) return void handleQueue\(\);/);
  assert.match(page, /if \(busy === "generating"\) \{\s*if \(canQueue && compareRun === null\) queueAnother\(\);\s*else if /);
  assert.match(page, /queueWaiting,\s*canQueue,\s*computerProblem,/);
  assert.match(page, /if \(toQueue && !compare && !external\) \{[\s\S]*?enqueueDiffusionImage\(requestFor\(i\), modelShown\)/);
  assert.match(page, /const sent = generateDiffusionImage\(requestFor\(i\),\s*\{\s*id: sequenceId,\s*more: i < runTotal - 1,?\s*\},\s*external \? null : modelShown,?\s*\);/);
});

test("an image picked during a run keeps the stage until the page knows nothing runs or waits", () => {
  const idle = { statusKnown: true, generating: false, queueBusy: false };
  assert.equal(pickReleased(idle), true);
  assert.equal(pickReleased({ ...idle, statusKnown: false }), false);
  assert.equal(pickReleased({ ...idle, generating: true }), false);
  assert.equal(pickReleased({ ...idle, queueBusy: queueBusy([job("next", "running")]) }), false);
  assert.equal(pickReleased({ ...idle, queueBusy: queueBusy([job("done", "done"), job("next", "queued")]) }), false);
  assert.equal(pickReleased({ ...idle, queueBusy: queueBusy([job("done", "done")]) }), true);
});

test("a queue at rest keeps its list, so the page does not redraw at every poll", () => {
  const shown = [job("a", "done"), job("b", "failed", { error: "no memory" })];
  assert.equal(shownQueue(shown, structuredClone(shown)), shown);
  assert.equal(shownQueue([], []).length, 0);
  const dropped = [shown[1]];
  assert.equal(shownQueue(shown, dropped), dropped);
  const renamed = [shown[0], { ...shown[1], error: "stopped" }];
  assert.equal(shownQueue(shown, renamed), renamed);
  const cleared: ImageQueueJob[] = [];
  assert.equal(shownQueue(shown, cleared), cleared);
  // The page follows a running job again at each new list.
  const running = [job("c", "running")];
  const again = structuredClone(running);
  assert.equal(shownQueue(running, again), again);
});
