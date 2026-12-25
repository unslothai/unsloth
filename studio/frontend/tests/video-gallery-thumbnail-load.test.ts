// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { ThumbnailRequestQueue } from "../src/features/video/thumbnail-request-queue.ts";

const BROKEN_POSTER = /broken poster/;

function source(path: string): string {
  return readFileSync(
    fileURLToPath(new URL(path, import.meta.url)),
    "utf8",
  ).replace(/\r\n/g, "\n");
}

function between(text: string, start: string, end: string): string {
  const from = text.indexOf(start);
  const to = text.indexOf(end, from + start.length);
  if (from === -1 || to <= from) {
    throw new Error(`markers not found: ${start} / ${end}`);
  }
  return text.slice(from, to);
}

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

test("video poster requests stay within their decoder concurrency cap", async () => {
  const queue = new ThumbnailRequestQueue(3);
  const gates = Array.from({ length: 8 }, deferred);
  const started: number[] = [];
  let active = 0;
  let peak = 0;

  const all = gates.map((gate, index) =>
    queue.run(async () => {
      started.push(index);
      active += 1;
      peak = Math.max(peak, active);
      await gate.promise;
      active -= 1;
    }),
  );

  await Promise.resolve();
  await Promise.resolve();
  assert.deepEqual(started, [0, 1, 2]);
  assert.equal(queue.active, 3);
  assert.equal(queue.pending, 5);
  for (const gate of gates) {
    gate.resolve();
  }
  await Promise.all(all);
  assert.equal(peak, 3);
  assert.equal(queue.active, 0);
  assert.equal(queue.pending, 0);
});

test("a failed poster request releases its queue slot", async () => {
  const queue = new ThumbnailRequestQueue(1);
  const seen: string[] = [];
  const failed = queue.run(() => {
    seen.push("failed");
    return Promise.reject(new Error("broken poster"));
  });
  const recovered = queue.run(() => {
    seen.push("recovered");
    return Promise.resolve(7);
  });

  await assert.rejects(failed, BROKEN_POSTER);
  assert.equal(await recovered, 7);
  assert.deepEqual(seen, ["failed", "recovered"]);
});

test("video posters are fetched through the authenticated thumbnail route", () => {
  const api = source("../src/features/video/api.ts");
  const helper = between(
    api,
    "export async function fetchGalleryVideoThumbnail(",
    "/** Server-side transcode",
  );

  assert.ok(helper.includes("authFetch("));
  assert.ok(helper.includes("/content?variant=thumbnail`"));
  assert.ok(helper.includes("URL.createObjectURL(blob)"));
});

test("archived video rows reuse still posters", () => {
  const archived = source(
    "../src/features/settings/components/archived-media-dialog.tsx",
  );
  assert.ok(archived.includes("fetchGalleryVideoThumbnail(row.id)"));
  assert.ok(archived.includes("videoThumbnailQueue.run(() =>"));
  assert.ok(!archived.includes("fetchGalleryVideoSignedUrl"));
  const row = between(archived, "{displayed.map((row) => (", "{hasMore || filtered.length > visibleCount ? (");
  assert.ok(row.includes("<img"));
  assert.ok(row.includes("src={thumbs[row.id]}"));
  assert.ok(!row.includes("<video"));
});

test("an empty thumbnail response is a failed attempt, not a blank poster", () => {
  const helper = between(
    source("../src/features/video/api.ts"),
    "export async function fetchGalleryVideoThumbnail",
    "/** Server-side transcode",
  );
  // A zero-byte blob caches a tile that never renders and never pressures the LRU.
  assert.ok(helper.includes("blob.size === 0"));
  assert.ok(helper.indexOf("blob.size === 0") < helper.indexOf("URL.createObjectURL(blob)"));
});
