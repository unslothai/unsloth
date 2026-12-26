// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type FlaggableItem,
  PAGE_MAX_ATTEMPTS,
  fetchNextPage,
  fetchWhileStable,
  hasUnknownRecord,
  mergeGenerated,
  moveGalleryItem,
  newRecordProbeBaseline,
  nextSelectedId,
  recoveredGalleryItems,
  removeGalleryItem,
  serializeById,
  sortGalleryItems,
} from "../src/lib/gallery-flags.ts";

import { readSrc } from "./helpers/kit.ts";

const item = (id: string, created_at: number | string) => ({
  id,
  created_at,
});

const ids = (items: { id: string }[]) => items.map((i) => i.id);

const archivedMediaSource = readSrc("features/settings/components/archived-media-dialog.tsx");

test("items sort newest first", () => {
  const items = [item("old", 1), item("new", 3), item("mid", 2)];
  assert.deepEqual(ids(sortGalleryItems(items)), ["new", "mid", "old"]);
});

test("ISO timestamps sort alongside epoch seconds, so videos order like images", () => {
  const items = [
    item("older", "2026-01-01T00:00:00Z"),
    item("newer", "2026-06-01T00:00:00Z"),
  ];
  assert.deepEqual(ids(sortGalleryItems(items)), ["newer", "older"]);
});

test("removing an item leaves the rest in order", () => {
  const items = [item("a", 3), item("b", 2), item("c", 1)];
  assert.deepEqual(ids(removeGalleryItem(items, "b")), ["a", "c"]);
});

test("selection is untouched when some other item leaves the strip", () => {
  const remaining = [item("a", 2), item("c", 1)];
  assert.equal(nextSelectedId(remaining, "b", "a", 1), "a");
});

test("removing the selected item falls to the neighbour that took its place", () => {
  const remaining = [item("a", 3), item("c", 1)];
  assert.equal(nextSelectedId(remaining, "b", "b", 1), "c");
});

test("removing the last item selects the new last, not an empty slot", () => {
  const remaining = [item("a", 3), item("b", 2)];
  assert.equal(nextSelectedId(remaining, "c", "c", 2), "b");
});

test("removing the only item clears the selection", () => {
  assert.equal(nextSelectedId([], "a", "a", 0), null);
});

test("a lost reply is settled by whether the newest record is new", async () => {
  const baseline = newRecordProbeBaseline([item("older", 1)], true, new Set(["older"]));
  const newest = (...items: ReturnType<typeof item>[]) => hasUnknownRecord(baseline, async () => items);
  assert.equal(await newest(item("fresh", 10), item("older", 1)), true);
  assert.equal(await newest(item("older", 1)), false);
  assert.equal(await newest(), false);
});

test("two tasks on the same key run in call order, never overlapping", async () => {
  const events: string[] = [];
  const gate = (name: string, ms: number) => async () => {
    events.push(`${name}:start`);
    await new Promise((r) => setTimeout(r, ms));
    events.push(`${name}:end`);
  };
  const first = serializeById("img:a", gate("first", 20));
  const second = serializeById("img:a", gate("second", 0));
  await Promise.all([first, second]);
  assert.deepEqual(events, ["first:start", "first:end", "second:start", "second:end"]);
});

test("different keys are not serialized against each other", async () => {
  const events: string[] = [];
  const slow = serializeById("img:a", async () => {
    await new Promise((r) => setTimeout(r, 20));
    events.push("a");
  });
  const fast = serializeById("img:b", async () => {
    events.push("b");
  });
  await Promise.all([slow, fast]);
  assert.deepEqual(events, ["b", "a"]);
});

test("a failure does not break the key's chain", async () => {
  const failed = serializeById("img:c", async () => {
    throw new Error("nope");
  });
  await assert.rejects(failed, /nope/);
  assert.equal(await serializeById("img:c", async () => "ran"), "ran");
});

test("the rejection reaches the caller that queued it", async () => {
  await serializeById("img:d", async () => "ok");
  await assert.rejects(
    serializeById("img:d", async () => {
      throw new Error("second failed");
    }),
    /second failed/,
  );
});

test("per item keys let a later change land first, one key per gallery does not", async () => {
  // Each move is relative to the one before, so concurrent requests would reorder.
  const stamped = async (keyFor: (id: string) => string) => {
    const order: string[] = [];
    const patch = (id: string, ms: number) => async () => {
      await new Promise((r) => setTimeout(r, ms));
      order.push(id);
    };
    await Promise.all([
      serializeById(keyFor("a"), patch("a", 20)),
      serializeById(keyFor("b"), patch("b", 0)),
    ]);
    return order;
  };
  assert.deepEqual(await stamped((id) => `per-item:${id}`), ["b", "a"]);
  assert.deepEqual(await stamped(() => "one-gallery"), ["a", "b"]);
});

test("a page fetch re-reads its offset when the shelf shortens mid request", async () => {
  let shelf = ["e", "d", "c", "b", "a"];
  let loaded = ["e", "d"];
  let epoch = 0;
  const requested: number[] = [];
  const result = await fetchNextPage(
    () => loaded.length,
    () => epoch,
    () => 0,
    async (offset) => {
      requested.push(offset);
      if (requested.length === 1) {
        shelf = shelf.filter((id) => id !== "d");
        loaded = loaded.filter((id) => id !== "d");
      }
      return shelf.slice(offset, offset + 2);
    },
  );
  assert.ok(result);
  assert.deepEqual(requested, [2, 1]);
  assert.deepEqual(result.page, ["c", "b"]);
});

test("a page fetch gives up rather than spinning when the shelf keeps moving", async () => {
  let loaded = 10;
  let calls = 0;
  const result = await fetchNextPage(
    () => loaded,
    () => 0,
    () => 0,
    async () => {
      calls += 1;
      loaded -= 1;
      return [];
    },
  );
  assert.equal(result, null);
  assert.equal(calls, PAGE_MAX_ATTEMPTS);
});

test("a finished generation does not duplicate a record a resync already loaded", () => {
  const fresh = item("new", 9);
  const alreadyLoaded = [fresh, item("old", 1)];
  const merged = mergeGenerated(alreadyLoaded, [fresh]);
  assert.deepEqual(ids(merged), ["new", "old"]);
  assert.equal(merged.length, 2);
  assert.deepEqual(ids(mergeGenerated([item("old", 1)], [fresh])), ["new", "old"]);
});

test("a gallery load is discarded when a drag lands while it is in flight", async () => {
  let epoch = 0;
  let fetches = 0;
  const result = await fetchWhileStable(
    () => epoch,
    async () => {
      fetches += 1;
      if (fetches === 1) epoch += 1;
      return [item("a", fetches)];
    },
  );
  assert.equal(fetches, 2);
  assert.ok(result);
  assert.equal(result[0].created_at, 2);
});

test("a gallery load gives up rather than overwriting a strip that keeps changing", async () => {
  let epoch = 0;
  let fetches = 0;
  const result = await fetchWhileStable(
    () => epoch,
    async () => {
      fetches += 1;
      epoch += 1;
      return "stale";
    },
  );
  assert.equal(result, null);
  assert.equal(fetches, PAGE_MAX_ATTEMPTS);
});

test("a page fetch is refused when an archive is merely IN FLIGHT", async () => {
  // Only a token bumped at request START reveals a page read inside the archive round trip.
  const full = ["e", "d", "c", "b", "a"];
  const shortened = ["e", "c", "b", "a"];
  let loaded = 2;
  let epoch = 0;
  const seen: string[][] = [];
  const result = await fetchNextPage(
    () => loaded,
    () => epoch,
    () => 0,
    async (offset) => {
      if (seen.length === 0) {
        epoch += 1;
        const page = shortened.slice(offset, offset + 2);
        seen.push(page);
        return page;
      }
      loaded = 1;
      const page = shortened.slice(offset, offset + 2);
      seen.push(page);
      return page;
    },
  );
  assert.deepEqual(seen[0], ["b", "a"], "the first read did skip the boundary record");
  assert.ok(result);
  assert.deepEqual(result.page, ["c", "b"], "the retry picks the skipped record back up");
  assert.equal(full.length, 5);
});

test("a page fetch is refused while a shelf mutation is still pending", async () => {
  // The token is an edge, not a state, so only an in-flight check catches this.
  const shortened = ["e", "c", "b", "a"]; // the server has already archived "d"
  let loaded = 2;
  let pending = 1;
  const epoch = 7;
  const seen: string[][] = [];
  const result = await fetchNextPage(
    () => loaded,
    () => epoch,
    () => pending,
    async (offset) => {
      const page = shortened.slice(offset, offset + 2);
      seen.push(page);
      if (seen.length === 1) {
        pending = 0;
        loaded = 1;
      }
      return page;
    },
  );
  assert.deepEqual(seen[0], ["b", "a"], "the first read did skip the boundary record");
  assert.ok(result);
  assert.deepEqual(result.page, ["c", "b"], "the retry, once nothing is pending, recovers it");
});

test("archived audio pages from the stable server cursor", () => {
  assert.match(
    archivedMediaSource,
    /listAudioGallery\(\s*0,\s*pageSize,\s*before,\s*true,?\s*\)/,
  );
  assert.match(
    archivedMediaSource,
    /const page = await loadPage\(\s*rowsRef\.current\.length,\s*audioCursor\.current,\s*scanAll \? SEARCH_PAGE_SIZE : ARCHIVED_PAGE_SIZE,?\s*\);[\s\S]*audioCursor\.current = page\.nextAudioCursor;/,
  );
});

const shelf = () => [item("a", 4), item("b", 3), item("c", 2), item("d", 1)];

test("a drag lands just after its neighbour, or at the front for null", () => {
  assert.deepEqual(ids(moveGalleryItem(shelf(), "d", "a")), ["a", "d", "b", "c"]);
  assert.deepEqual(ids(moveGalleryItem(shelf(), "c", null)), ["c", "a", "b", "d"]);
  assert.deepEqual(ids(moveGalleryItem(shelf(), "a", "d")), ["b", "c", "d", "a"]);
});

test("a drop in place, onto itself or after an unknown id changes nothing", () => {
  const items = shelf();
  assert.equal(moveGalleryItem(items, "b", "a"), items);
  assert.equal(moveGalleryItem(items, "b", "b"), items);
  assert.equal(moveGalleryItem(items, "b", "gone"), items);
  assert.equal(moveGalleryItem(items, "gone", "a"), items);
});

test("a dragged item keeps its manual place through a later merge", () => {
  const moved = [item("a", 4), { ...item("d", 1), order_at: 3.5 }, item("b", 3), item("c", 2)];
  const merged = mergeGenerated(moved, [item("new", 5)]);
  assert.deepEqual(ids(merged), ["new", "a", "d", "b", "c"]);
});

test("a manual key compares in seconds against ISO timestamps too", () => {
  const at = (iso: string) => Date.parse(iso) / 1000;
  const items = [
    item("newer", "2026-06-01T00:00:00Z"),
    { ...item("dragged", "2026-01-01T00:00:00Z"), order_at: at("2026-07-01T00:00:00Z") },
  ];
  assert.deepEqual(ids(sortGalleryItems(items)), ["dragged", "newer"]);
});

