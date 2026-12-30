// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Actions from "../src/features/create/wall-actions.ts";
import { settleEach } from "../src/lib/settle-each.ts";
import type { LibraryItem } from "../src/features/library/api.ts";
import type { DeferredDelete } from "../src/lib/undoable-delete.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

installLocalStorageFake();

function wall(ids: string[], copied = new Set<string>()) {
  const items = ids.map((id) => ({ id, archived: false })) as LibraryItem[];
  const sent: string[] = [];
  const offers: DeferredDelete[] = [];
  let open = 0;
  let peak = 0;
  const mark = (changed: readonly string[], archived: boolean) => {
    for (const item of items)
      if (changed.includes(item.id)) item.archived = archived;
  };
  const actions = loadWithStubs<typeof Actions>(
    new URL("../src/features/create/wall-actions.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (url: string, init: RequestInit) => {
          sent.push(`${init.method} ${url.split("/").pop()}`);
          open += 1;
          peak = Math.max(peak, open);
          await new Promise((resolve) => setTimeout(resolve));
          open -= 1;
          if (url.endsWith("/project")) {
            const already = copied.has(url);
            copied.add(url);
            return Response.json({ already });
          }
          return new Response("{}");
        },
      },
      "@/lib/settle-each": { settleEach },
      "@/features/library/store": {
        useLibraryStore: {
          getState: () => ({
            items,
            status: "ready",
            refresh: async () => undefined,
            patchMedia: async (
              changed: string[],
              patch: { archived: boolean },
              request: () => Promise<void>,
            ) => {
              mark(changed, patch.archived);
              await request();
            },
          }),
        },
      },
      "@/lib/format-fastapi-error": { readFastApiError: async () => "failed" },
      "@/lib/gallery-flags": {
        notifyArchiveChanged: () => undefined,
        notifyGalleryChanged: () => undefined,
      },
      "@/lib/toast": { toast: () => undefined },
      "@/lib/undoable-delete": {
        offerUndoDelete: (_message: string, offer: DeferredDelete) =>
          void offers.push(offer),
      },
      "./wall-items": { wallMedia: (id: string) => id.split(":")[0] },
    },
  );
  return { ...actions, items, sent, offers, mark, most: () => peak };
}

test("a delete of thousands reaches every picture, a few requests at a time", async () => {
  const ids = Array.from({ length: 300 }, (_, i) => `image:${i}`);
  const { deleteFromWall, items, sent, offers, most } = wall(ids);
  await deleteFromWall(items);
  assert.equal(sent.length, 300);
  await offers[0].commit(false);
  assert.equal(sent.length, 600);
  assert.ok(most() <= 16, `${most()} at once: a browser drops requests past about a thousand`);
});

test("a picture restored from the archive before its delete is due is kept", async () => {
  for (const leaving of [false, true]) {
    const { deleteFromWall, items, sent, offers, mark } = wall([
      "image:a",
      "image:b",
    ]);
    await deleteFromWall(items);
    assert.deepEqual(sent, ["PATCH a", "PATCH b"]);
    mark(["image:a"], false);
    await offers[0].commit(leaving);
    assert.deepEqual(sent.slice(2), ["DELETE b?archived_only=true"]);
  }
});

test("what a closing page could not delete is deleted on the next visit, unless it was restored", async () => {
  const { deleteFromWall, finishDeletes, items, sent, offers, mark } = wall([
    "image:a",
    "image:b",
    "image:c",
  ]);
  await deleteFromWall(items);
  await offers[0].commit(true);
  items.splice(0, 1);
  mark(["image:b"], false);
  sent.length = 0;
  await finishDeletes();
  assert.deepEqual(sent, ["DELETE c?archived_only=true"]);
  await finishDeletes();
  assert.equal(sent.length, 1, "done once");
});

test("adding a group copies missing tracks and reports when all are already present", async () => {
  const { items, addWallItemsToProject, sent } = wall(["audio:vocals", "audio:drums", "audio:bass"]);
  assert.deepEqual(await addWallItemsToProject(items.slice(0, 1), "project"), { already: false });
  assert.deepEqual(await addWallItemsToProject(items, "project"), { already: false });
  assert.deepEqual(await addWallItemsToProject(items, "project"), { already: true });
  assert.equal(sent.length, 7);
  await assert.rejects(addWallItemsToProject([], "project"));
});
