// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Actions from "../src/features/create/wall-actions.ts";
import type { LibraryItem } from "../src/features/library/api.ts";
import type { DeferredDelete } from "../src/lib/undoable-delete.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function wall(ids: string[]) {
  const items = ids.map((id) => ({ id, archived: false })) as LibraryItem[];
  const sent: string[] = [];
  const offers: DeferredDelete[] = [];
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
          return new Response("{}");
        },
      },
      "@/features/library/store": {
        useLibraryStore: {
          getState: () => ({
            items,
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
  return { ...actions, items, sent, offers, mark };
}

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
    assert.deepEqual(sent.slice(2), ["DELETE b"]);
  }
});
