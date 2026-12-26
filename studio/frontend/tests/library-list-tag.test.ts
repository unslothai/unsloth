// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

test("a focus with no change reads no list again, and another account never gets the kept one", async () => {
  let epoch = 1;
  let list = { items: [{ id: "a" }], folders: [] };
  const asked: (string | null)[] = [];
  const { getLibrary } = loadWithStubs<typeof import("../src/features/library/api.ts")>(
    new URL("../src/features/library/api.ts", import.meta.url),
    {
      "@/features/auth": {
        getAuthSessionEpoch: () => epoch,
        authFetch: async (_url: string, init?: RequestInit) => {
          const tag = new Headers(init?.headers).get("If-None-Match");
          asked.push(tag);
          const etag = `W/"${list.items.length}"`;
          return tag === etag
            ? new Response(null, { status: 304 })
            : new Response(JSON.stringify(list), { headers: { ETag: etag } });
        },
      },
      "@/i18n": {},
      "@/lib/api-base": {},
      "@/lib/format-fastapi-error": {},
      "@/lib/read-limited-blob": {},
      "./file-name": {},
      "./note-text": {},
    },
  );
  const first = await getLibrary();
  assert.equal(await getLibrary(), first);
  list = { items: [{ id: "a" }, { id: "b" }], folders: [] };
  assert.equal((await getLibrary()).items.length, 2);
  // The storage view needs the free space of now.
  await getLibrary({ whole: true });
  epoch = 2;
  await getLibrary();
  assert.deepEqual(asked, [null, 'W/"1"', 'W/"1"', null, null]);
});
