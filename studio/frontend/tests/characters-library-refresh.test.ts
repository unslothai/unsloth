// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";
import { mergeCharacters } from "../src/features/characters/meta.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Card = { id: string; name: string; updatedAt: number };
type Store = {
  getState: () => {
    characters: Record<string, Card>;
    status: string;
    refresh: () => Promise<void>;
    upsert: (card: Card) => void;
  };
};

function setup() {
  const server = { cards: [{ id: "ann", name: "Ann", updatedAt: 1 }] as Card[], tag: '"one"', status: 200 };
  const asked: (string | null)[] = [];
  const authFetch = (_url: string, init?: { headers?: Record<string, string> }) => {
    const tag = init?.headers?.["If-None-Match"] ?? null;
    asked.push(tag);
    if (tag === server.tag) return Promise.resolve(new Response(null, { status: 304 }));
    return Promise.resolve(
      new Response(JSON.stringify({ characters: server.cards }), { status: server.status, headers: { ETag: server.tag } }),
    );
  };
  const api = loadWithStubs<object>(new URL("../src/features/characters/api.ts", import.meta.url), {
    "@/features/auth": { authFetch },
    "@/lib/format-fastapi-error": { readFastApiError: () => Promise.resolve("failed") },
  });
  const { useCharactersStore } = loadWithStubs<{ useCharactersStore: Store }>(
    new URL("../src/features/characters/store.ts", import.meta.url),
    {
      zustand,
      "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: "cleared" },
      "./api": api,
      "./meta": { mergeCharacters },
      "./temporary-chat": {},
    },
  );
  return { server, asked, store: () => useCharactersStore.getState() };
}

test("an unchanged library is not downloaded again, and a changed one is", async () => {
  const { server, asked, store } = setup();
  await store().refresh();
  const first = store().characters;
  await store().refresh();
  assert.equal(store().characters, first);
  assert.equal(store().status, "ready");
  server.cards = [{ id: "ann", name: "Anna", updatedAt: 2 }];
  server.tag = '"two"';
  await store().refresh();
  assert.equal(store().characters.ann.name, "Anna");
  await store().refresh();
  assert.deepEqual(asked, [null, '"one"', '"one"', '"two"']);
});

test("after an edit in this tab the whole library is read again", async () => {
  const { asked, store } = setup();
  await store().refresh();
  store().upsert({ id: "ann", name: "Older copy", updatedAt: 0 });
  await store().refresh();
  assert.equal(store().characters.ann.name, "Ann");
  assert.deepEqual(asked, [null, null]);
});

test("a server that sends no tag, or an error, is asked for everything again", async () => {
  const { server, asked, store } = setup();
  server.status = 500;
  await assert.rejects(store().refresh());
  assert.equal(store().status, "error");
  server.status = 200;
  server.tag = "";
  await store().refresh();
  await store().refresh();
  assert.deepEqual(asked, [null, null, null]);
});
