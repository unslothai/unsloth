// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

register("./sidebar-items-resolver.mjs", import.meta.url);

const { recorder, resetRecorder } = await import("./helpers/store-stubs/sidebar-items-deps.ts");
const { deleteArchivedChatItems } = await import(
  "../src/features/chat/hooks/use-chat-sidebar-items.ts"
);

const chats = (...ids: string[]) =>
  ids.map((id) => ({ type: "single", id, title: id }) as never);
const sent = () =>
  recorder.events
    .filter((event) => event.startsWith("delete:"))
    .map((event) => event.split(":")[1]);

test("a chat that another window restored is kept and the rest is deleted", async () => {
  resetRecorder([], ["b"]);
  recorder.restored = new Set(["b"]);
  const deleted = await deleteArchivedChatItems(chats("a", "b", "c"), undefined, () => {}, {
    deleteFiles: true,
  });
  assert.deepEqual(deleted.map(({ id }) => id), ["a", "c"]);
  assert.deepEqual(sent(), ["a,b,c", "a", "b", "c"]);
  assert.ok(
    recorder.events
      .filter((event) => event.startsWith("delete:"))
      .every((event) => event.endsWith('{"deleteFiles":true,"archivedOnly":true}')),
  );
});

test("many chats go in groups, and only a refused group is sent chat by chat", async () => {
  const ids = Array.from({ length: 120 }, (_, i) => `c${i}`);
  resetRecorder([], ["c119"]);
  recorder.restored = new Set(["c119"]);
  const deleted = await deleteArchivedChatItems(chats(...ids), undefined, () => {});
  assert.deepEqual(deleted.map(({ id }) => id), ids.slice(0, -1));
  assert.deepEqual(sent().map((group) => group.split(",").length), [50, 50, 20, ...Array(20).fill(1)]);
});

test("any other failure stops Delete all", async () => {
  resetRecorder([], ["b"]);
  await assert.rejects(() => deleteArchivedChatItems(chats("a", "b", "c"), undefined, () => {}), /offline/);
  assert.deepEqual(sent(), ["a,b,c"]);
});
