// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

register("./sidebar-items-resolver.mjs", import.meta.url);

const { recorder, resetRecorder } = await import("./helpers/store-stubs/sidebar-items-deps.ts");
const { deleteArchivedChatItems, deleteChatItems } = await import(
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
  const { done: deleted } = await deleteArchivedChatItems(chats("a", "b", "c"), undefined, () => {}, {
    deleteFiles: true,
  });
  assert.deepEqual(deleted.map(({ id }) => id), ["a", "c"]);
  assert.deepEqual(sent(), ["a,b,c", "a", "b", "c"]);
  assert.deepEqual(recorder.stopped, ["a", "c"], "the reply of the kept chat goes on");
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
  const { done: deleted } = await deleteArchivedChatItems(chats(...ids), undefined, () => {});
  assert.deepEqual(deleted.map(({ id }) => id), ids.slice(0, -1));
  assert.deepEqual(sent().map((group) => group.split(",").length), [50, 50, 20, ...Array(20).fill(1)]);
});

test("a plain delete stops the reply before the chat goes", async () => {
  resetRecorder([], ["a"]);
  await assert.rejects(() => deleteChatItems(chats("a"), undefined, () => {}), /offline/);
  assert.deepEqual(recorder.stopped, ["a"]);
});

test("a group that fails is named and does not stop the others", async () => {
  const ids = Array.from({ length: 120 }, (_, i) => `c${i}`);
  resetRecorder([], ["c60"]);
  const { done, error } = await deleteArchivedChatItems(chats(...ids), undefined, () => {});
  assert.deepEqual(done.map(({ id }) => id), [...ids.slice(0, 50), ...ids.slice(100)]);
  assert.equal(error?.message, "c50, c51, c52, +47: offline");
});
