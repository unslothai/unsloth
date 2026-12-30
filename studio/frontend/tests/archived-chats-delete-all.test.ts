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

const items = ["a", "b", "c"].map((id) => ({ type: "single", id, title: id }) as never);
const sent = () => recorder.events.filter((event) => event.startsWith("delete:"));

test("a chat that another window restored is kept and the rest is deleted", async () => {
  resetRecorder([], ["b"]);
  recorder.restored = new Set(["b"]);
  const deleted = await deleteArchivedChatItems(items, undefined, () => {}, { deleteFiles: true });
  assert.deepEqual(deleted.map(({ id }) => id), ["a", "c"]);
  assert.deepEqual(
    sent(),
    ["a", "b", "c"].map((id) => `delete:${id}:{"deleteFiles":true,"archivedOnly":true}`),
  );
});

test("any other failure stops Delete all", async () => {
  resetRecorder([], ["b"]);
  await assert.rejects(() => deleteArchivedChatItems(items, undefined, () => {}), /offline/);
  assert.equal(sent().length, 2);
});
