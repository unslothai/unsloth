// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  SUMMARY_SECTIONS,
  moveSection,
  summaryOrder,
  threadSources,
} from "../src/features/chat/lib/chat-summary.ts";

test("sources are the user's attachments and cited pages, newest first, each once", () => {
  const source = (url: string) => ({ type: "source", sourceType: "url", url });
  const attachments = [
    { id: "a1", name: "shot.png", content: [{ type: "image", image: "data:x" }] },
    { id: "a2", name: "notes.pdf", content: [{ type: "text", text: "..." }] },
  ];
  const sources = threadSources([
    { id: "u1", role: "user", content: [], attachments },
    { id: "m1", role: "assistant", content: [source("https://a.test/"), source("https://a.test/")] },
    { id: "m2", role: "assistant", content: [source("https://b.test/")] },
  ]);
  assert.deepEqual(sources.map(({ id }) => id), ["link:https://b.test/", "link:https://a.test/", "attachment:a2", "attachment:a1"]);
  assert.deepEqual(sources.slice(2).map((entry) => entry.kind === "attachment" && entry.image), [null, "data:x"]);
});

test("a saved section order survives junk and sections it does not know", () => {
  for (const saved of [undefined, null, "x", {}, [], ["gone", 3]]) assert.deepEqual(summaryOrder(saved), SUMMARY_SECTIONS);
  assert.deepEqual(
    summaryOrder(["tasks", "gone", "environment", "tasks", "changes"]),
    ["tasks", "outputs", "sources", "connectors", "environment", "changes", "activity"],
  );
});

test("a key moves a section past the next one shown, not past an empty one", () => {
  const order = summaryOrder([]);
  const shown = ["environment", "changes", "tasks"];
  const move = (id: "environment" | "changes" | "tasks", key: string) =>
    moveSection(order, shown, id, key).filter((other) => shown.includes(other)).join();
  assert.equal(move("changes", "ArrowDown"), "environment,tasks,changes");
  assert.equal(move("changes", "ArrowUp"), "changes,environment,tasks");
  assert.equal(move("environment", "End"), "changes,tasks,environment");
  assert.equal(move("tasks", "Home"), "tasks,environment,changes");
  assert.equal(moveSection(order, shown, "changes", "ArrowDown").length, order.length);
  for (const [id, key] of [["environment", "ArrowUp"], ["tasks", "ArrowDown"], ["changes", "Enter"]] as const)
    assert.equal(moveSection(order, shown, id, key), order);
});
