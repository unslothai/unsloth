// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { MemoryDoc, joinMemory, splitMemory } from "../src/features/claw/memory/memory-doc.ts";

test("a memory file comes back exactly as it was when nothing is edited", () => {
  for (const text of [
    "",
    "# User",
    "# User\n\n- Name: Ana\n- Language:\n- Notes:\n",
    "# User\n\n- Name: Ana\n- Language: \n\nLikes tea\n",
    "# User\r\n\r\n- Name: Ana\r\n- Notes:\r\n",
    "- Name: Ana",
    "\n\n- Name:  two spaces\nplain\n- Later: x\n",
    "# Memory\n\nFacts.\n\n## Inbox\n- a: b\n",
    "## Inbox\ntext",
  ]) {
    for (const fields of [true, false]) assert.equal(joinMemory(splitMemory(text, fields)), text, JSON.stringify(text));
  }
});

test("fields and body edit without disturbing the rest", () => {
  const parts = splitMemory("# User\n\n- Name: Ana\n- Language:\n", true);
  assert.deepEqual(parts.fields, [{ label: "Name", value: "Ana" }, { label: "Language", value: "" }]);
  parts.fields[1].value = "French";
  assert.equal(joinMemory(parts), "# User\n\n- Name: Ana\n- Language: French\n");
  assert.equal(joinMemory({ ...splitMemory("# User", true), body: "Likes tea" }), "# User\n\nLikes tea");
  assert.equal(joinMemory({ ...splitMemory("- Name: Ana", true), body: "Likes tea" }), "- Name: Ana\n\nLikes tea");
});

test("typing during a save is saved next, with the new etag", async () => {
  const sent: [string, string | null][] = [];
  let release = () => {};
  const doc = new MemoryDoc("USER.md", "a", "e0", async (_name, text, etag) => {
    sent.push([text, etag]);
    if (sent.length === 1) await new Promise<void>((resolve) => { release = resolve; });
    return { etag: `e${sent.length}` };
  });
  doc.draft = "ab";
  const first = doc.flush();
  doc.draft = "abc";
  const second = doc.flush();
  release();
  await Promise.all([first, second]);
  assert.deepEqual(sent, [["ab", "e0"], ["abc", "e1"]]);
  assert.equal(doc.dirty, false);
});

test("a refused save keeps the draft, and keeping mine overwrites", async () => {
  const doc = new MemoryDoc("USER.md", "a", "old", async (_name, _text, etag) => {
    if (etag === "old") throw new Error("409");
    return { etag: "new" };
  });
  doc.draft = "mine";
  await assert.rejects(doc.flush());
  assert.equal(doc.dirty, true);
  await doc.flush(true);
  assert.equal(doc.dirty, false);
});
