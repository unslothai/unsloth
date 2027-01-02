// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { MemoryDoc, joinMemory, splitMemory } from "../src/features/claw/memory/memory-doc.ts";

test("a memory file comes back exactly as it was when nothing is edited", () => {
  for (const text of [
    "",
    "# User",
    "# User\r\n\r\n- Name: Ana\r\n- Notes:\r\n",
    "\n\n- Name:  two spaces\nplain\n- Later: x\n",
  ]) {
    for (const fields of [true, false]) assert.equal(joinMemory(splitMemory(text, fields)), text);
  }
});

test("fields and body edit without disturbing the rest", () => {
  const parts = splitMemory("# User\n\n- Name: Ana\n- Language:\n", true);
  assert.deepEqual(parts.fields, [{ label: "Name", value: "Ana" }, { label: "Language", value: "" }]);
  parts.fields[1].value = "French";
  assert.equal(joinMemory(parts), "# User\n\n- Name: Ana\n- Language: French\n");
  for (const text of ["# User", "- Name: Ana"]) {
    assert.equal(joinMemory({ ...splitMemory(text, true), body: "Likes tea" }), `${text}\n\nLikes tea`);
  }
});

test("typing during a save is saved next; a refused save keeps the draft until mine overwrites", async () => {
  const sent: [string, string | null][] = [];
  let refuse = false;
  const doc = new MemoryDoc("USER.md", "a", "e0", async (_name, text, etag) => {
    sent.push([text, etag]);
    await Promise.resolve();
    if (refuse && etag) throw new Error("409");
    return { etag: `e${sent.length}` };
  });
  doc.draft = "ab";
  const first = doc.flush();
  doc.draft = "abc";
  await Promise.all([first, doc.flush()]);
  assert.deepEqual(sent, [["ab", "e0"], ["abc", "e1"]]);
  assert.equal(doc.dirty, false);

  refuse = true;
  doc.draft = "mine";
  await assert.rejects(doc.flush());
  assert.equal(doc.dirty, true);
  await doc.flush(true);
  assert.equal(doc.dirty, false);
});

test("mine is written over their version even when the draft reads as it did at first", async () => {
  let theirs = "changed elsewhere";
  const doc = new MemoryDoc("USER.md", "a", "stale", async (_name, text, etag) => {
    if (etag === "stale") throw new Error("409");
    theirs = text;
    return { etag: "e1" };
  });
  doc.draft = "b";
  await assert.rejects(doc.flush());
  doc.draft = "a";
  await doc.flush(true);
  assert.deepEqual([theirs, doc.etag, doc.dirty], ["a", "e1", false]);
});
