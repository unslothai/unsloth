// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { annotationsContentText, annotationsOfFile } from "../src/features/chat/utils/document-annotations.ts";
import { recallMessage, sentMessageTexts } from "../src/features/chat/utils/message-recall.ts";
import { completeTextAttachment } from "../src/features/chat/utils/queued-text-attachments.ts";
import { attachmentContentText, pastedTextOf } from "../src/features/chat/utils/pasted-text.ts";

const user = (text: string, ...cards: string[]) => ({
  role: "user",
  content: text ? [{ type: "text", text }] : [],
  attachments: cards.map((body) => ({ content: [{ type: "text", text: body }] })),
});
const paste = (body: string) => attachmentContentText("paste.txt", body, true, body.length);
const upload = attachmentContentText("notes.txt", "Ordinary notes", false);
const long = "  " + "x".repeat(3996) + "\r\n";
const short = "y".repeat(3999);

test("Up and Down recall pasted questions in order and skip only complete duplicates", () => {
  const turns = [
    user(short),
    { ...user("ignored"), role: "assistant" },
    user("", paste(long)),
    user("", paste(long)),
    user("", upload),
    user("Read it", paste("A")),
    user("Read it", paste("B")),
  ];
  const newest = recallMessage("ArrowUp", "", null, turns);
  assert.ok(newest);
  assert.equal(newest.text, "Read it");
  assert.equal(pastedTextOf(newest.files[0]), "B");
  const previous = recallMessage("ArrowUp", newest.text, newest, turns, newest.files);
  assert.ok(previous);
  assert.equal(pastedTextOf(previous.files[0]), "A");
  const only = recallMessage("ArrowUp", previous.text, previous, turns, previous.files);
  assert.ok(only);
  assert.equal(only.text, "");
  assert.equal(pastedTextOf(only.files[0]), long);
  const old = recallMessage("ArrowUp", "", only, turns, only.files);
  assert.equal(old?.text, short);
  assert.equal(recallMessage("ArrowUp", short, old, turns), null);
  const down = recallMessage("ArrowDown", short, old, turns);
  assert.equal(pastedTextOf(down?.files[0]), long);
  assert.deepEqual(recallMessage("ArrowDown", newest.text, newest, turns, newest.files)?.files, []);
  assert.deepEqual(sentMessageTexts(turns), ["Read it", short]);
});

test("recall leaves drafts, extra attachments and edited turns alone", () => {
  const turns = [user("Earlier"), user("Read it", paste(long))];
  const shown = recallMessage("ArrowUp", "", null, turns);
  assert.ok(shown);
  const other = new File(["note"], "note.txt");
  for (const key of ["ArrowUp", "ArrowDown"]) {
    assert.equal(recallMessage(key, "draft", null, turns), null);
    assert.equal(recallMessage(key, "", null, turns, [other]), null);
    assert.equal(recallMessage(key, "Read it!", shown, turns, shown.files), null);
    assert.equal(recallMessage(key, "Read it", shown, turns, []), null);
    assert.equal(recallMessage(key, "Read it", shown, turns, [...shown.files, other]), null);
  }
});

test("multiple pastes stay condensed and ordered around annotations without expanding older turns", () => {
  const large = "    " + "a".repeat(1_000_000);
  const annotations = { file: "Answer", chat: true, items: [{ quote: "Teams", request: "Which?" }] };
  const old = { ...user(""), get attachments(): never { throw Error("not selected"); } };
  const turns = [old, user("Explain", paste(long), upload, annotationsContentText(annotations), paste(large))];
  const next = recallMessage("ArrowUp", "", null, turns);
  assert.ok(next);
  assert.equal(next.text, "Explain");
  assert.equal(next.files.length, 3);
  assert.equal(pastedTextOf(next.files[0]), long);
  assert.deepEqual(annotationsOfFile(next.files[1]), annotations);
  assert.equal(pastedTextOf(next.files[2]), large);
});

test("arrows walk ordinary messages and clear the latest one", () => {
  const turns = [user("old"), user("new")];
  const first = recallMessage("ArrowUp", "", null, turns);
  assert.equal(first?.text, "new");
  assert.equal(recallMessage("ArrowUp", "new", first, turns)?.text, "old");
  assert.equal(recallMessage("ArrowDown", "new", first, turns)?.text, "");
  assert.equal(recallMessage("ArrowUp", "new!", first, turns), null);
  assert.equal(recallMessage("ArrowDown", "", null, turns), null);
});

test("resending a recalled paste preserves its marker and exact body after reload", async () => {
  const turns = JSON.parse(JSON.stringify([user("", paste(long))]));
  const file = recallMessage("ArrowUp", "", null, turns)?.files[0];
  assert.ok(file);
  const resent = completeTextAttachment({
    id: "new",
    file,
    type: "document",
    name: file.name,
    contentType: file.type,
    status: { type: "requires-action", reason: "composer-send" },
  }, await file.text());
  assert.deepEqual(resent.content, [
    { type: "text", text: attachmentContentText(file.name, long, true, file.size) },
  ]);
});
