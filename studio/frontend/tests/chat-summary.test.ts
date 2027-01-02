// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { EditedFile } from "../src/features/chat/lib/chat-edits.ts";
import type { ChatFile } from "../src/features/chat/lib/chat-files.ts";
import {
  SUMMARY_SECTIONS,
  moveSection,
  summaryOrder,
  threadSources,
  withNetEdits,
} from "../src/features/chat/lib/chat-summary.ts";
import { readSrc } from "./helpers/kit.ts";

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

test("a saved section order survives junk, and a key steps over a hidden section", () => {
  for (const saved of [null, "x", ["gone", 3]]) assert.deepEqual(summaryOrder(saved), SUMMARY_SECTIONS);
  const order = summaryOrder(["tasks", "gone", "environment", "tasks", "changes"]);
  assert.deepEqual(order, ["tasks", "outputs", "sources", "connectors", "environment", "changes", "activity"]);
  const shown = ["tasks", "environment", "changes"];
  assert.deepEqual(moveSection(order, shown, "environment", "ArrowUp").filter((id) => shown.includes(id)), ["environment", "tasks", "changes"]);
  assert.equal(moveSection(order, shown, "tasks", "ArrowUp"), order);
});

test("a chat file takes its net diff, no edits when it is back, and its own list when that is not known", () => {
  const file = (name: string, sessionId = "s", edits: string[] | undefined = ["one", "two"]): ChatFile => ({
    id: name, name, kind: "file", messageId: null, prompt: null, sandbox: { sessionId, name }, edits,
  });
  const edited = (path: string, diff?: string, madeIn?: number) =>
    ({ path, madeIn, ...(diff === undefined ? {} : { net: { diff, status: diff === "" ? "unchanged" : "modified" } }) }) as EditedFile;
  const files = [file("changed"), file("back"), file("unknown"), file("changed", "side chat"), { ...file("changed"), edits: undefined }, file("back", "s@1")];
  const nets = [edited("changed", "net"), edited("back", ""), edited("unknown"), edited("back", "earlier folder", 1)];
  assert.deepEqual(
    withNetEdits(files, nets, (madeIn) => (madeIn === undefined ? "s" : `s@${madeIn}`)).map(({ edits }) => edits),
    [["net"], [], ["one", "two"], ["one", "two"], undefined, ["earlier folder"]],
  );
  const unclear = { path: "changed", net: { diff: null, status: "modified" } } as EditedFile;
  assert.deepEqual(withNetEdits([file("changed")], [unclear], () => "s")[0]?.edits, [""], "still marked as edited");
});

test("a creation without a receipt diff shows the command's addition in Files", () => {
  const named = (name: string, sessionId = "s"): ChatFile => ({
    id: name, name, kind: "file", messageId: "reply", prompt: null, sandbox: { sessionId, name },
  });
  const diff = "@@ -0,0 +1,2 @@\n+First\n+Tail";
  const files = [named("listed"), named("notes", "other"), named("notes"), named("back")];
  const edits = [
    { path: "notes", net: { status: "added", diff } },
    { path: "back", net: { status: "unchanged", diff: "" } },
  ] as EditedFile[];
  assert.deepEqual(withNetEdits(files, edits, () => "s").map((file) => file.edits), [undefined, undefined, [diff], []]);
});

test("the summary's chat changes leave out files that are back where they started", () => {
  assert.match(readSrc("features/chat/components/chat-summary.tsx"), /const edits = stillChanged\(useChatEdits\(\)\);/);
});

test("a section at rest has no drag bounds, which would move it when the panel grows", () => {
  assert.match(readSrc("features/chat/components/chat-summary.tsx"), /dragConstraints=\{held && bounds \? bounds : undefined\}/);
});
