// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { lastTextPart, madeMedia, replyStep, replyWork, startsNewTime, TIME_GAP_MS } from "../src/features/claw/chat/reply-steps.ts";

const text = (value: string) => ({ type: "text", text: value });
const tool = (toolName: string, extra: object = {}) => ({ type: "tool-call", toolName, ...extra });

test("tools are named by what they are for", () => {
  assert.deepEqual(replyStep(tool("terminal")), { id: "code" });
  assert.deepEqual(replyStep(tool("browser_click")), { id: "browser" });
  assert.deepEqual(replyStep(tool("edit_file", { args: { path: "MEMORY.md" } })), { id: "memory" });
  assert.deepEqual(replyStep(tool("edit_file", { args: { path: "out/MEMORY.md" } })), { id: "files" });
  assert.deepEqual(replyStep(tool("mcp__g1__search", { provenance: { mcp_server: "Gmail" } })), { id: "app", server: "g1", name: "Gmail" });
  assert.equal(replyStep(tool("job_done")), null);
  assert.deepEqual(replyStep(tool("brand_new")), { id: "other" });
});

test("a reply's work is each step once, and the tool running now", () => {
  const parts = [{ type: "reasoning", text: "hm" }, tool("python", { result: "1" }), tool("terminal", { result: "" }), tool("web_search")];
  const work = replyWork(parts, true);
  assert.deepEqual(work.steps.map((step) => step.id), ["code", "web"]);
  assert.deepEqual([work.busy, work.now?.id, work.details], [true, "web", true]);
  assert.equal(replyWork(parts, false).busy, false);
});

test("the typing bubble goes while text is written, sources after it or not", () => {
  assert.equal(replyWork([text("The latest"), { type: "source" }], true).busy, false);
  assert.equal(replyWork([], true).busy, true);
  assert.equal(replyWork([text(" ")], true).busy, true);
  assert.equal(replyWork([text("Hi"), { type: "reasoning", text: "" }], false).details, false);
});

test("only thoughts, or a single step, open straight to the content", () => {
  const thought = { type: "reasoning", text: "hm" };
  assert.equal(replyWork([thought, text("Hi")], false).direct, true);
  assert.equal(replyWork([thought, text("Hi"), thought], false).direct, true);
  assert.equal(replyWork([tool("python")], false).direct, true);
  assert.equal(replyWork([thought, tool("python")], false).direct, false);
});

test("a time shows after a pause and above an earlier conversation", () => {
  const now = 100 * TIME_GAP_MS;
  assert.equal(startsNewTime(now, now - TIME_GAP_MS, now), true);
  assert.equal(startsNewTime(now, now - 60_000, now), false);
  assert.equal(startsNewTime(now, undefined, now), false);
  assert.equal(startsNewTime(now - TIME_GAP_MS, undefined, now), true);
});

test("made pictures show once: in the reply, or as the file that was sent", () => {
  const result = { text: "", sessionId: "s", images: ["out/cat.png"] };
  assert.deepEqual(madeMedia("generate_image", result, []), { session: "s", kind: "image", files: ["out/cat.png"] });
  assert.equal(madeMedia("generate_image", result, ["cat.png"]), null);
  assert.equal(madeMedia("python", "1048576", []), null);
  assert.deepEqual(madeMedia("generate_video", { sessionId: "s", files: [{ name: "a.mp4" }] }, [])?.files, ["a.mp4"]);
});
