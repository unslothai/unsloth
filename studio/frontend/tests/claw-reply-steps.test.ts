// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { madeMedia, replyStep, replyWork } from "../src/features/claw/chat/reply-steps.ts";

const text = (value: string) => ({ type: "text", text: value });
const tool = (toolName: string, extra: object = {}) => ({ type: "tool-call", toolName, ...extra });
const thought = { type: "reasoning", text: "hm" };

test("tools are named by what they are for", () => {
  const gmail = { provenance: { mcp_server: "Gmail" } };
  for (const [name, extra, step] of [
    ["terminal", {}, { id: "code" }],
    ["browser_click", {}, { id: "browser" }],
    ["edit_file", { args: { path: "MEMORY.md" } }, { id: "memory" }],
    ["edit_file", { args: { path: "out/MEMORY.md" } }, { id: "files" }],
    ["mcp__g1__search", gmail, { id: "app", server: "g1", name: "Gmail" }],
    ["job_done", {}, null],
    ["brand_new", {}, { id: "other" }],
  ] as const) {
    assert.deepEqual(replyStep(tool(name, extra)), step);
  }
});

test("a reply's work is each step once, and the tool running now", () => {
  const parts = [tool("python", { result: "1" }), tool("terminal", { result: "" }), tool("web_search")];
  const work = replyWork(parts, true);
  assert.deepEqual(work.steps.map((step) => step.id), ["code", "web"]);
  assert.deepEqual([work.busy, work.now?.id, work.details], [true, "web", true]);
  assert.equal(replyWork(parts, false).busy, false);
});

test("the typing bubble goes while text is written, sources after it or not", () => {
  assert.equal(replyWork([text("The latest"), { type: "source" }], true).busy, false);
  assert.equal(replyWork([text(" ")], true).busy, true);
});

test("only thoughts, or a single step, open straight to the content", () => {
  assert.equal(replyWork([thought, text("Hi"), thought], false).direct, true);
  assert.equal(replyWork([tool("python")], false).direct, true);
  assert.equal(replyWork([thought, tool("python")], false).direct, false);
});

test("a changed picture is a step with pictures too", () => {
  assert.deepEqual(replyWork([tool("edit_picture")], false).steps.map((step) => step.id), ["image"]);
});

test("made pictures show once: in the reply, or as the file that was sent", () => {
  const result = { text: "", sessionId: "s", images: ["out/cat.png"] };
  const made = { session: "s", kind: "image", files: ["out/cat.png"] };
  assert.deepEqual(madeMedia("generate_image", result, []), made);
  assert.equal(madeMedia("generate_image", result, ["cat.png"]), null);
  assert.equal(madeMedia("python", "1048576", []), null);
});
