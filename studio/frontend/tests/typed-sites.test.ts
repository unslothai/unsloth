// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  attachSubmission,
  messageAllowing,
  stageSubmission,
  submissionOf,
  suggestedHosts,
} from "../src/features/chat/utils/typed-sites.ts";

const store: Record<string, string> = Object.create({
  getItem: (key: string) => store[key] ?? null,
  setItem: (key: string, value: string) => (store[key] = value),
  removeItem: (key: string) => delete store[key],
});
Object.assign(globalThis, { window: { localStorage: store, sessionStorage: store }, BroadcastChannel: undefined });

const message = (text: string, role = "user") => ({
  role,
  content: [{ type: "text", text }],
  metadata: { custom: {} as Record<string, unknown> },
});

function send(text: string, sites: string[] = [], thread = "chat") {
  const sent = message(text);
  stageSubmission(thread, submissionOf({ key: thread, text, sites }, text));
  attachSubmission(sent, thread);
  return sent;
}

test("links and bare names are offered under the name the server approves", () => {
  for (const [text, hosts] of [
    ["fetch https://www.iana.org/ and iana.org.", ["www.iana.org", "iana.org"]],
    ["请阅读https://iana.org/", ["iana.org"]],
    ["Source:HTTPS://www.iana.org/domains", ["www.iana.org"]],
    ["请阅读https://iana.org.evil.test/", ["iana.org.evil.test"]],
    ["请阅读https://alice:secret@iana.org/", []],
    ["https://iana.org/?next=https://example.com/", ["iana.org"]],
    ["Read 'https://iana.org' and 'example.com'", ["iana.org", "example.com"]],
    ["Read https://iana.org; then https://example.com: now", ["iana.org", "example.com"]],
    ["[iana.org](https://example.com/)", ["iana.org", "example.com"]],
    ["请阅读https://iana.org，谢谢", []],
    ["https://bücher.example", ["xn--bcher-kva.example"]],
    ["edit config.yaml, train.ipynb, model.gguf and main.rs, e.g. for 3.14 or 127.0.0.1", []],
    ["https://nas/ http://10.0.0.1/ localhost:3000", []],
    [Array.from({ length: 12 }, (_, n) => `https://s${n}.test`).join(" "), Array.from({ length: 8 }, (_, n) => `s${n}.test`)],
  ] as const) {
    assert.deepEqual(suggestedHosts(text), hosts, text);
  }
});

test("a mention allows nothing, a pick allows only that website", () => {
  const text = "Compare https://www.iana.org/ with https://example.com";
  assert.equal(messageAllowing("iana.org", [send(text)]), undefined);
  assert.deepEqual(send(text).metadata.custom, {});
  const picked = send(text, ["iana.org"]);
  assert.equal(messageAllowing("www.IANA.org", [picked]), picked);
  for (const host of ["example.com", "data.iana.org", "iana.org.evil.test"]) {
    assert.equal(messageAllowing(host, [picked]), undefined, host);
  }
});

test("a pick applies only to its own message and text", () => {
  const picked = send("open iana.org", ["iana.org"]);
  assert.equal(messageAllowing("iana.org", [picked, message("Done.", "assistant")]), picked);
  assert.equal(messageAllowing("iana.org", [picked, send("open iana.org again")]), undefined);
  picked.content[0].text += " later";
  assert.equal(messageAllowing("iana.org", [picked]), undefined);
  assert.equal(submissionOf({ key: "chat", text: "open iana.org", sites: ["iana.org"] }, "open iana.org now"), undefined);
  assert.equal(messageAllowing("iana.org", [message("open iana.org", "assistant")]), undefined);
});

test("a pick whose send failed does not reach another message", () => {
  const choice = { key: "one", text: "open iana.org", sites: ["iana.org"] };
  stageSubmission("one", submissionOf(choice, choice.text));
  assert.equal(messageAllowing("iana.org", [send("open iana.org", [], "two")]), undefined);
  assert.equal(messageAllowing("iana.org", [send("open iana.org", [], "one")]), undefined);
  stageSubmission("one", submissionOf(choice, choice.text));
  const other = message("hello");
  attachSubmission(other, "one");
  assert.deepEqual(other.metadata.custom, {});
});

test("a waiting message keeps its pick over a restart", async () => {
  const queue = await import("../src/features/chat/utils/prompt-queue-storage.ts");
  const submission = { text: "open iana.org", sites: ["iana.org"] };
  queue.savePromptQueues(new Map([["one", [{ id: "1", prompt: submission.text, submission }, { id: "2", prompt: "hi" }]]]));
  const saved = JSON.parse(Object.entries(store).find(([key]) => key.startsWith("unsloth_prompt_queue"))![1]);
  assert.deepEqual(saved[0].submission, submission);
  assert.equal("submission" in saved[1], false);
});

test("a long text costs no noticeable time", () => {
  for (const piece of ["dGhpcyBpcyBiYXNlNjQ", "a.b,", "_", ".", "//a", "https:", "a@", "1:", "a.b "]) {
    const started = performance.now();
    suggestedHosts(piece.repeat(200_000 / piece.length));
    assert.ok(performance.now() - started < 1000, piece);
  }
});
