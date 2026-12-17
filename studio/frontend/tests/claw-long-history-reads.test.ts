// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A long conversation opens from a small read: the thread view asks for the display view (long
// tool results of a server-written thread as previews), later reads download only what changed,
// a recovery never reads beside the history load, and a card loads its full result once.

import assert from "node:assert/strict";
import test from "node:test";

import {
  DELTA_THREAD_MAX_CHARS,
  deltaSnapshot,
  forgetDelta,
  knownDigests,
  mergeDelta,
  rememberDelta,
} from "../src/features/chat/api/message-delta-cache.ts";
import {
  FULL_TOOL_RESULT_CACHE_BYTES,
  fullToolResult,
  loadFullToolResult,
  retainFullToolResult,
  trimmedToolResultOf,
} from "../src/components/assistant-ui/trimmed-tool-result-store.ts";
import { readSrc } from "./helpers/kit.ts";

type Row = { id: string; text: string };

function slice(source: string, from: string, to: string): string {
  const start = source.indexOf(from);
  assert.ok(start !== -1, `not found: ${from}`);
  const end = source.indexOf(to, start + from.length);
  assert.ok(end !== -1, `not found: ${to}`);
  return source.slice(start, end);
}

test("a delta answer merged with the kept rows is the full list, in the server's order", () => {
  forgetDelta(null);
  const first = mergeDelta<Row>(new Map(), {
    ids: ["a", "b", "c"],
    messages: [
      { id: "a", text: "1" },
      { id: "b", text: "2" },
      { id: "c", text: "3" },
    ],
    digests: { a: "da", b: "db", c: "dc" },
  }, 300);
  assert.ok(first);
  assert.ok(rememberDelta("t", "display", 1, first.kept, first.chars));
  const snapshot = deltaSnapshot<Row>("t", "display", 1);
  assert.deepEqual(knownDigests(snapshot), { a: "da", b: "db", c: "dc" });
  // b changed, c was deleted, d is new.
  const next = mergeDelta<Row>(snapshot, {
    ids: ["a", "b", "d"],
    messages: [
      { id: "b", text: "2 edited" },
      { id: "d", text: "4" },
    ],
    digests: { b: "db2", d: "dd" },
  }, 200);
  assert.ok(next);
  assert.deepEqual(next.rows, [
    { id: "a", text: "1" },
    { id: "b", text: "2 edited" },
    { id: "d", text: "4" },
  ]);
  assert.deepEqual([...next.kept.keys()], ["a", "b", "d"]);
  assert.equal(next.kept.get("b")?.digest, "db2");
});

test("an answer naming a row the reader never had asks again for everything", () => {
  assert.equal(
    mergeDelta<Row>(new Map(), { ids: ["x"], messages: [], digests: {} }, 0),
    null,
  );
  assert.equal(
    mergeDelta<Row>(new Map(), { ids: ["x"], messages: [{ id: "x", text: "" }], digests: {} }, 0),
    null,
    "a returned row without its digest cannot be kept",
  );
});

test("kept rows belong to one auth session and a huge thread is not kept", () => {
  forgetDelta(null);
  const merged = mergeDelta<Row>(new Map(), {
    ids: ["a"],
    messages: [{ id: "a", text: "1" }],
    digests: { a: "da" },
  }, 10);
  assert.ok(merged);
  rememberDelta("t", "display", 1, merged.kept, merged.chars);
  assert.equal(deltaSnapshot("t", "display", 2).size, 0);
  assert.equal(deltaSnapshot("t", "other", 1).size, 0);
  assert.equal(rememberDelta("t", "display", 1, merged.kept, DELTA_THREAD_MAX_CHARS + 1), false);
  assert.equal(deltaSnapshot("t", "display", 1).size, 0, "a huge read drops the old copy too");
});

test("the delta read hands callers copies and falls back to a full read on an old server", () => {
  const api = readSrc("features/chat/api/chat-api.ts");
  const list = slice(api, "export async function listChatMessages", "\n}\n");
  assert.match(list, /if \(options\.view\) \{\s*const rows = await readChatMessagesDelta/);
  const delta = slice(api, "async function readChatMessagesDelta", "\n}\n");
  assert.match(delta, /messages:delta/);
  assert.match(delta, /response\.status === 404 \|\| response\.status === 405/);
  assert.match(delta, /structuredClone\(merged\.rows\)/);
});

test("the thread view reads the display view, and a recovery waits for the history load", () => {
  const provider = readSrc("features/chat/runtime-provider.tsx");
  const recover = slice(provider, "const recoverCurrentThread = ()", "\n    };\n");
  assert.match(recover, /if \(thread\.getState\(\)\.isLoading\) return Promise\.resolve\(false\);/);
  assert.match(recover, /readStoredChatMessages\(remoteId, \{ view: "display" \}\)/);
  const load = slice(provider, "async load() {", "append({ parentId, message }");
  assert.match(load, /listStoredChatMessages\(id, \{ view: "display" \}\)/);
  const storage = readSrc("features/chat/utils/chat-history-storage.ts");
  const read = slice(storage, "export async function readStoredChatMessages", "\n}\n");
  assert.match(read, /merged\.shouldSync && !options\.view/, "a display read is never written back");
});

test("every tool card goes through the full-result wrapper and shows the notice when open", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(
    thread,
    /const withToolCard = \(component: ToolCallMessagePartComponent\) =>\s*withToolConfirmation\(\(props\) => <ToolPartWithFullResult Component=\{component\} props=\{props\} \/>\);/,
  );
  assert.equal(
    (thread.match(/withToolConfirmation\(/g) ?? []).length,
    1,
    "no tool card skips the wrapper",
  );
  const fallback = readSrc("components/assistant-ui/tool-fallback.tsx");
  assert.match(
    slice(fallback, "function ToolFallbackContent", "\n}\n"),
    /\{children\}\s*<TrimmedToolResultNotice \/>/,
  );
});

test("the server's mark is read strictly", () => {
  assert.equal(trimmedToolResultOf({ result: "x" }), null);
  assert.equal(trimmedToolResultOf({ resultTrimmed: { size: "1" } }), null);
  assert.equal(trimmedToolResultOf({ resultTrimmed: { size: -1 } }), null);
  assert.deepEqual(trimmedToolResultOf({ resultTrimmed: { size: 9, media: true } }), {
    size: 9,
    media: true,
  });
});

test("a card's full result is fetched once, and again only after a failure", async () => {
  let calls = 0;
  let fail = true;
  const fetchResult = () => {
    calls += 1;
    return fail ? Promise.reject(new Error("offline")) : Promise.resolve("whole");
  };
  loadFullToolResult("k1", 5, fetchResult);
  loadFullToolResult("k1", 5, fetchResult);
  assert.equal(calls, 1);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(fullToolResult("k1")?.status, "failed");
  fail = false;
  loadFullToolResult("k1", 5, fetchResult);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(calls, 2);
  assert.deepEqual(fullToolResult("k1"), { status: "loaded", result: "whole", size: 5 });
  loadFullToolResult("k1", 5, fetchResult);
  assert.equal(calls, 2, "a loaded result is not fetched again");
});

test("old loaded results are dropped past the cap, except one an open card shows", async () => {
  const half = FULL_TOOL_RESULT_CACHE_BYTES / 2 + 1;
  const release = retainFullToolResult("open");
  for (const key of ["open", "old", "new"]) {
    loadFullToolResult(key, half, () => Promise.resolve(key));
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  assert.equal(fullToolResult("open")?.status, "loaded");
  assert.equal(fullToolResult("old"), undefined);
  assert.equal(fullToolResult("new")?.status, "loaded");
  release();
});
