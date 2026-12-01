// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// #20376: streamed tool arguments are parsed once per publish, not per fragment. A turn cut by the
// token limit ends its provisional card with tool_end and no tool_start, so tool_end must parse the
// pending tail before it drops the buffer.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";
import ts from "@typescript/typescript6";

const ADAPTER = readFileSync(
  new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
  "utf8",
);

const between = (start: string, end: string, from = 0): string => {
  const a = ADAPTER.indexOf(start, from);
  const b = ADAPTER.indexOf(end, a);
  assert.ok(a >= 0 && b > a, `region ${start} .. ${end} moved`);
  return ADAPTER.slice(a, b);
};

function loadParser(parts: Record<string, unknown>[], live: Map<string, string>) {
  const unparsed = new Set<string>();
  const body = between("let livePreviewBuild = false;", "const buildAssistantContent =");
  const deferred: number[] = [];
  const source = `${body}; deferLiveArgsParse = () => deferred.push(1); ({ parseLiveToolArgsFor, flushLiveToolArgs, setPreview: (v) => { livePreviewBuild = v; }, addChars: (n) => { unparsedLiveArgsChars += n; } })`;
  const compiled = ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  }).outputText;
  let now = 0;
  const api = vm.runInNewContext(compiled, {
    unparsedLiveArgs: unparsed,
    liveArgsTextById: live,
    toolCallParts: parts,
    parseLiveToolArgs: (text: string) => ({ args: { code: text }, argsText: text }),
    performance: { now: () => (now += 10) },
    MAX_HELD_CHARS: 256,
    deferred,
  });
  return { ...api, unparsed, deferred };
}

test("tool_end parses a pending argument tail before dropping its buffer", () => {
  const handler = between(
    '} else if (toolEvent.type === "tool_end") {',
    "const idx = toolCallParts.findIndex(",
  );
  const parse = handler.indexOf("if (unparsedLiveArgs.has(id)) parseLiveToolArgsFor(id);");
  const drop = handler.indexOf("liveArgsTextById.delete(id);");
  assert.ok(parse !== -1 && drop > parse, "tool_end drops the buffer before parsing its tail");

  const parts: Record<string, unknown>[] = [
    { type: "tool-call", toolCallId: "c", args: { code: "print(1" }, argsText: "print(1" },
  ];
  const live = new Map([["c", "print(1)\nprint(2)"]]);
  const { parseLiveToolArgsFor, unparsed } = loadParser(parts, live);
  unparsed.add("c");
  parseLiveToolArgsFor("c");
  live.delete("c");
  assert.deepEqual(parts[0].args, { code: "print(1)\nprint(2)" });
  assert.equal(unparsed.size, 0);
});

test("the run's publish gate is held when a live parse is skipped", () => {
  assert.match(
    ADAPTER,
    /const canPublish = createStreamPublishGate\(\);\s*deferLiveArgsParse = \(\) => canPublish\.hold\(\);/,
  );
});

test("a throttled live preview defers the parse; the next final build catches up", () => {
  const parts: Record<string, unknown>[] = [
    { type: "tool-call", toolCallId: "c", args: {}, argsText: "" },
  ];
  const live = new Map([["c", "a"]]);
  const { flushLiveToolArgs, setPreview, unparsed, deferred } = loadParser(parts, live);
  unparsed.add("c");
  setPreview(true);
  flushLiveToolArgs();
  assert.deepEqual(parts[0].args, { code: "a" });

  live.set("c", "ab");
  unparsed.add("c");
  flushLiveToolArgs();
  assert.deepEqual(parts[0].args, { code: "a" }, "the preview was not throttled");
  assert.equal(deferred.length, 1, "a skipped parse must ask for a trailing publish");

  setPreview(false);
  flushLiveToolArgs();
  assert.deepEqual(parts[0].args, { code: "ab" });
  assert.equal(unparsed.size, 0);
});

test("a cooling-down preview still parses once MAX_HELD_CHARS are unparsed", () => {
  const handler = between('if (toolEvent.type === "tool_args") {', "continue;");
  assert.match(handler, /unparsedLiveArgs\.add\(liveId\);\s*unparsedLiveArgsChars \+= fragment\.length;/);

  const parts: Record<string, unknown>[] = [
    { type: "tool-call", toolCallId: "c", args: {}, argsText: "" },
  ];
  const live = new Map([["c", "a"]]);
  const { flushLiveToolArgs, setPreview, addChars, unparsed } = loadParser(parts, live);
  setPreview(true);
  unparsed.add("c");
  addChars(1);
  flushLiveToolArgs();
  live.set("c", "a".repeat(300));
  unparsed.add("c");
  addChars(299);
  flushLiveToolArgs();
  assert.equal((parts[0].args as { code: string }).code.length, 300, "the cap must override the cooldown");
});
