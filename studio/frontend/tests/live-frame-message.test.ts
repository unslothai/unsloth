// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { PROGRESS_MAX_BYTES, progressBytes, readFrameMessage } from "../src/features/chat/live/frame-message.ts";

const BUILT = {
  added: 10,
  lines: 5,
  missing: [{ name: "lodash", address: "https://cdn.jsdelivr.net/npm/lodash@4/lodash.min.js" }],
};
const read = (event: string, fields: object = {}, built = BUILT) =>
  readFrameMessage({ type: "unsloth:live-event", event, ...fields }, built);

test("only what is agreed on counts as a message", () => {
  assert.deepEqual([read("loaded", { more: 1 }), read("alive")], [{ event: "loaded" }, { event: "alive" }]);
  assert.equal(read("anything"), null);
  for (const junk of [null, "text", 7, [], {}, { event: "loaded" }, { type: "unsloth:live-page", event: "loaded" }]) {
    assert.equal(readFrameMessage(junk, BUILT), null);
  }
});

test("a height is a whole number up to 100,000", () => {
  for (const height of [0, 40, 100_000]) assert.deepEqual(read("height", { height }), { event: "height", height });
  for (const height of [-1, 0.5, 100_001, Number.NaN, Number.POSITIVE_INFINITY, "40", null, undefined]) {
    assert.equal(read("height", { height }), null, String(height));
  }
});

test("a ground is a colour in six digits, or none", () => {
  for (const color of ["#0f172a", null]) assert.deepEqual(read("ground", { color }), { event: "ground", color });
  for (const color of ["#fff", "red", "#0f172a;x", "url(x)", 7, undefined]) {
    assert.equal(read("ground", { color }), null, String(color));
  }
});

test("progress is a map of texts, at most 20 KB as the server measures it", () => {
  const data = { best: "7", "": "" };
  assert.deepEqual(read("storage", { data }), { event: "storage", data });
  for (const junk of [null, [], "text", { best: 7 }, { best: null }, undefined]) {
    assert.equal(read("storage", { data: junk }), null, JSON.stringify(junk));
  }
  // Two bytes each in UTF-8, and {"a":""} around them.
  const fits = { a: "é".repeat((PROGRESS_MAX_BYTES - 8) / 2) };
  assert.equal(progressBytes(fits), PROGRESS_MAX_BYTES);
  assert.ok(read("storage", { data: fits }));
  assert.equal(read("storage", { data: { a: `${fits.a}x` } }), null);
});

test("half a character is replaced, because nothing can send or save it", () => {
  const data = { "\ud83d": "a\ude00b", ok: "😀" };
  assert.deepEqual(read("storage", { data }), { event: "storage", data: { "\ufffd": "a\ufffdb", ok: "😀" } });
  // The cut goes through the last emoji.
  assert.deepEqual(read("ask", { text: `x${"😀".repeat(1500)}` }), { event: "ask", text: `x${"😀".repeat(999)}\ufffd` });
});

test("an error has the line the model wrote, or none", () => {
  const at = (line: unknown, column: unknown = 3, more = {}) => {
    const message = read("error", { message: "x is null", line, column, ...more });
    assert.equal(message?.event, "error");
    const { text, line: own, column: ownColumn, prompt } = message.error;
    return [text, own, ownColumn, prompt];
  };
  assert.deepEqual(at(11), ["x is null", 1, 3, false]);
  assert.deepEqual(at(15), ["x is null", 5, 3, false]);
  // Before the page, after it, or not a number.
  for (const line of [10, 0, 16, "12.5x", null, undefined]) assert.deepEqual(at(line), ["x is null", 0, 0, false]);
  assert.deepEqual(at(12, 1, { kind: "prompt" }), ["x is null", 2, 1, true]);
  assert.equal(read("error", { message: " " }), null);
  assert.equal(read("error", { message: { text: "x" } }), null);
});

test("a blocked address is shown when network access, or a place beside the chat, would help", () => {
  const blocked = (blockedURI: unknown, effectiveDirective: unknown) => read("blocked", { blockedURI, effectiveDirective });
  const file = (host: string) => ({ event: "blocked", host, site: false });
  assert.deepEqual(blocked("https://api.example.com/data.json?q=1", "connect-src"), file("api.example.com"));
  assert.deepEqual(blocked("http://localhost:8080/x.js", "script-src-elem"), file("localhost:8080"));
  assert.deepEqual(blocked("https://unpkg.com/water.css", "style-src-elem"), file("unpkg.com"));
  assert.deepEqual(blocked("https://cdn.jsdelivr.net/npm/other.js", "script-src-elem"), file("cdn.jsdelivr.net"));
  for (const directive of ["frame-src", "child-src"]) {
    assert.deepEqual(blocked("https://www.youtube.com/embed/x", directive), {
      event: "blocked",
      host: "www.youtube.com",
      site: true,
    });
  }
  for (const [address, directive] of [
    ["https://fonts.gstatic.com/s/inter.woff2", "font-src"],
    ["https://fonts.googleapis.com/css2?family=Inter", "style-src-elem"],
    ["https://use.typekit.net/abc.css", "style-src"],
    ["https://use.fontawesome.com/all.css", "style-src-elem"],
    ["https://example.com/", "form-action"],
    ["https://example.com/", "base-uri"],
    ["https://example.com/a.swf", "object-src"],
    ["inline", "script-src-elem"],
    ["data", "connect-src"],
    ["", "connect-src"],
    ["https://", "connect-src"],
    ["https://cdn.jsdelivr.net/npm/lodash@4/lodash.min.js", "script-src-elem"],
    [7, null],
  ]) {
    assert.equal(blocked(address, directive), null, `${address} ${directive}`);
  }
});

test("the address a page opened is cut", () => {
  assert.deepEqual(read("navigated", { address: "https://example.com" }), { event: "navigated", address: "https://example.com" });
  assert.deepEqual(read("navigated", { address: "x".repeat(9000) }), { event: "navigated", address: "x".repeat(2048) });
  assert.deepEqual(read("navigated", { address: 7 }), { event: "navigated", address: "" });
});
