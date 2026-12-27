// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { fenceLanguage, liveFence } from "../src/features/chat/artifacts/html-fences.ts";
import {
  cutOffLiveSource,
  findLiveFences,
} from "../src/features/chat/live/live-fences.ts";
import { mayHoldLive } from "../src/features/chat/live/live-word.ts";

const SVG = '<svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="4"/></svg>';
const PAGE = "<h1>Quiz</h1><script>go()</script>";
const FULL_PAGE = "<!doctype html><html><body>hi</body></html>";
const APP = "export default function App() { return <p>hi</p>; }";
const kind = (line: string, source: string, pages = true) =>
  liveFence(line, source, pages)?.kind ?? null;
const fenced = (info: string, body: string, run = "```") => `${run}${info}\n${body}\n${run}`;

test("live counts after a space, a dash or a colon, and nothing else does", () => {
  const live = ["svg live", "svg-live", "svg:live", "SVG Live", "svg  live", 'svg live title="A"', " svg live "];
  for (const line of live) {
    assert.equal(kind(line, SVG), "drawing", line);
    assert.equal(fenceLanguage(line).toLowerCase(), "svg", line);
    assert.equal(mayHoldLive(fenced(line, SVG)), true, line);
  }
  const code = ["svg", "svglive", "svg lively", "svg live-ish", "live", "live svg", "svg title live", "python live", "mermaid live", ""];
  for (const line of code) {
    assert.equal(kind(line, SVG), null, line);
  }
  assert.equal(mayHoldLive("Live in the moment. Write svg live on a card."), false);
  assert.equal(fenceLanguage("python startLine=10"), "python");
  assert.equal(fenceLanguage(""), "");
});

test("the content wins over the language", () => {
  for (const line of ["svg live", "html live", "xml live", "jsx live", "tsx live"]) {
    assert.equal(kind(line, SVG), "drawing", line);
    assert.equal(kind(line, SVG.replace("<circle", "<script>go()</script><circle")), "page", line);
    assert.equal(kind(line, SVG.replace("<circle", '<circle onclick="go()"')), "page", line);
  }
  assert.equal(kind("html live", PAGE), "page");
  assert.equal(kind("tsx live", APP), "page");
  assert.equal(kind("html live", "beam.html"), "page");
  assert.equal(kind("html live", `${SVG}<p>below</p>`), "page");
  assert.equal(kind("svg live", FULL_PAGE), "page");
  assert.equal(kind("svg live", "not a drawing"), "drawing");
  assert.equal(kind("xml live", "<note>hi</note>"), null);
  assert.equal(kind("xml live", `${SVG}${SVG}`), null);
});

test("with pages off, every page is code and drawings stay", () => {
  assert.equal(kind("svg live", SVG, false), "drawing");
  assert.equal(kind("html live", SVG, false), "drawing");
  const pages = [["html live", PAGE], ["tsx live", APP], ["svg live", FULL_PAGE], ["svg live", "<svg><script/></svg>"]];
  for (const [line, source] of pages) {
    assert.equal(kind(line, source, false), null, line);
  }
});
