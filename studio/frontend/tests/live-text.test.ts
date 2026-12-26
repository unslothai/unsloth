// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { fileNameOf, pageFileName, withLiveTitles } from "../src/features/chat/live/live-text.ts";

const NAMES = { drawing: "Drawing", page: "Page" };
const CIRCUIT = "<svg><title>A simple\n  circuit &amp; lamp</title><rect/></svg>";
const QUIZ = "<title>Quiz</title><p>?</p>";
const fenced = (info: string, body: string, run = "```") => `${run}${info}\n${body}\n${run}`;

test("a block only names a page when it is one line that ends in .html", () => {
  const paths = ["beam.html", " beam.htm\n", "out/my report.html", "C:\\work\\beam.html", "sandbox:/mnt/data/beam.html"];
  for (const path of paths) {
    assert.equal(pageFileName(path), path.trim(), path);
  }
  const others = [
    "",
    "beam.txt",
    "<a href=x.html",
    "a.html\nb.html",
    "https://example.com/a.html",
    "//cdn.example.com/a.html",
    "www.example.com/a.html",
    ".html is a file ending",
  ];
  for (const source of others) {
    assert.equal(pageFileName(source), null, source);
  }
  assert.equal(fileNameOf("beam.html"), "beam.html");
});

test("a text keeps its words, with each live block as its title", () => {
  const code = fenced("python", "x = 1");
  const text = ["Before", fenced("svg live", CIRCUIT), "Between", fenced("svg-live", "<svg/>", "~~~~"), code].join("\n\n");
  assert.equal(
    withLiveTitles(text, NAMES),
    ["Before", "A simple circuit & lamp", "Between", "Drawing", code].join("\n\n"),
  );
  const quoted = `> ${fenced("svg live", CIRCUIT).replaceAll("\n", "\n> ")}`;
  assert.equal(withLiveTitles(quoted, NAMES), "> A simple circuit & lamp");
  assert.equal(withLiveTitles("Cut:\n\n```svg live\n<svg><title>Half</title><re", NAMES), "Cut:\n\nHalf");
  const page = fenced("html live", QUIZ);
  assert.equal(withLiveTitles(`A quiz:\n\n${page}`, NAMES, true), "A quiz:\n\nQuiz");
  assert.equal(withLiveTitles(page, NAMES, false), page, "a page is code while pages are off");
});
