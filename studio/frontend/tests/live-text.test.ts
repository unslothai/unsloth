// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { liveFence } from "../src/features/chat/artifacts/html-fences.ts";
import {
  fileNameOf,
  liveTitle,
  messagesWithLiveTitles,
  pageFileName,
  withLiveTitles,
} from "../src/features/chat/live/live-text.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

const NAMES = { drawing: "Drawing", page: "Page" };
const CIRCUIT = "<svg><title>A simple\n  circuit &amp; lamp</title><rect/></svg>";
const QUIZ = "<title>Quiz</title><p>?</p>";
const fenced = (info: string, body: string, run = "```") => `${run}${info}\n${body}\n${run}`;
const title = (line: string, source: string) => {
  const fence = liveFence(line, source, true);
  assert.ok(fence, `${line}: ${source}`);
  return liveTitle(fence, NAMES);
};

test("a live block is called by its title, its file, or what it is", () => {
  assert.equal(title("svg live", CIRCUIT), "A simple circuit & lamp");
  assert.equal(title("svg live", "<svg><rect/></svg>"), "Drawing");
  assert.equal(title("svg live", "<svg><title> </title></svg>"), "Drawing");
  assert.equal(title("html live", "<title>Quiz &#8212; 5&nbsp;questions</title><p>go</p>"), "Quiz — 5 questions");
  assert.equal(title("html live", "<p>go</p>"), "Page");
  assert.equal(title("html live", "out/beam.html"), "beam.html");
  assert.equal(title("html live", "C:\\work\\beam.HTM"), "beam.HTM");
  assert.equal(title("tsx live", 'export default () => <><title>{t("x")}</title></>;'), "Page");
});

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

test("only the assistant's text parts change, each part on its own", () => {
  const image = { type: "image", image: "x" };
  const block = fenced("svg live", CIRCUIT);
  const content = [{ type: "text", text: "Looking" }, { type: "tool-call" }, { type: "text", text: block }, image];
  const messages: { role: string; content: unknown }[] = [
    { role: "user", content: [{ type: "text", text: block }] },
    { role: "assistant", content },
    { role: "assistant", content: block },
  ];
  const titled = messagesWithLiveTitles(messages, NAMES);
  assert.equal(titled[0], messages[0]);
  assert.deepEqual(titled[1]?.content, [
    { type: "text", text: "Looking" },
    { type: "tool-call" },
    { type: "text", text: "A simple circuit & lamp" },
    image,
  ]);
  assert.equal(titled[2]?.content, "A simple circuit & lamp");
});

test("the first title and the turn preview read titles before they cut or join the text", () => {
  assert.match(
    readSrc("features/chat/runtime-provider.tsx"),
    /\.map\(\(p\) => \(m\.role === "assistant" \? withLiveTitles\(p\.text, liveNames\(\)\) : p\.text\)\)\s*\.join\(""\)/,
  );
  assert.match(
    readSrc("components/assistant-ui/turn-navigation.tsx"),
    /previewText\(message\.content, REPLY_PREVIEW_CHARS, \(part, at\) =>\s*titledText\(/,
  );
});

test("the turn preview reads a title again when the app's language changes", () => {
  const source = readSrc("components/assistant-ui/turn-navigation.tsx");
  const start = source.indexOf("const TITLED_TEXT_RENEW_MS");
  const { outputText } = ts.transpileModule(source.slice(start, source.indexOf("function previewText(", start)), {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  });
  let names = NAMES;
  let read = 0;
  const known = {
    mayHoldLive: () => true,
    liveNames: () => ({ ...names }),
    withLiveTitles: (text: string, of: typeof NAMES) => {
      read += 1;
      return withLiveTitles(text, of);
    },
  };
  const titledText: (part: string, text: string, running: boolean) => string = new Function(
    ...Object.keys(known),
    `${outputText} return titledText;`,
  )(...Object.values(known));
  const block = fenced("svg live", "<svg><rect/></svg>");
  assert.equal(titledText("m1:0", block, false), "Drawing");
  assert.equal(titledText("m1:0", block, false), "Drawing");
  assert.equal(read, 1, "every key press asks for the preview");
  names = { drawing: "Zeichnung", page: "Seite" };
  assert.equal(titledText("m1:0", block, false), "Zeichnung");
  assert.equal(titledText("m1:0", block, true), "Zeichnung");
  assert.equal(read, 2);
});
