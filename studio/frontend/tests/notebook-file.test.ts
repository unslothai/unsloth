// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { notebookText, outputDocument, readNotebook, terminalText } from "../src/components/file-viewer/notebook.ts";
import { readableText } from "../src/features/chat/readable-text.ts";
import { readSrc } from "./helpers/kit.ts";

const PNG = "iVBORw0KGgo=";
const image = { kind: "image", src: `data:image/png;base64,${PNG}` };
const code = (source: unknown, outputs: unknown[] = [], execution_count: number | null = 1) => ({ cell_type: "code", source, outputs, execution_count });
const notebook = (...cells: unknown[]) => JSON.stringify({ nbformat: 4, metadata: { language_info: { name: "Python" } }, cells });
const outputsOf = (...outputs: unknown[]) => readNotebook(notebook(code("x", outputs))).cells[0]!.outputs;
const result = (data: Record<string, unknown>) => ({ output_type: "execute_result", data });

test("version 3 and 4 cells read the same, with pasted pictures in place", () => {
  const { language, cells } = readNotebook(
    notebook(
      { cell_type: "markdown", source: ["# A\n", "![a](attachment:my%20pic.png)"], attachments: { "my pic.png": { "image/png": PNG } } },
      code(["a = 1\n", "a"], [], 7),
    ),
  );
  assert.equal(language, "python");
  assert.deepEqual(cells.map(({ source, count }) => [source, count]), [[`# A\n![a](${image.src})`, undefined], ["a = 1\na", 7]]);
  const old = [
    { cell_type: "heading", level: 2, source: ["Old"] },
    { cell_type: "code", input: ["1+1"], prompt_number: 3, outputs: [{ output_type: "pyout", text: ["2"] }, { output_type: "display_data", png: PNG }] },
  ];
  assert.deepEqual(readNotebook(JSON.stringify({ nbformat: 3, worksheets: [{ cells: old }] })).cells, [
    { kind: "markdown", source: "## Old", outputs: [] },
    { kind: "code", source: "1+1", count: 3, outputs: [{ kind: "text", text: "2" }, image] },
  ]);
  for (const text of ["{not json", "[]", "{}", '{"cells": 3}']) assert.throws(() => readNotebook(text));
});

test("prints join, progress bars and colour codes collapse, errors keep their trace", () => {
  const stream = (name: string, text: string) => ({ output_type: "stream", name, text });
  assert.deepEqual(outputsOf(stream("stdout", "a\n"), stream("stdout", "b\n"), stream("stderr", "10%\r"), stream("stderr", "100%\n")), [
    { kind: "text", text: "a\nb" },
    { kind: "text", text: "100%" },
  ]);
  assert.equal(terminalText("\u001b[0;31mred\u001b[0m\r\nnext"), "red\nnext");
  const error = (traceback: string[]) => outputsOf({ output_type: "error", ename: "E", evalue: "bad", traceback });
  assert.deepEqual(error(["\u001b[31mline\u001b[0m", "E: bad"]), [{ kind: "text", text: "line\nE: bad", error: true }]);
  assert.deepEqual(error([]), [{ kind: "text", text: "E: bad", error: true }]);
});

test("a result shows its best form that needs no script", () => {
  const table = "<table><tr><td>1</td></tr></table>";
  for (const [data, expected] of [
    [{ "text/plain": "t", "image/png": `${PNG}\n` }, image],
    [{ "text/plain": "t", "text/html": table }, { kind: "html", html: table, text: "t" }],
    [{ "text/plain": "t", "text/html": "<div id=p></div><script>draw()</script>" }, { kind: "text", text: "t" }],
    [{ "text/plain": "t", "image/png": '"><script>' }, { kind: "text", text: "t" }],
  ] as const) assert.deepEqual(outputsOf(result(data)), [expected]);
  const [svg] = outputsOf(result({ "image/svg+xml": "<svg><script>x()</script></svg>" }));
  assert.match((svg as { src: string }).src, /^data:image\/svg\+xml;charset=utf-8,%3Csvg/);
});

test("saved HTML gets a policy before anything of its own, in a frame that runs no scripts", () => {
  const page = outputDocument("<b>x</b>", { dark: true, color: "red", border: "blue" });
  assert.ok(page.indexOf("Content-Security-Policy") < page.indexOf("<b>x</b>"));
  assert.match(page, /content="default-src 'none'; img-src data:/);
  const view = readSrc("components/file-viewer/notebook-view.tsx");
  assert.match(view, /sandbox="allow-same-origin"/);
  assert.doesNotMatch(view, /allow-scripts|dangerouslySetInnerHTML/);
});

test("the model reads the cells and their output, not the file's markup", () => {
  const text = notebook(code("df", [result({ "text/plain": "a\n1", "text/html": "<table></table>" }), result({ "image/png": PNG })], 2));
  assert.equal(notebookText(text), "Code cell [2]:\n```python\ndf\n```\n\nOutput:\na\n1\n[picture]");
  assert.equal(readableText("a.IPYNB", text), notebookText(text));
  assert.equal(readableText("a.ipynb", "{broken"), "{broken");
  assert.equal(readableText("a.json", text), text);
});
