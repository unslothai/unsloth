// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { notebookText, outputDocument, readNotebook, terminalText } from "../src/components/file-viewer/notebook.ts";
import { readableText } from "../src/features/chat/readable-text.ts";

const PNG = "iVBORw0KGgo=";
const code = (source: unknown, outputs: unknown[] = [], execution_count: number | null = 1) => ({
  cell_type: "code",
  source,
  outputs,
  execution_count,
});
const notebook = (...cells: unknown[]) => JSON.stringify({ nbformat: 4, metadata: { language_info: { name: "Python" } }, cells });
const outputsOf = (...outputs: unknown[]) => readNotebook(notebook(code("x", outputs))).cells[0]!.outputs;
const result = (data: Record<string, unknown>) => ({ output_type: "execute_result", data });

test("cells keep their order, text saved in pieces, and the number they ran as", () => {
  const { language, cells } = readNotebook(
    notebook({ cell_type: "markdown", source: ["# A\n", "b"] }, code(["a = 1\n", "a"], [], 7), code("later", [], null), { cell_type: "raw", source: "r" }),
  );
  assert.equal(language, "python");
  assert.deepEqual(
    cells.map(({ kind, source, count }) => [kind, source, count]),
    [["markdown", "# A\nb", undefined], ["code", "a = 1\na", 7], ["code", "later", undefined], ["raw", "r", undefined]],
  );
});

test("prints of one stream join, and a progress bar shows only its last state", () => {
  const stream = (name: string, text: unknown) => ({ output_type: "stream", name, text });
  assert.deepEqual(outputsOf(stream("stdout", "a\n"), stream("stdout", ["b\n"]), stream("stderr", "10%\r"), stream("stderr", "100%\n")), [
    { kind: "text", text: "a\nb" },
    { kind: "text", text: "100%" },
  ]);
  assert.equal(terminalText("\u001b[0;31mred\u001b[0m\r\nnext"), "red\nnext");
});

test("a result shows its picture first, then HTML, then text", () => {
  assert.deepEqual(outputsOf(result({ "text/plain": "<Figure>", "image/png": `${PNG}\n` })), [
    { kind: "image", src: `data:image/png;base64,${PNG}` },
  ]);
  assert.deepEqual(outputsOf(result({ "text/plain": "a", "text/html": "<table><tr><td>1</td></tr></table>" })), [
    { kind: "html", html: "<table><tr><td>1</td></tr></table>", text: "a" },
  ]);
  // Nothing runs, so a widget that is only a script would be an empty frame.
  assert.deepEqual(outputsOf(result({ "text/plain": "Figure()", "text/html": "<div id=p></div><script>draw()</script>" })), [
    { kind: "text", text: "Figure()" },
  ]);
  // Not base64: it must not end the picture's address and start markup of its own.
  assert.deepEqual(outputsOf(result({ "image/png": '"><script>', "text/plain": "t" })), [{ kind: "text", text: "t" }]);
});

test("an SVG is a picture, where its scripts cannot run", () => {
  const [output] = outputsOf(result({ "image/svg+xml": "<svg><script>x()</script></svg>" }));
  assert.equal(output!.kind, "image");
  assert.match((output as { src: string }).src, /^data:image\/svg\+xml;charset=utf-8,%3Csvg/);
});

test("an error keeps its trace without colour codes", () => {
  assert.deepEqual(outputsOf({ output_type: "error", ename: "E", evalue: "bad", traceback: ["\u001b[31mline\u001b[0m", "E: bad"] }), [
    { kind: "text", text: "line\nE: bad", error: true },
  ]);
  assert.deepEqual(outputsOf({ output_type: "error", ename: "E", evalue: "bad", traceback: [] }), [{ kind: "text", text: "E: bad", error: true }]);
});

test("version 3 files read the same", () => {
  const { cells } = readNotebook(
    JSON.stringify({
      nbformat: 3,
      worksheets: [
        {
          cells: [
            { cell_type: "heading", level: 2, source: ["Old"] },
            { cell_type: "code", input: ["1+1"], prompt_number: 3, outputs: [{ output_type: "pyout", text: ["2"] }, { output_type: "display_data", png: PNG }] },
          ],
        },
      ],
    }),
  );
  assert.deepEqual(cells, [
    { kind: "markdown", source: "## Old", outputs: [] },
    { kind: "code", source: "1+1", count: 3, outputs: [{ kind: "text", text: "2" }, { kind: "image", src: `data:image/png;base64,${PNG}` }] },
  ]);
});

test("a pasted picture comes from the cell that holds it", () => {
  const [cell] = readNotebook(
    notebook({ cell_type: "markdown", source: "![a](attachment:my%20pic.png) ![b](attachment:gone.png)", attachments: { "my pic.png": { "image/png": PNG } } }),
  ).cells;
  assert.equal(cell!.source, `![a](data:image/png;base64,${PNG}) ![b](attachment:gone.png)`);
});

test("what is not a notebook is refused", () => {
  for (const text of ["{not json", "[]", "{}", '{"cells": 3}']) assert.throws(() => readNotebook(text));
});

test("saved HTML gets a policy before anything of its own, in a frame that runs no scripts", () => {
  const page = outputDocument("<b>x</b>", { dark: true, color: "red", border: "blue" });
  assert.ok(page.indexOf("Content-Security-Policy") < page.indexOf("<b>x</b>"));
  assert.match(page, /content="default-src 'none'; img-src data:/);
  const view = readFileSync(new URL("../src/components/file-viewer/notebook-view.tsx", import.meta.url), "utf8");
  assert.match(view, /sandbox="allow-same-origin"/);
  assert.doesNotMatch(view, /allow-scripts|dangerouslySetInnerHTML/);
});

test("the model reads the cells and their output, never the file's own markup or picture data", () => {
  const text = notebook(
    { cell_type: "markdown", source: "Intro" },
    code("df", [result({ "text/plain": "a\n1", "text/html": "<table></table>" }), result({ "image/png": PNG })], 2),
  );
  assert.equal(notebookText(text), "Intro\n\nCode cell [2]:\n```python\ndf\n```\n\nOutput:\na\n1\n[picture]");
  assert.equal(readableText("a.IPYNB", text), notebookText(text));
  assert.equal(readableText("a.ipynb", "{broken"), "{broken");
  assert.equal(readableText("a.json", text), text);
});
