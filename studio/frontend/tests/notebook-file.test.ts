// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { notebookText, outputDocument, readNotebook } from "../src/components/file-viewer/notebook.ts";
import { readableText } from "../src/features/chat/readable-text.ts";
import { readSrc } from "./helpers/kit.ts";

const PNG = "iVBORw0KGgo=";
const image = { kind: "image", src: `data:image/png;base64,${PNG}` };
const code = (outputs: unknown[]) => ({ cell_type: "code", source: ["df"], outputs, execution_count: 2 });
const notebook = (...cells: unknown[]) => JSON.stringify({ nbformat: 4, metadata: {}, cells });
const outputsOf = (...outputs: unknown[]) => readNotebook(notebook(code(outputs))).cells[0]!.outputs;
const result = (data: Record<string, unknown>) => ({ output_type: "execute_result", data });

test("pasted pictures stay out of the text, and version 3 reads too", () => {
  const cell = { cell_type: "markdown", source: ['![a](attachment:a%20b.png) <img src="attachment:a b.png">'], attachments: { "a b.png": { "image/png": PNG } } };
  const { source, pictures } = readNotebook(notebook(cell)).cells[0]!;
  assert.equal(source, '![a](/notebook-picture/a%20b.png) <img src="/notebook-picture/a%20b.png">');
  assert.deepEqual(pictures, { "/notebook-picture/a%20b.png": image.src});
  const [inline] = readNotebook(notebook({ cell_type: "markdown", source: `![a](data:image/png;base64,${PNG}) after` })).cells;
  assert.deepEqual([inline!.source, inline!.pictures], ["![a](/notebook-picture/inline-1) after", { "/notebook-picture/inline-1": `data:image/png;base64,${PNG}` }]);
  const old = { cell_type: "code", input: ["1+1"], outputs: [{ output_type: "pyout", text: ["2"] }, { output_type: "display_data", png: PNG }] };
  assert.deepEqual(readNotebook(JSON.stringify({ nbformat: 3, worksheets: [{ cells: [old] }] })).cells[0]!.outputs, [{ kind: "text", text: "2" }, image]);
});

test("progress bars and colours collapse, and a result shows its best form that needs no script", () => {
  const stream = (text: string) => ({ output_type: "stream", name: "stdout", text });
  assert.deepEqual(outputsOf(stream("10%\r"), stream("\u001b[31m100%\u001b[0m\n")), [{ kind: "text", text: "100%" }]);
  const table = "<table></table>";
  for (const [data, expected] of [
    [{ "text/plain": "t", "image/png": PNG }, image],
    [{ "text/plain": "t", "text/html": table }, { kind: "html", html: table, text: "t" }],
    [{ "text/plain": "t", "text/html": "<div></div><script>draw()</script>" }, { kind: "text", text: "t" }],
    [{ "text/plain": "t", "image/png": '"><script>' }, { kind: "text", text: "t" }],
  ] as const) assert.deepEqual(outputsOf(result(data)), [expected]);
});

test("saved HTML gets a policy before anything of its own, in a frame that runs no scripts", () => {
  assert.match(outputDocument("<b>x</b>", { dark: true, color: "red", border: "blue" }), /content="default-src 'none'; img-src data:[\s\S]*<b>x<\/b>/);
  assert.match(readSrc("components/file-viewer/notebook-view.tsx"), /sandbox="allow-same-origin"/);
});

test("the model reads the cells and their output, not the file's markup", () => {
  const text = notebook(code([result({ "text/plain": "a\n1", "text/html": "<table></table>" }), result({ "image/png": PNG })]));
  assert.equal(notebookText(text), "Code cell [2]:\n```python\ndf\n```\n\nOutput:\na\n1\n[picture]");
  const long = "x".repeat(300_000);
  for (const cell_type of ["code", "raw"]) assert.ok(notebookText(notebook({ cell_type, source: `${long}END` })).includes(`${long}END`));
  assert.equal(readableText("a.ipynb", "{broken"), "{broken");
});
