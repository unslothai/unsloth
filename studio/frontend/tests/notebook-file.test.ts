// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { DOMParser as XmlDomParser } from "@xmldom/xmldom";

import { outputDocument, readNotebook } from "../src/components/file-viewer/notebook.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { readableText } = await import("../src/features/chat/readable-text.ts");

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
  assert.equal(readableText("a.ipynb", text), "Code cell [2]:\n```python\ndf\n```\n\nOutput:\na\n1\n[picture]");
  const long = "x".repeat(300_000);
  for (const cell_type of ["code", "raw"]) assert.ok(readableText("a.ipynb", notebook({ cell_type, source: `${long}END` })).includes(`${long}END`));
  assert.equal(readableText("a.ipynb", "{broken"), "{broken");
});

test("an output saved only as HTML reaches the model in words, its tables as rows", () => {
  const globals = globalThis as { DOMParser?: unknown };
  const original = globals.DOMParser;
  globals.DOMParser = class {
    parseFromString(html: string) {
      const body = new XmlDomParser().parseFromString(`<body>${html}</body>`, "text/html").documentElement;
      const querySelectorAll = (tags: string) =>
        tags.split(", ").flatMap((tag) =>
          Array.from(body.getElementsByTagName(tag), (element) =>
            Object.assign(element, { remove: () => element.parentNode!.removeChild(element) }),
          ),
        );
      return { body, querySelectorAll };
    }
  };
  const sent = (data: Record<string, unknown>) => readableText("a.ipynb", notebook(code([result(data)]))).split("Output:\n")[1];
  const name = "<IPython.core.display.HTML object>";
  const losses =
    "<style>td { color: red }</style><div><progress value='2' max='2'></progress> [2/2 00:41, Epoch 1/1]</div>" +
    "<table><thead><tr><th>Step</th><th>Training Loss</th></tr></thead><tbody><tr><td>1</td><td>1.822800</td></tr> <tr><td>2</td><td>0.054552</td></tr></tbody></table>";
  const rows = "[2/2 00:41, Epoch 1/1]\n\nStep\tTraining Loss\n\n1\t1.822800\n\n2\t0.054552";
  try {
    for (const plain of [name, "<pandas.io.formats.style.Styler at 0x7f5779156090>", "\n", undefined]) {
      assert.equal(sent({ "text/plain": plain, "text/html": losses }), rows, plain);
    }
    assert.equal(sent({ "text/plain": name, "text/html": "<pre>a  1\nb  2</pre>" }), "a  1\nb  2");
    assert.equal(sent({ "text/plain": "   loss\n0  0.5", "text/html": losses }), "   loss\n0  0.5");
    const player = '<audio controls><source src="data:audio/wav;base64,UklG">Your browser does not support the audio element.</audio>';
    assert.equal(sent({ "text/plain": "<IPython.lib.display.Audio object>", "text/html": player }), "<IPython.lib.display.Audio object>");
  } finally {
    globals.DOMParser = original;
  }
});
