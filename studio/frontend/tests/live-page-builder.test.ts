// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import { createRuntimeLoader } from "../src/features/chat/artifacts/react-preview/runtime-loader.ts";
import { createPageBuilder, findImports, libraryOf, type LivePageOptions } from "../src/features/chat/live/build-page.ts";
import { cssNeedsWhite, type LiveColorSet } from "../src/features/chat/live/drawing-style.ts";
import { readDrawing } from "../src/features/chat/live/drawing-svg.ts";

Object.assign(globalThis, { CSS: { supports: () => false } });

const LIBRARIES = ["motion", "react", "recharts", "three"];
const code = (name: string) => `Object.assign(globalThis.__unslothModules ??= {}, { ${name}: {} });`;
const bytes = (text: string) => new TextEncoder().encode(text);
const runtime = createRuntimeLoader(
  {
    files: Object.fromEntries(LIBRARIES.map((name) => [name, { url: name, bytes: code(name).length, version: "1" }])),
    modules: Object.fromEntries(LIBRARIES.map((name) => [name, name])),
    tailwind: "tailwind",
  },
  async (url) => bytes(code(url)),
);
const colors = (value: string) =>
  Object.fromEntries(
    ["ink", "muted", "line", "surface", "accent", "good", "bad", "flow"].map((name) => [name, value]),
  ) as LiveColorSet;
const OPTIONS: LivePageOptions = { scheme: "dark", page: colors("#eee"), white: colors("#111"), data: {}, close: "Close", network: false };
const { livePage, standalonePage } = createPageBuilder({
  runtime,
  compile: async () => ({ status: "ok", code: "", deps: [] }),
  compileReact: async () => ({ status: "ready", html: "<!doctype html>\n<body></body>" }),
});

async function build(source: string, make = livePage) {
  const page = await make({ source, lang: "html", title: "" }, OPTIONS);
  assert.ok("html" in page, JSON.stringify(page));
  return page;
}

test("only real imports count, wherever they stand", async () => {
  const comment = '<!-- <script src="https://unpkg.com/motion@12/dist/motion.js"></script> -->';
  const built = await build(`${comment}
<script>
// import a from "https://esm.sh/motion";
const text = 'import c from "https://esm.sh/motion"', half = 4 / 2, quote = /["']/;
const later = (tools) => { tools.import("chart.js"); import("three").then(({ REVISION }) => REVISION); };
</script>
<script type="module">import {
  Line, // one of many
} from "https://esm.sh/recharts@2"; const pie = await import('https://esm.sh/d3-shape@3');</script>`);
  assert.deepEqual(LIBRARIES.map((name) => built.html.includes(code(name))), [false, true, true, true], "Recharts needs React");
  assert.deepEqual(built.missing, [{ name: "d3-shape", address: "https://esm.sh/d3-shape@3" }]);
  assert.ok(built.html.includes(comment));
});

test("line comments between import tokens do not hide bundled libraries", async () => {
  const built = await build(`<script type="module">
    import React from // "motion"
      "react";
    const scene = await import( // "recharts"
      "three");
  </script>`);
  assert.deepEqual(LIBRARIES.map((name) => built.html.includes(code(name))), [false, true, false, true]);
});

test("only the expressions in a template literal import libraries, at their original offsets", () => {
  const source = 'const page = `skip import("motion") ${ {label: `r${(await import("three")).REVISION}`} .label } ${import("react")}`';
  assert.deepEqual(findImports(source), {
    names: ["three", "react"],
    computed: false,
    calls: [source.indexOf('import("three")'), source.indexOf('import("react")')],
  });
});

test("a library is the package that its address names, not a part of the path", () => {
  const known = ["react", "react-dom/client", "three", "three/addons/controls/OrbitControls.js"];
  for (const [address, library] of Object.entries({
    "https://esm.sh/@xyflow/react@12": { kind: "other", name: "@xyflow/react" },
    "https://esm.sh/v135/htm/react?external=react": { kind: "other", name: "htm" },
    "https://cdnjs.cloudflare.com/ajax/libs/react-flow/11.0.0/react/index.js": { kind: "other", name: "react-flow" },
    "https://code.jquery.com/ui/1.13.2/jquery-ui.min.js": { kind: "other", name: "jquery-ui" },
    "https://esm.sh/stable/react-dom@18.2.0/client": { kind: "shipped", id: "react-dom/client" },
    "https://cdn.jsdelivr.net/gh/mrdoob/three.js/examples/js/controls/OrbitControls.js": { kind: "shipped", id: "three/addons/controls/OrbitControls.js" },
    "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/controls/OrbitControls.js/+esm": { kind: "shipped", id: "three/addons/controls/OrbitControls.js" },
    "https://cdn.jsdelivr.net/npm/react-dom@18/client/+esm": { kind: "shipped", id: "react-dom/client" },
    "https://cdn.jsdelivr.net/npm/three@0.170.0/+esm": { kind: "shipped", id: "three" },
    "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/controls/FlyControls.js/+esm": { kind: "other", name: "FlyControls" },
    "https://mirror.example.com/api/npm/npm-remote/react/18.2.0/umd/react.production.min.js": { kind: "shipped", id: "react" },
  })) {
    assert.deepEqual(libraryOf(address, known), library, address);
  }
});

test("separate import maps keep earlier names and combine shared scopes", async () => {
  const source = `<script type="importmap">{"imports":{"scene":"https://esm.sh/three"},"scopes":{"/app/":{"a":"/a.js"}}}</script>
<script type="importmap">{"imports":{"ui":"https://esm.sh/react","scene":"/wrong.js"},"scopes":{"/app/":{"b":"/b.js"}}}</script>
<script type="module">import "scene"; import "ui";</script>`;
  for (const make of [livePage, standalonePage]) {
    const { html } = await build(source, make);
    assert.ok(html.includes(code("three")) && html.includes(code("react")));
    assert.ok(html.includes("/a.js") && html.includes("/b.js") && !html.includes("/wrong.js"));
  }
});

test("computed imports use bundled import-map targets in chat and downloads", async () => {
  const map = '<script type="importmap">{"imports":{"scene":"https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js"}}</script>';
  assert.ok(!(await build(map)).html.includes(code("three")));
  assert.ok(!(await build(map + '<script>import("react")</script>')).html.includes(code("three")));
  for (const type of ["module", "text/babel"]) {
    const source = map + `<script type="${type}">const name = "scene"; import(${type === "module" ? "name" : '"sc" + "ene"'});</script>`;
    for (const make of [livePage, standalonePage]) {
      const { html } = await build(source, make);
      assert.ok(html.includes(code("three")) && html.includes('{"scene":"three"}'));
    }
  }
});

test("an error's line is the page's own after the added lines, also after a removed import map", async () => {
  const source = `<!doctype html>
<script type="importmap">
{ "imports": { "three": "https://unpkg.com/three@0.160.0/build/three.module.js" } }
</script>
<script type="module">
import "three";
  broken();
</script>`;
  const { html, added } = await build(source);
  const at = (text: string) => text.split("\n").indexOf("  broken();");
  assert.equal(at(html) - added, at(source));
});

test("long, unfinished or odd code doesn't hold up the app", async () => {
  const cases: Record<string, () => unknown> = {
    "spaces after import": () => findImports(`import${" ".repeat(60_000)}+`),
    "open braces after import": () => findImports("import{".repeat(60_000)),
    "open comments": () => findImports("/*a".repeat(100_000)),
    "open addresses in CSS": () => cssNeedsWhite(`fill:${"url(".repeat(100_000)}`),
    "open tags in a drawing": () => readDrawing("<b ".repeat(60_000)),
    "a long word in a style": () => build(`<style>${"a".repeat(100_000)}</style>`),
  };
  for (const [what, run] of Object.entries(cases)) {
    const start = performance.now();
    await run();
    assert.ok(performance.now() - start < 1000, what);
  }
});

test("an online or downloaded page keeps external scripts that Studio does not supply", async () => {
  for (const name of ["prop-types", "react-is", "@babel/standalone"]) {
    const src = "https://unpkg.com/" + name;
    const block = { source: '<script src="' + src + '"></script>', lang: "html", title: "" };
    for (const make of [livePage, standalonePage]) {
      const page = await make(block, { ...OPTIONS, network: true });
      assert.ok("html" in page && page.html.includes(src), name);
    }
    assert.ok(!(await build(block.source)).html.includes(src));
  }
});

test("a standalone page's UTF-8 bytes take precedence over the original encoding", async () => {
  const source = '<meta charset="windows-1252"><p>€15</p>';
  const { html } = await build(source, standalonePage);
  assert.deepEqual([...bytes(html).slice(0, 3)], [0xef, 0xbb, 0xbf]);
  assert.ok(html.includes("€15"));
});

test("the copy for a file has nothing of Studio in it but the colours and the libraries", async () => {
  const { html } = await build('<p style="color: var(--ink)">Hi</p><script type="module">import "three";</script>', standalonePage);
  assert.doesNotMatch(html, /unsloth:live|localStorage/);
  assert.ok(html.includes("--ink:#111") && html.includes(code("three")));
});
