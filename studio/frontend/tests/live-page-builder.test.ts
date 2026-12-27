// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import type { CompileResult } from "../src/features/chat/artifacts/react-preview/compile-api.ts";
import { createRuntimeLoader } from "../src/features/chat/artifacts/react-preview/runtime-loader.ts";
import {
  createPageBuilder,
  findImports,
  libraryOf,
  type LivePageOptions,
} from "../src/features/chat/live/build-page.ts";
import { cssNeedsWhite, type LiveColorSet } from "../src/features/chat/live/drawing-style.ts";
import { readDrawing } from "../src/features/chat/live/drawing-svg.ts";
import { liveTitle } from "../src/features/chat/live/live-text.ts";

Object.assign(globalThis, { CSS: { supports: (_: string, word: string) => /^(?:red|white|tomato)$/.test(word) } });

const register = (modules: string) => `Object.assign(globalThis.__unslothModules ??= {}, {${modules}});`;
const FILES: Record<string, string> = {
  react: `{ const react = { version: "19", useState: () => 0 }; const dom = { createPortal: () => 0 };
    const client = { hydrateRoot: () => 0, createRoot: (box, hooks) => ({
      render: (content) => { box.shown = [...(box.shown ?? []), content]; box.hooks = hooks; },
      unmount: () => { box.shown = []; } }) };
    ${register(`react: { default: react, ...react }, "react-dom": { default: dom, ...dom },
      "react-dom/client": { default: client, ...client }, "react/jsx-runtime": { jsx: () => 0, Fragment: 0 }`)} }`,
  "lucide-react": register(`"lucide-react": { Map: "map", Infinity: "infinity", "not-a-name": 0 }`),
  recharts: register(`recharts: { LineChart: "line" }`),
  motion: register(`motion: { animate: "animate" }, "motion/react": { motion: "motion" }, "framer-motion": { motion: "motion" }`),
  three: register(`three: { REVISION: "187" }, "three/addons/controls/OrbitControls.js": { OrbitControls: "orbit" },
    "three/examples/jsm/controls/OrbitControls.js": { OrbitControls: "orbit" }`),
  tailwind: "globalThis.styled = tailwind;",
};
const bytes = (text: string) => new TextEncoder().encode(text);
const runtime = createRuntimeLoader(
  {
    files: Object.fromEntries(
      Object.entries(FILES).map(([name, code]) => [name, { url: name, bytes: bytes(code).length, version: "1" }]),
    ),
    modules: {
      react: "react",
      "react/jsx-runtime": "react",
      "react-dom": "react",
      "react-dom/client": "react",
      "lucide-react": "lucide-react",
      recharts: "recharts",
      motion: "motion",
      "motion/react": "motion",
      "framer-motion": "motion",
      three: "three",
      "three/addons/controls/OrbitControls.js": "three",
      "three/examples/jsm/controls/OrbitControls.js": "three",
    },
    tailwind: "tailwind",
  },
  async (url) => bytes(FILES[url]),
);

const colors = (value: string) =>
  Object.fromEntries(
    ["ink", "muted", "line", "surface", "accent", "good", "bad", "flow"].map((name) => [name, value]),
  ) as LiveColorSet;
const OPTIONS: LivePageOptions = {
  scheme: "dark",
  page: colors("#eee"),
  white: colors("#111"),
  data: {},
  close: "Close",
  network: false,
};

function builder(compiled: CompileResult = { status: "ok", code: "/*compiled*/", deps: [] }, addressScripts?: boolean) {
  const sources: string[] = [];
  const { livePage, standalonePage } = createPageBuilder({
    runtime,
    addressScripts,
    compile: async (source) => {
      sources.push(source);
      return compiled;
    },
    compileReact: async ({ source }) =>
      source === "no node"
        ? { status: "unavailable", reason: "node_missing" }
        : { status: "ready", html: "<!doctype html>\n<body></body>" },
  });
  return { livePage, standalonePage, sources };
}

async function build(source: string, options: Partial<LivePageOptions> = {}, compiled?: CompileResult) {
  const page = await builder(compiled).livePage({ source, lang: "html", title: "" }, { ...OPTIONS, ...options });
  assert.ok("html" in page, JSON.stringify(page));
  return page;
}

const importing = (names: string[]) =>
  `<script type="module">${names.map((name, i) => `import * as m${i} from "${name}";`).join("\n")}</script>`;

test("only real imports count, wherever they stand", async () => {
  const source = `<!-- <script src="https://unpkg.com/react@18/umd/react.production.min.js"></script> -->
<script>
// import a from "https://esm.sh/recharts";
/* import b from "https://esm.sh/motion"; */
const text = 'import c from "https://esm.sh/lucide-react"', half = 4 / 2, quote = /["']/;
const later = (tools) => { tools.import("chart.js"); import("three").then(({ REVISION }) => REVISION); };
</script>
<script type="module">import {
  Camera, // one of many
  Map as Place
} from "lucide-react"; export * from "https://esm.sh/recharts"; import "motion"; const all = \`\${await import("d3")}\`;
const pie = await import('https://esm.sh/d3-shape@3');</script>`;
  const built = await build(source);
  for (const name of ["recharts", "lucide-react", "motion", "three"]) assert.ok(built.html.includes(FILES[name]), name);
  assert.ok(!built.html.includes(FILES.tailwind));
  assert.deepEqual(built.missing, [{ name: "d3-shape", address: "https://esm.sh/d3-shape@3" }]);
  assert.ok(built.html.includes('<!-- <script src="https://unpkg.com/react@18/umd/react.production.min.js"></script> -->'));
});

test("a library is the package that its address names, not a part of the path", () => {
  const known = ["react", "react-dom", "react-dom/client", "three", "three/addons/controls/OrbitControls.js"];
  const other = {
    "https://esm.sh/@xyflow/react@12": "@xyflow/react",
    "https://esm.sh/v135/htm/react?external=react": "htm",
    "https://cdn.jsdelivr.net/npm/@headlessui/react": "@headlessui/react",
    "https://cdn.jsdelivr.net/gh/user/kit/three/index.js": "kit",
    "https://cdnjs.cloudflare.com/ajax/libs/react-flow/11.0.0/react/index.js": "react-flow",
    "https://ga.jspm.io/npm:htm@3.1.1/react/index.module.js": "htm",
    "https://mirror.example.com/vendor/htm/3.1.1/react/index.js": "htm",
    "https://aframe.io/releases/1.4.2/aframe.min.js": "aframe",
    "https://code.jquery.com/ui/1.13.2/jquery-ui.min.js": "jquery-ui",
    "https://cdn.anychart.com/releases/8.11.0/js/anychart-base.min.js": "anychart-base",
  };
  for (const [address, name] of Object.entries(other)) {
    assert.deepEqual(libraryOf(address, known), { kind: "other", name }, address);
  }
  const shipped = {
    "https://esm.sh/stable/react-dom@18.2.0/client": "react-dom/client",
    "https://cdn.jsdelivr.net/gh/mrdoob/three.js/examples/js/controls/OrbitControls.js": "three/addons/controls/OrbitControls.js",
    "https://cdnjs.cloudflare.com/ajax/libs/react/18.2.0/umd/react.production.min.js": "react",
    "https://threejs.org/build/three.module.js": "three",
    "https://mirror.example.com/api/npm/npm-remote/react/18.2.0/umd/react.production.min.js": "react",
    "https://mirror.example.com/libs/vendor/react/umd/react.production.min.js": "react",
  };
  for (const [address, id] of Object.entries(shipped)) {
    assert.deepEqual(libraryOf(address, known), { kind: "shipped", id }, address);
  }
});

test("each library of a combined address counts", async () => {
  const script = (files: string) => `<script src="https://cdn.jsdelivr.net/combine/${files}"></script>`;
  const all = await build(script("npm/react@18/umd/react.production.min.js,npm/three@0.160"));
  for (const name of ["react", "three"]) assert.ok(all.html.includes(FILES[name]), name);
  assert.doesNotMatch(all.html, /combine/);
  const some = await build(script("npm/three@0.160,npm/d3@7"));
  assert.ok(some.html.includes(FILES.three));
  assert.deepEqual(some.missing, [{ name: "d3", address: "https://cdn.jsdelivr.net/combine/npm/three@0.160,npm/d3@7" }]);
});

const JSX_PAGE = `<!doctype html>
<html><head><script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
<script src="https://unpkg.com/react@18/umd/react.production.min.js"></script></head>
<body><div id="root"></div>
<script type="text/babel">
  import confetti from "confetti";
  const App = () => <b style={{ boxShadow: "0 0 4px #000" }}>Hi</b>;
  import("three").then(show);
</script>
<p>After</p>
<script type="text/jsx">render(<App />)</script>
</body></html>`;

test("a compile error is still a page, and without Node.js there is none", async () => {
  const diagnostics = [{ message: "Unexpected token", line: 7, column: 3 }];
  const failed = await build(JSX_PAGE, {}, { status: "error", diagnostics });
  assert.ok(failed.html.includes('<div id="root">'));
  assert.ok(failed.html.includes("Compile error at line 7, column 3: Unexpected token"));
  const source = { source: JSX_PAGE, lang: "html", title: "" };
  const none = builder({ status: "unavailable", reason: "node_missing" });
  assert.deepEqual(await none.livePage(source, OPTIONS), { reason: "node_missing" });
  assert.deepEqual(await builder().livePage({ ...source, source: "no node", lang: "tsx" }, OPTIONS), { reason: "node_missing" });
});

test("an error's line is the page's own after the added lines, also after a removed import map", async () => {
  const source = `<!doctype html>
<script type="importmap">
{ "imports": {
  "three": "https://unpkg.com/three@0.160.0/build/three.module.js" } }
</script>
<script type="module">
import "three";
  broken();
</script>`;
  const { html, added, lines } = await build(source);
  const at = (text: string) => text.split("\n").findIndex((line) => line.includes("broken()"));
  assert.equal(at(html) - added, at(source));
  assert.equal(html.split("\n")[at(html)], source.split("\n")[at(source)]);
  assert.equal(lines, 9);
  assert.equal((await build(source.replaceAll("\n", "\r\n"))).added, added);
});

test("long, unfinished or odd code doesn't hold up the app", async () => {
  const jsx = (source: string) => builder().livePage({ source, lang: "jsx", title: "" }, OPTIONS);
  const cases: Record<string, () => unknown> = {
    "comments after import": () => findImports(`import${"/**/".repeat(30)}+`),
    "spaces after import": () => findImports(`import${" ".repeat(60_000)}+`),
    "open braces after import": () => findImports("import{".repeat(60_000)),
    "open comments": () => findImports("/*a".repeat(100_000)),
    "escaped quotes": () => findImports(`"${'\\"'.repeat(60_000)}`),
    "a long word in CSS": () => cssNeedsWhite("a".repeat(100_000)),
    "open addresses in CSS": () => cssNeedsWhite(`fill:${"url(".repeat(100_000)}`),
    "open tags in a drawing": () => readDrawing("<b ".repeat(60_000)),
    "open titles": () => liveTitle({ kind: "page", lang: "html", source: "<title ".repeat(60_000) }, { drawing: "Drawing", page: "Page" }),
    "a long word in a style": () => build(`<style>${"a".repeat(100_000)}</style>`),
    "open styles in JSX": () => jsx(`${"style={{".repeat(60_000)}${"<style>".repeat(60_000)}`),
  };
  for (const [what, run] of Object.entries(cases)) {
    const start = performance.now();
    await run();
    const ms = performance.now() - start;
    assert.ok(ms < 1000, `${what}: ${Math.round(ms)} ms`);
  }
  const many = await build("<b></b>".repeat(150_000));
  assert.ok(many.html.length > 1_000_000);
});

test("answers right below each other get a gap, unless the page's own sheet lays them out", async () => {
  const answers = '<button class="choice">Mars</button>\n<button class="choice">Venus</button>';
  const gap = ">button:where(.choice)+:where(.choice){margin-top:8px}";
  const row = '<div style="display:flex;gap:8px"><button>Next</button></div>';
  for (const source of [answers, `<div>${answers}</div>${row}`]) assert.ok((await build(source)).html.includes(gap), source);
  for (const css of [".cols{display:grid}", ".choice{margin:4px}", "#list{gap:8px}", "#list button{float:left}"]) {
    assert.ok(!(await build(`<style>${css}</style><div class="cols" id="list">${answers}</div>`)).html.includes(gap), css);
  }
});

test("the copy for a file has nothing of Studio in it but the colours and the libraries", async () => {
  const source = `<p style="color: var(--ink)">Hi</p>${importing(["three", "https://esm.sh/d3@7"])}`;
  const copy = await builder().standalonePage({ source, lang: "html", title: "" }, OPTIONS);
  assert.ok("html" in copy);
  assert.doesNotMatch(copy.html, /unsloth:live|localStorage/);
  assert.ok(copy.html.includes("--ink:#111"));
  assert.ok(copy.html.includes(FILES.three));
});
