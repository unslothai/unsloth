// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * The page a live block becomes. The built pages run here in a stand-in window: the model's modules
 * don't, but the import map they would use does, because Node can import its `data:` modules.
 */

import assert from "node:assert/strict";
import { test } from "node:test";
import { type DefaultTreeAdapterMap, parse } from "parse5";

import type { CompileResult } from "../src/features/chat/artifacts/react-preview/compile-api.ts";
import { createRuntimeLoader } from "../src/features/chat/artifacts/react-preview/runtime-loader.ts";
import {
  type BuiltPage,
  createPageBuilder,
  findImports,
  type LivePageOptions,
} from "../src/features/chat/live/build-page.ts";
import { cssNeedsWhite, type LiveColorSet } from "../src/features/chat/live/drawing-style.ts";
import { readDrawing } from "../src/features/chat/live/drawing-svg.ts";
import { pageWindow } from "./helpers/live-page-window.ts";

// Browsers know the colour words.
Object.assign(globalThis, { CSS: { supports: (_: string, word: string) => /^(?:red|white|tomato)$/.test(word) } });

/** Stand-ins for the shipped files. Each puts its exports where the real ones do. */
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

type Element = DefaultTreeAdapterMap["element"];
function scriptsOf(html: string): { type: string; code: string }[] {
  const found: { type: string; code: string }[] = [];
  const visit = (node: DefaultTreeAdapterMap["node"]) => {
    if (node.nodeName === "script") {
      const { attrs, childNodes } = node as Element;
      const type = attrs.find(({ name }) => name === "type")?.value ?? "";
      found.push({ type, code: childNodes.map((child) => ("value" in child ? child.value : "")).join("") });
    }
    if ("childNodes" in node) node.childNodes.forEach(visit);
  };
  visit(parse(html));
  return found;
}

/** Runs the page's plain scripts in order and gives what they left behind. */
function open({ html }: BuiltPage) {
  const page = pageWindow();
  for (const { type, code } of scriptsOf(html)) if (type === "") page.run(code);
  const map = page.appended.find(({ type }) => type === "importmap");
  const imports: Record<string, string> = map ? JSON.parse(map.textContent).imports : {};
  return {
    ...page,
    imports,
    load: (name: string): Promise<Record<string, unknown>> => {
      Object.assign(globalThis, { __unslothModules: page.run("globalThis.__unslothModules") });
      return import(imports[name]);
    },
  };
}
const importing = (names: string[]) =>
  `<script type="module">${names.map((name, i) => `import * as m${i} from "${name}";`).join("\n")}</script>`;

test("every shipped library, by name and by address, is one and the same module", async () => {
  const names: [names: string[], exported: string, value: unknown][] = [
    [
      ["react", "https://esm.sh/react@18.2.0?dev", "https://cdn.jsdelivr.net/npm/react@18/+esm", "//esm.run/react"],
      "version",
      "19",
    ],
    [["react", "https://unpkg.com/react@18/umd/react.production.min.js", "https://esm.sh/v135/react@18/es2022/react.mjs"], "version", "19"],
    [["lucide-react", "https://esm.sh/lucide-react@0.263.1"], "Map", "map"],
    [["lucide-react", "https://unpkg.com/lucide-react@latest/dist/umd/lucide-react.js"], "Infinity", "infinity"],
    [["recharts", "https://esm.sh/recharts@2.12?external=react", "https://unpkg.com/recharts@2/umd/Recharts.js"], "LineChart", "line"],
    [["motion", "https://cdn.jsdelivr.net/npm/motion@11.11.13/+esm"], "animate", "animate"],
    [["motion/react", "https://esm.sh/motion@12/react"], "motion", "motion"],
    [["framer-motion", "https://esm.sh/framer-motion@11"], "motion", "motion"],
    [
      [
        "three",
        "https://unpkg.com/three@0.160.0/build/three.module.js",
        "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js",
        "https://threejs.org/build/three.module.js",
        "https://cdn.skypack.dev/three@0.132.2",
      ],
      "REVISION",
      "187",
    ],
    [
      [
        "three/addons/controls/OrbitControls.js",
        "three/examples/jsm/controls/OrbitControls.js",
        "three/addons/controls/OrbitControls",
        "https://unpkg.com/three@0.160.0/examples/jsm/controls/OrbitControls.js",
        "https://threejs.org/examples/jsm/controls/OrbitControls.js",
      ],
      "OrbitControls",
      "orbit",
    ],
  ];
  for (const [spellings, exported, value] of names) {
    const built = await build(importing(spellings));
    assert.deepEqual(built.missing, []);
    const page = open(built);
    for (const name of spellings) assert.equal(page.imports[name], page.imports[spellings[0]], name);
    assert.equal((await page.load(spellings[0]))[exported], value, spellings[0]);
  }
});

test("react-dom has createRoot and the older render, and reports a crash while drawing", async () => {
  const page = open(await build(importing(["react-dom", "react-dom/client", "https://esm.sh/react-dom@18/client"])));
  assert.equal(page.imports["react-dom/client"], page.imports["https://esm.sh/react-dom@18/client"]);
  for (const name of ["react-dom", "react-dom/client"]) {
    const { createRoot, createPortal, render } = await page.load(name);
    assert.ok(createRoot && createPortal && render, name);
  }
  const box = page.run(`var box = {}, dom = __unslothModules["react-dom"], done = 0;
    dom.render("a", box, () => { done += 1; }); dom.render("b", box, () => { done += 1; }); box`);
  // One root for each place, as before React 18.
  assert.deepEqual([...box.shown], ["a", "b"]);
  assert.equal(page.run("done"), 2);
  assert.equal(page.run("dom.unmountComponentAtNode(box) + ' ' + dom.unmountComponentAtNode(box)"), "true false");
  page.run("dom.createRoot(box).render(0); box.hooks.onUncaughtError(new TypeError('no such thing'))");
  assert.equal(page.events("error")[0]?.message, "Uncaught TypeError: no such thing");
});

test("a script tag from a CDN becomes the same copy, with the name its file sets", async () => {
  const tags: [address: string, test: string][] = [
    ["https://unpkg.com/react@18/umd/react.development.js", "React.version === '19'"],
    ["https://cdnjs.cloudflare.com/ajax/libs/react/18.2.0/umd/react.production.min.js", "React.version === '19'"],
    ["https://unpkg.com/react-dom@18/umd/react-dom.production.min.js", "!!ReactDOM.createRoot && !!ReactDOM.render"],
    ["https://unpkg.com/recharts@2.12.7/umd/Recharts.min.js", "Recharts.LineChart === 'line'"],
    ["https://cdn.jsdelivr.net/npm/motion@latest/dist/motion.js", "Motion.animate + Motion.motion === 'animatemotion'"],
    ["https://unpkg.com/lucide-react@0.300.0/dist/umd/lucide-react.min.js", "LucideReact.Map === 'map'"],
    ["https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js", "THREE.REVISION === '187'"],
    ["https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js", "THREE.OrbitControls === 'orbit'"],
  ];
  for (const [address, check] of tags) {
    const built = await build(`<script crossorigin src="${address}"></script>`);
    assert.doesNotMatch(built.html, /<script[^>]* src=/, address);
    assert.equal(open(built).run(check), true, address);
  }
});

test("React stays out of a page that only uses three.js, and comes first in the others", async () => {
  const only = await build(importing(["three"]));
  assert.ok(only.html.includes(FILES.three));
  assert.ok(!only.html.includes(FILES.react));
  const charts = await build(importing(["recharts", "three"]));
  assert.ok(charts.html.indexOf(FILES.react) > 0);
  assert.ok(charts.html.indexOf(FILES.react) < charts.html.indexOf(FILES.recharts));
  assert.ok(!charts.html.includes(FILES.motion));
  assert.ok(!(await build("<p>Nothing</p>")).html.includes("__unslothModules"));
});

test("the page's own import map keeps what Studio has no copy of", async () => {
  const map = `<script type="importmap">{"imports": {
    "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
    "gfx": "https://unpkg.com/three@0.160.0/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/" }}</script>`;
  const own = await build(`${map}${importing(["three", "gfx", "three/addons/controls/OrbitControls.js"])}`);
  assert.equal(own.html.match(/"importmap"/g)?.length, 1);
  assert.deepEqual(own.missing, []);
  const page = open(own);
  assert.equal(page.imports.gfx, page.imports.three);
  assert.equal(page.imports["three/addons/"], "https://unpkg.com/three@0.160.0/examples/jsm/");
  assert.equal((await page.load("three/addons/controls/OrbitControls.js")).OrbitControls, "orbit");

  const loader = `${map}${importing(["three/addons/loaders/GLTFLoader.js"])}`;
  assert.deepEqual((await build(loader)).missing, [
    { name: "GLTFLoader", address: "https://unpkg.com/three@0.160.0/examples/jsm/loaders/GLTFLoader.js" },
  ]);
  // The loader itself imports "three", which has to be the page's one.
  const loaded = open(await build(loader, { network: true }));
  assert.match(loaded.imports.three, /^data:/);
});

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
  assert.deepEqual(Object.keys(open(built).imports).sort(), ["https://esm.sh/recharts", "lucide-react", "motion", "three"]);
  assert.deepEqual(built.missing, [{ name: "d3-shape", address: "https://esm.sh/d3-shape@3" }]);
  assert.ok(built.html.includes('<!-- <script src="https://unpkg.com/react@18/umd/react.production.min.js"></script> -->'));
});

test("libraries Studio has no copy of are named, and stay for a page that may load them", async () => {
  const addresses: [address: string, name: string][] = [
    ["https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js", "chart.js"],
    ["https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js", "Chart.js"],
    ["https://d3js.org/d3.v7.min.js", "d3"],
    ["https://cdn.plot.ly/plotly-2.32.0.min.js", "plotly"],
    ["https://unpkg.com/lucide@latest", "lucide"],
    ["https://esm.sh/@react-three/fiber@8", "@react-three/fiber"],
    ["https://code.jquery.com/jquery-3.7.1.min.js", "jquery"],
  ];
  for (const [address, name] of addresses) {
    const source = `<script src="${address}"></script><script src="${address}"></script>`;
    const offline = await build(source);
    assert.deepEqual(offline.missing, [{ name, address }]);
    assert.ok(offline.html.includes(source));
    assert.deepEqual((await build(source, { network: true })).missing, []);
  }
  for (const name of ["@babel/standalone/babel.min.js", "prop-types@15/prop-types.min.js", "react-is@18/umd/react-is.production.min.js"]) {
    const built = await build(`<script src="https://unpkg.com/${name}"></script>`);
    assert.deepEqual([built.missing, built.html.includes("unpkg.com")], [[], false], name);
  }
});

test("with network access a React library from esm.sh gets Studio's React", async () => {
  const confetti = "https://esm.sh/react-confetti@6";
  const source = importing(["react", confetti, "https://esm.sh/swr?dev", "https://cdn.skypack.dev/zustand"]);
  const { imports } = open(await build(source, { network: true }));
  assert.equal(imports[confetti], `${confetti}?external=react,react-dom`);
  assert.equal(imports["https://esm.sh/swr?dev"], "https://esm.sh/swr?dev&external=react,react-dom");
  assert.ok(!("https://cdn.skypack.dev/zustand" in imports));
  // It asks for these itself.
  assert.match(imports["react-dom"], /^data:/);
  assert.match(imports["react/jsx-runtime"], /^data:/);
  // Nothing to share in a page without React.
  assert.deepEqual(open(await build(importing([confetti]), { network: true })).imports, {});
  const mapped = `<script type="importmap">{"imports":{"react":"https://esm.sh/react@18","confetti":"${confetti}"}}</script>`;
  const named = open(await build(`${mapped}${importing(["confetti"])}`, { network: true }));
  assert.equal(named.imports.confetti, `${confetti}?external=react,react-dom`);
  assert.match(named.imports.react, /^data:/);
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

test("JSX in a page is translated on the page's own lines and runs last, as with Babel", async () => {
  const tools = builder({ status: "ok", code: "await use(_load_);", deps: ["react/jsx-runtime", "confetti"] });
  const built = await tools.livePage({ source: JSX_PAGE, lang: "html", title: "" }, OPTIONS);
  assert.ok("html" in built);
  const [compiled] = tools.sources;
  // The compiler takes no import(), and the ones in the page become the browser's own.
  const lineOf = (text: string, needle: string) => text.split("\n").findIndex((line) => line.includes(needle)) + 1;
  for (const needle of ["import confetti", "const App", "render(<App />)"]) {
    assert.equal(lineOf(compiled, needle), lineOf(JSX_PAGE, needle), needle);
  }
  assert.match(compiled, /^ {2}_load_\("three"\)\.then/m);
  assert.doesNotMatch(built.html, /text\/(?:babel|jsx)|babel\.min/);
  const last = scriptsOf(built.html).at(-1);
  assert.equal(last?.type, "module");
  assert.ok(built.html.endsWith(`${last?.code}</script>`));
  assert.match(last?.code ?? "", /^import \* as m0 from "react\/jsx-runtime";\nimport \* as m1 from "confetti";\n/);
  assert.match(last?.code ?? "", /const _load_ = \(id\) => import\(id\);\nawait use\(_load_\);/);
  assert.equal(built.light, false);
  assert.deepEqual(built.missing, [{ name: "confetti", address: "confetti" }]);
  const page = open(built);
  assert.deepEqual(Object.keys(page.imports).sort(), ["react", "react/jsx-runtime", "three"]);
  assert.equal(page.run("React.version"), "19");
});

test("a compile error is still a page, and without Node.js there is none", async () => {
  const diagnostics = [{ message: "Unexpected token", line: 7, column: 3 }];
  const failed = await build(JSX_PAGE, {}, { status: "error", diagnostics });
  assert.ok(failed.html.includes('<div id="root">'));
  assert.equal(open(failed).events("error")[0]?.message, "Compile error at line 7, column 3: Unexpected token");
  const source = { source: JSX_PAGE, lang: "html", title: "" };
  const none = builder({ status: "unavailable", reason: "node_missing" });
  assert.deepEqual(await none.livePage(source, OPTIONS), { reason: "node_missing" });
  assert.deepEqual(await builder().livePage({ ...source, source: "no node", lang: "tsx" }, OPTIONS), { reason: "node_missing" });
});

test("a library file that doesn't load is a reason too", async () => {
  const broken = createPageBuilder({
    runtime: { ...runtime, load: () => Promise.reject(new Error("404")) },
    compile: async () => ({ status: "ok", code: "", deps: [] }),
    compileReact: async () => ({ status: "unavailable", reason: "failed" }),
  });
  assert.deepEqual(await broken.livePage({ source: importing(["three"]), lang: "html", title: "" }, OPTIONS), { reason: "failed" });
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

test("for WebKit a page's scripts get an address, on the page's own lines", async () => {
  const source = `<!doctype html><p>
</p><script id="a" type="text/javascript">let word = "ü & \ud800";
  broken();</script>
<script type="importmap">
{}</script>
<script>second();</script><script type="module">third();</script>
<script defer>fourth();</script><script src="">fifth();</script>`;
  const { livePage, standalonePage } = builder(undefined, true);
  const built = await livePage({ source, lang: "html", title: "" }, OPTIONS);
  assert.ok("html" in built);
  const scripts = Array.from(built.html.matchAll(/<script src="data:text\/javascript;charset=utf-8,([^"]*)"([^>]*)>/g));
  assert.deepEqual(scripts.map(([, , rest]) => rest), [' id="a" type="text/javascript"', ""]);
  const lines = scripts.map(([, code]) => decodeURIComponent(code).split("\n"));
  const plain = await build(source);
  for (const [i, needle] of ["let word", "broken()", "second()"].entries()) {
    const code = lines[i === 2 ? 1 : 0];
    const line = code.findIndex((text) => text.includes(needle));
    const own = plain.html.split("\n").findIndex((text) => text.includes(needle));
    assert.equal(line, own, needle);
    assert.equal(code[line].indexOf(needle), plain.html.split("\n")[own].indexOf(needle), needle);
  }
  assert.ok(lines[0].join().includes("ü & \ufffd"));
  assert.equal(built.html.replaceAll(/ src="data:[^"]*"/g, ""), plain.html);
  const copy = await standalonePage({ source, lang: "html", title: "" }, OPTIONS);
  assert.ok("html" in copy && !copy.html.includes('src="data:'));
});

test("a page gets a doctype that lets it shrink, and nothing before it", async () => {
  for (const doctype of ["", '<!DOCTYPE html PUBLIC "-//W3C//DTD HTML 4.01 Transitional//EN">', "<!doctype html>"]) {
    const { html } = await build(`${doctype}<p>Hello</p>`);
    assert.equal(html.match(/<!doctype[^>]*>/gi)?.join(), "<!doctype html>");
    assert.ok(html.startsWith("<!doctype html>"));
  }
});

test("Tailwind is the shipped copy, and settings on it do no harm", async () => {
  const cdn = '<script src="https://cdn.tailwindcss.com"></script>';
  const page = open(await build(`${cdn}<script>tailwind.config = { theme: {} };</script>`));
  assert.equal(page.run("typeof styled + typeof tailwind.config"), "objectobject");
  const v4 = await build('<script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>');
  assert.ok(v4.html.includes(FILES.tailwind));
  assert.equal(v4.light, true);
  assert.ok(!(await build('<p class="flex">No</p>')).html.includes(FILES.tailwind));
});

test("a page stands on white only if its colours can't be read on a dark one", async () => {
  const jsx = (text: string) => `<script type="text/babel">${text}</script>`;
  const pages: [source: string, light: boolean][] = [
    ["<style>h1 { color: #222 }</style>", true],
    ["<style>h1 { color: hsl(220 30% 12%) } h2 { color: oklch(0.3 0.1 250) }</style>", true],
    ["<style>:root { --paper: #fafafa }</style>", true],
    ["<style>.note { background: white }</style>", true],
    ["<style>.note { background: #dcfce7; color: var(--good) }</style>", true],
    ['<svg><path stroke="#000" /></svg>', true],
    ['<table bgcolor="#ffffff">', true],
    [jsx("<b style={{ backgroundColor: '#fff', padding: 4 }}>a</b>"), true],
    ["<p>Plain</p>", false],
    // These can be read on both, or bring their own ground.
    ["<style>h1 { color: tomato }</style>", false],
    ["<style>.on { background: var(--good); color: #fff }</style>", false],
    ["<style>.note { background: #fff; color: #111 }</style>", false],
    ["<style>.note { background: rgba(255, 255, 255, .06) } .bar { background: #3b82f6 }</style>", false],
    ['<p style="background: rgb(1 2 3)">', false],
    // Studio knows these names, so what follows them isn't used.
    ["<style>body { background: var(--bg, #fff); color: var(--text, #111) }</style>", false],
    ['<style>h1 { color: var(--accent); background: none; border-radius: 8px }</style>', false],
    ["<style>.card { box-shadow: 0 1px 3px rgba(0, 0, 0, .2); filter: drop-shadow(0 0 2px #000) }</style>", false],
    ["<script>ctx.fillStyle = 'red'; el.style = 'color: #123456';</script>", false],
    [jsx("const palette = ['#ff0000'];"), false],
    ["<!-- <style>h1 { color: red }</style> -->", false],
  ];
  for (const [source, light] of pages) {
    const built = await build(source);
    assert.equal(built.light, light, source);
    assert.equal(built.html.includes("color-scheme:light;--ink:#111"), light, source);
    assert.equal(built.html.includes("color-scheme:dark;--ink:#eee"), !light, source);
  }
  // What a style sheet from elsewhere says is unknown.
  const sheet = '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5/dist/css/bootstrap.min.css">';
  assert.deepEqual([(await build(sheet)).light, (await build(sheet, { network: true })).light], [false, true]);
  const font = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">';
  assert.equal((await build(font, { network: true })).light, false);
});

test("a class of Studio's that a page styles itself is left to the page", async () => {
  const has = async (source: string) => {
    const { html } = await build(source);
    return [".card{", ".row{"].map((rule) => html.slice(0, html.indexOf("</style>")).includes(rule));
  };
  assert.deepEqual(await has('<div class="card row">'), [true, true]);
  assert.deepEqual(await has("<style>.card { padding: 0 } .row:hover { color: red }</style>"), [false, true]);
  assert.deepEqual(await has("<style>.quiz .row, p { gap: 0 }</style>"), [true, false]);
});

test("a page brings the chat's typeface, and a file for elsewhere doesn't", async () => {
  const font = { family: '"Chat Sans", serif', face: "@font-face{font-family:Chat Sans}" };
  const { html } = await build("<p>Hello</p>", { font });
  assert.ok(html.includes(`${font.face}:root{--live-font:${font.family}}`));
  const { standalonePage } = builder();
  const page = await standalonePage({ source: "<p>Hello</p>", lang: "html", title: "" }, { white: OPTIONS.white });
  assert.ok("html" in page && !page.html.includes("@font-face"));
});

test("long, unfinished or odd code doesn't hold up the app", async () => {
  const jsx = (source: string) => builder().livePage({ source, lang: "jsx", title: "" }, OPTIONS);
  // Without a parser, a drawing is only made ready for one.
  const cases: Record<string, () => unknown> = {
    "comments after import": () => findImports(`import${"/**/".repeat(30)}+`),
    "spaces after import": () => findImports(`import${" ".repeat(60_000)}+`),
    "open braces after import": () => findImports("import{".repeat(60_000)),
    "open comments": () => findImports("/*a".repeat(100_000)),
    "escaped quotes": () => findImports(`"${'\\"'.repeat(60_000)}`),
    "a long word in CSS": () => cssNeedsWhite("a".repeat(100_000)),
    "open addresses in CSS": () => cssNeedsWhite(`fill:${"url(".repeat(100_000)}`),
    "open tags in a drawing": () => readDrawing("<b ".repeat(60_000)),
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

test("WebRTC goes only without network access", async () => {
  assert.equal(open(await build("<p>")).run("typeof RTCPeerConnection"), "undefined");
  assert.equal(open(await build("<p>", { network: true })).run("typeof RTCPeerConnection"), "function");
});

test("the copy for a file has nothing of Studio in it but the colours and the libraries", async () => {
  const source = `<p style="color: var(--ink)">Hi</p>${importing(["three", "https://esm.sh/d3@7"])}`;
  const copy = await builder().standalonePage({ source, lang: "html", title: "" }, OPTIONS);
  assert.ok("html" in copy);
  assert.doesNotMatch(copy.html, /unsloth:live|localStorage/);
  assert.ok(copy.html.includes("--ink:#111"));
  const page = open(copy);
  assert.equal(page.run("ask('Why?')"), undefined);
  assert.match(page.imports.three, /^data:/);
});
