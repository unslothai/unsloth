// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The finished page of a live block: the model's code, with Studio's script, plain styles and the
// libraries it asks for in front of it. The model's JavaScript stays as written, only JSX is translated.

import type { DefaultTreeAdapterMap } from "parse5";
import {
  compileErrorScript,
  escapeInlineScript,
  pageModule,
  usesTailwind,
} from "../artifacts/react-preview/build-html.ts";
import type { CompileResult, UnavailableReason } from "../artifacts/react-preview/compile-api";
import type { PreparedReactPreview } from "../artifacts/react-preview/react-preview";
import type { RuntimeLoader } from "../artifacts/react-preview/runtime-loader.ts";
import { layOut } from "./drawing-layout.ts";
import { cssNeedsWhite, type LiveColorSet } from "./drawing-style.ts";
import { viewBoxOf } from "./drawing-svg.ts";
import { pageScript } from "./page-script.ts";

export interface PageTools {
  runtime: RuntimeLoader;
  /** For scripts written in JSX inside a page. */
  compile: (source: string, lang: "tsx", signal?: AbortSignal) => Promise<CompileResult>;
  /** For a whole jsx or tsx block. */
  compileReact: (block: {
    source: string;
    lang: "jsx" | "tsx";
    title: string;
    signal?: AbortSignal;
  }) => Promise<PreparedReactPreview>;
  /** In WebKit an error in a script without an address says only "Script error.". */
  addressScripts?: boolean;
}

export interface PageBlock {
  source: string;
  lang: string;
  title: string;
}

export interface LivePageOptions {
  scheme: "light" | "dark";
  /** The colours on Studio's page as it is now, and those for a white page. */
  page: LiveColorSet;
  white: LiveColorSet;
  data: Record<string, string>;
  /** The app's word for Close. */
  close: string;
  /** The chat's typeface, with its file if the page has to bring it. */
  font?: PageFont;
  network: boolean;
  signal?: AbortSignal;
}

export interface PageFont {
  family: string;
  face: string;
}

export interface MissingLibrary {
  name: string;
  /** As the page writes it. */
  address: string;
}

export interface BuiltPage {
  html: string;
  /** Its colours were chosen for a white page, so it stands on one. */
  light: boolean;
  /** Libraries Studio has no copy of, in a page that can't load them. */
  missing: MissingLibrary[];
  /** Lines in front of the model's code, and how many that code has. None if every line was translated. */
  added: number;
  lines: number;
}

export type NoPage = { reason: UnavailableReason };

type Node = DefaultTreeAdapterMap["node"];
type Element = DefaultTreeAdapterMap["element"];
type ImportMap = { imports: Record<string, string>; scopes?: unknown };
type Library =
  | { kind: "shipped"; id: string }
  | { kind: "tailwind" }
  | { kind: "needless" }
  | { kind: "other"; name: string };

/* ---- Which library a name or an address means ---- */

const TAILWIND = "@tailwindcss/browser";
/** Studio's copies bring what these are for. */
const NEEDLESS = ["@babel/standalone", "prop-types", "react-is"];
const ALIASES: Record<string, string> = {
  "three.js": "three",
  threejs: "three",
  "babel-standalone": "@babel/standalone",
  "tailwindcss-cdn": TAILWIND,
};
const ORBIT_CONTROLS = "three/addons/controls/OrbitControls.js";
const ADDRESS_RE = /^(?:https?:)?\/\//i;
const QUALIFIER_RE =
  /[.-](?:[vr]?\d+(?:\.\d+)*|production|development|profiling|prod|dev|min|slim|module|umd|esm|cjs|global|bundle|browser)(?=[.-]|$)/gi;

const packageName = (specifier: string) =>
  specifier
    .split("/")
    .slice(0, specifier.startsWith("@") ? 2 : 1)
    .join("/");
const withoutVersion = (part: string) => part.replace(/^(?:npm:|\*)+/, "").replace(/(?!^)@.*$/, "");
/** "umd/react.production.min.js" as "react". */
const fileName = (path: string) =>
  (path.split("/").pop() ?? "").replace(/\.(?:[cm]?js|[jt]sx?|css)$/i, "").replace(QUALIFIER_RE, "");

function urlOf(specifier: string): URL | null {
  try {
    return ADDRESS_RE.test(specifier) ? new URL(specifier, "https://cdn") : null;
  } catch {
    return null;
  }
}

/** The same library has another address at every CDN, but its name is always a part of the path. */
export function libraryOf(specifier: string, available: readonly string[]): Library {
  const url = urlOf(specifier);
  if (url?.hostname === "cdn.tailwindcss.com") return { kind: "tailwind" };
  const parts = (url ? url.pathname : specifier).split("/").filter(Boolean);
  if (url && /(?:^|\.)threejs\.org$/.test(url.hostname)) parts.unshift("three");
  const shipped = new Set([...available.map(packageName), TAILWIND, ...NEEDLESS]);
  for (const [i, part] of parts.entries()) {
    if (!url && i > 0) break;
    const scoped = /^(?:npm:|\*)*@/.test(part) && i + 1 < parts.length;
    const plain = withoutVersion(scoped ? `${part}/${parts[i + 1]}` : part);
    const name = ALIASES[plain.toLowerCase()] ?? plain;
    if (!shipped.has(name)) continue;
    if (name === TAILWIND) return { kind: "tailwind" };
    if (NEEDLESS.includes(name)) return { kind: "needless" };
    const rest = parts.slice(i + (scoped ? 2 : 1));
    if (/^[vr]?\d[\w.-]*$/.test(rest[0] ?? "")) rest.shift();
    const path = rest.join("/");
    const file = fileName(path);
    if (name === "three" && file === "OrbitControls") return { kind: "shipped", id: ORBIT_CONTROLS };
    const sub = path.replace(/\.[cm]?js$/, "");
    const id = [`${name}/${sub}`, `${name}/${sub}.js`].find((entry) => available.includes(entry));
    if (id) return { kind: "shipped", id };
    if (path === "" || ["+esm", "index", name].includes(file.toLowerCase())) return { kind: "shipped", id: name };
    return { kind: "other", name: /^(?:examples|addons)\//.test(path) ? file : `${name}/${sub}` };
  }
  if (!url) return { kind: "other", name: packageName(specifier) };
  // Not one of ours, so this is only for the reader: the package, or the file.
  const versioned = parts.findIndex((part) => /[^@]@/.test(part));
  const folder = parts.findIndex((part) => part === "npm" || part === "libs") + 1;
  const first = /^(?:www\.)?(?:unpkg\.com|esm\.sh|esm\.run|cdn\.skypack\.dev)$/.test(url.hostname) ? 0 : -1;
  const at = versioned >= 0 ? versioned : folder > 0 ? folder : first;
  const own = parts[at] && withoutVersion(parts[at]);
  if (own?.startsWith("@")) return { kind: "other", name: `${own}/${withoutVersion(parts[at + 1] ?? "")}` };
  if (own && parts[at - 1]?.startsWith("@")) return { kind: "other", name: `${parts[at - 1]}/${own}` };
  return { kind: "other", name: own || fileName(url.pathname) || url.hostname };
}

/* ---- What a script imports ---- */

const NAMED = String.raw`(?:[\w$]+|\{[^{}]*\}|\*\s*as\s+[\w$]+)`;
/** With only one way to read each comment, or a row of them would take ages. */
const SPACE = String.raw`(?:\s|\/\*(?:[^*]|\*(?!\/))*\*\/)*`;
const TOKEN_RE = new RegExp(
  [
    String.raw`(\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$)|\s+)`,
    String.raw`import${SPACE}(?:${NAMED}(?:\s*,\s*${NAMED})?${SPACE}from${SPACE})?(["'])([^"'\n]+)\2`,
    String.raw`export\s*(?:\*(?:\s*as\s+[\w$]+)?|\{[^{}]*\})${SPACE}from${SPACE}(["'])([^"'\n]+)\4`,
    String.raw`(import${SPACE}\()(?:${SPACE}(["'\`])([^"'\`\n$]+)\7)?`,
    String.raw`"(?:[^"\\\n]|\\[\s\S])*"|'(?:[^'\\\n]|\\[\s\S])*'|\`(?:[^\`\\]|\\[\s\S])*\``,
    String.raw`(\/(?:[^\\/[\n]|\\.|\[(?:[^\]\\\n]|\\.)*\])+\/[a-z]*)`,
    String.raw`\.?\s*[\w$]+|\\?[\s\S]`,
  ].join("|"),
  "g",
);
const VALUE_END_RE = /[\w$)\]}"'`]$/;
const KEYWORD_RE = /^(?:return|typeof|case|in|of|do|else|void|delete|throw|new|await|yield)$/;

/** Finds imports in JavaScript or JSX. What stands in a comment or a string isn't one. */
export function findImports(code: string): { names: string[]; calls: number[] } {
  const names = new Set<string>();
  const calls: number[] = [];
  let before = "";
  TOKEN_RE.lastIndex = 0;
  for (let token = TOKEN_RE.exec(code); token; token = TOKEN_RE.exec(code)) {
    const [text, space, , fixed, , passed, call, , called, pattern] = token;
    if (space) continue;
    if (pattern && VALUE_END_RE.test(before) && !KEYWORD_RE.test(before)) {
      // After a value this is a division.
      TOKEN_RE.lastIndex = token.index + 1;
      before = "/";
      continue;
    }
    const name = fixed ?? passed ?? called;
    if (name) names.add(name);
    if (call) calls.push(token.index);
    before = text;
  }
  return { names: [...names], calls };
}

/* ---- Text for the page ---- */

const FONT = 'system-ui,-apple-system,"Segoe UI",sans-serif';
const mix = (color: string, share: number, base = "transparent") => `color-mix(in srgb,${color} ${share}%,${base})`;
const RING = "box-shadow:inset 0 0 0 1px var(--live-edge)";
/** Text inputs, but not the ones that draw themselves. */
const FIELDS = "input:not([type=checkbox],[type=radio],[type=range],[type=color],[type=image],[type=button],[type=submit],[type=reset])";
const BASE_STYLES = [
  `:root{--live-edge:${mix("var(--ink)", 14)};--live-fill:${mix("var(--ink)", 8, "var(--surface)")};` +
    // Names that models use without setting them.
    "--bg:var(--surface);--background:var(--surface);--card:var(--surface);--border:var(--live-edge);" +
    "--text:var(--ink);--fg:var(--ink);--foreground:var(--ink);--primary:var(--accent)}",
  // The accent a little darker, or Chromium gives a slider a black track.
  `body{box-sizing:border-box;margin:0 3px;color:var(--ink);accent-color:${mix("var(--accent)", 92, "#000")};` +
    `font:15px/1.6 var(--live-font,${FONT});-webkit-font-smoothing:antialiased;overflow-wrap:break-word}`,
  "body>svg,canvas{display:block;max-width:100%}canvas{border-radius:12px}",
  // Without a fill, shapes and text are black.
  "svg:not([fill]){fill:currentColor}",
  "h1,h2,h3,h4,h5,h6{margin:1.2em 0 .5em;font-weight:600;line-height:1.3;letter-spacing:-.01em;text-wrap:balance}",
  "h1{font-size:1.35em}h2{font-size:1.15em}h3,h4,h5,h6{font-size:1em}",
  "p,ul,ol,table,figure{margin:.75em 0}p,li,figcaption{text-wrap:pretty}",
  "body>:first-child{margin-top:0}body>:last-child{margin-bottom:0}",
  "a{color:var(--accent)}small,figcaption,th,legend{color:var(--muted);font-size:.87em}",
  // Both colours, so a page with its own text colour doesn't make them unreadable.
  `button,${FIELDS},select,textarea{box-sizing:border-box;max-width:100%;min-height:40px;margin:0;border:0;` +
    "color:var(--ink);font:inherit}",
  `${FIELDS},select,textarea{padding:8px 12px;border-radius:10px;background:var(--surface);${RING}}`,
  "button{padding:8px 16px;border-radius:20px;background:var(--live-fill);font-weight:500;cursor:pointer;" +
    "transition:background-color .15s ease-out,box-shadow .15s ease-out,scale .15s ease-out}",
  `button:hover:enabled{background:${mix("var(--ink)", 14, "var(--surface)")}}button:active:enabled{scale:.96}`,
  "button[aria-pressed=true]{background:var(--ink);color:var(--surface)}",
  "button:disabled{cursor:default}button:disabled:not(.good,.bad){opacity:.5}",
  ":focus-visible{outline:2px solid var(--accent);outline-offset:2px}",
  // A label with its value on the right and the slider below.
  "input[type=range]{width:100%;height:24px;margin:0;cursor:pointer}output{font-weight:600}",
  "label:has(>output){display:grid;grid-template-columns:1fr auto;gap:2px 12px}label>output~input{grid-column:1/-1}",
  `progress{appearance:none;display:block;width:100%;height:6px;border:0;border-radius:3px;overflow:hidden;background:var(--live-fill)}`,
  "progress::-webkit-progress-bar{background:var(--live-fill)}" +
    "progress::-webkit-progress-value{border-radius:3px;background:var(--accent);transition:inline-size .3s ease-out}" +
    "progress::-moz-progress-bar{border-radius:3px;background:var(--accent)}",
  "table{border-collapse:collapse}table,output,time{font-variant-numeric:tabular-nums}th{font-weight:500}",
  "th,td{padding:8px 16px 8px 0;border-bottom:1px solid var(--live-edge);text-align:start}",
  "fieldset{margin:0;padding:0;border:0}hr{border:0;border-top:1px solid var(--live-edge)}",
  "code,kbd,pre,samp{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.9em}",
  "pre{overflow:auto;padding:12px 16px;border-radius:12px;background:var(--live-fill)}",
  // Recharts writes its greys on the elements.
  ".recharts-text{fill:var(--muted)}.recharts-cartesian-grid line{stroke:var(--live-edge)}" +
    ".recharts-default-tooltip{border:0!important;border-radius:10px;background:var(--surface)!important;" +
    "box-shadow:0 0 0 1px var(--live-edge),0 4px 12px rgb(0 0 0/.12)}",
  "@media (prefers-reduced-motion:reduce){button{transition:none}}",
].join("");
const stated = (name: string) =>
  `:is(button,.card).${name}{background:${mix(`var(--${name})`, 16, "var(--surface)")};color:var(--ink);` +
  `box-shadow:inset 0 0 0 1.5px var(--${name});opacity:1}`;
/** The classes that the guide names (live_replies_prompt.py). One that a page styles itself is all its own. */
const CLASSES: Record<string, string> = {
  card: `.card{box-sizing:border-box;padding:16px;border-radius:16px;background:${mix("var(--ink)", 4)};${RING}}` +
    ".card>:first-child{margin-top:0}.card>:last-child{margin-bottom:0}",
  row: ".row{display:flex;flex-wrap:wrap;align-items:center;gap:8px 12px;margin-block:12px}.row>*{margin-block:0}",
  cols:
    ".cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,150px),1fr));gap:12px;margin-block:12px}" +
    ".cols>*{margin-block:0}",
  stack: ".stack{display:grid;gap:8px;margin-block:12px}.stack>*{margin-block:0}",
  stat: ".stat b{display:block;font-size:1.6em;font-weight:600;line-height:1.25;letter-spacing:-.01em;font-variant-numeric:tabular-nums}",
  choice:
    `button.choice{display:flex;align-items:center;gap:12px;width:100%;padding:10px 16px;border-radius:12px;` +
    `background:${mix("var(--ink)", 4)};${RING};font-weight:400;text-align:start}`,
  primary:
    "button.primary{background:var(--ink);color:var(--surface)}" +
    `button.primary:hover:enabled{background:${mix("var(--ink)", 85, "var(--surface)")}}`,
  muted: ".muted{color:var(--muted)}",
  good: `.good{color:var(--good)}${stated("good")}`,
  bad: `.bad{color:var(--bad)}${stated("bad")}`,
};
/** On the body, so a page that paints its own still covers everything. */
const WHITE_PAGE = "body{margin:20px;background:#fff}";

const style = (css: string) => `<style>@layer unsloth{${css}}</style>`;
const script = (code: string) => `<script>${escapeInlineScript(code)}</script>`;

/** `css`: the page's own. The colours come last, right in front of Studio's script, which changes them with the theme. */
function styles(
  scheme: "light" | "dark",
  colors: LiveColorSet,
  { light, css, font }: { light: boolean; css: string; font?: PageFont },
): string {
  const names = Object.entries(colors).map(([name, value]) => `--${name}:${value}`);
  const classes = Object.entries(CLASSES).map(([name, rules]) =>
    new RegExp(`\\.${name}\\s*[,{]`).test(css) ? "" : rules,
  );
  const typeface = font ? `${font.face}:root{--live-font:${font.family}}` : "";
  return (
    style(typeface + BASE_STYLES + classes.join("") + (light ? WHITE_PAGE : "")) +
    style(`:root{color-scheme:${scheme};${names.join(";")}}`)
  );
}

/**
 * Runs in the page, after the libraries. Those are scripts that leave their exports in one object, so
 * the modules a page imports are written here, one for each library however it is named.
 */
function connectLibraries(names: Record<string, string>, own: ImportMap, globals: string[]) {
  // biome-ignore lint/suspicious/noExplicitAny: whatever the libraries export
  const reg = ((globalThis as any).__unslothModules ??= {}) as Record<string, any>;
  if (reg["react-dom"]) {
    const { createRoot: create, hydrateRoot: hydrate } = reg["react-dom/client"];
    // Otherwise WebKit reports a crash while drawing only as "Script error.".
    const hooks = {
      onUncaughtError: (error: unknown) => {
        const message = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
        window.dispatchEvent(new ErrorEvent("error", { error, message: `Uncaught ${message}` }));
      },
      onCaughtError: (error: unknown) => console.error(error),
    };
    const createRoot = (container: object, options?: object) => create(container, { ...hooks, ...options });
    const hydrateRoot = (container: object, content: unknown, options?: object) =>
      hydrate(container, content, { ...hooks, ...options });
    // React 19 has neither of these, and older pages use them.
    const roots = new WeakMap<object, { render: (content: unknown) => void; unmount: () => void }>();
    const render = (content: unknown, container: object, done?: () => void) => {
      const root = roots.get(container) ?? createRoot(container);
      roots.set(container, root);
      root.render(content);
      done?.();
    };
    const unmountComponentAtNode = (container: object) => {
      roots.get(container)?.unmount();
      return roots.delete(container);
    };
    const both = { ...reg["react-dom"], ...reg["react-dom/client"], createRoot, hydrateRoot, render, unmountComponentAtNode };
    both.default = both;
    reg["react-dom"] = both;
    reg["react-dom/client"] = both;
  }
  const entry = (id: string) => {
    const exported = Object.keys(reg[id]).filter((name) => name !== "default" && /^[A-Za-z_$][\w$]*$/.test(name));
    return `data:text/javascript,${encodeURIComponent(
      `const m=globalThis.__unslothModules[${JSON.stringify(id)}];export default m.default??m;${exported
        .map((name, i) => `const v${i}=m.${name};`)
        .join("")}export{${exported.map((name, i) => `v${i} as ${name}`).join(",")}}`,
    )}`;
  };
  const imports = { ...own.imports };
  for (const [name, id] of Object.entries(names)) imports[name] = entry(id);
  const map = document.createElement("script");
  map.type = "importmap";
  map.textContent = JSON.stringify({ ...own, imports });
  document.currentScript?.after(map);
  const objects: Record<string, () => unknown> = {
    React: () => reg.react.default ?? reg.react,
    ReactDOM: () => reg["react-dom"],
    Recharts: () => reg.recharts,
    Motion: () => ({ ...reg.motion, ...reg["motion/react"] }),
    LucideReact: () => reg["lucide-react"],
    THREE: () => ({ ...reg.three, ...reg["three/addons/controls/OrbitControls.js"] }),
  };
  for (const name of globals) (window as unknown as Record<string, unknown>)[name] = objects[name]();
}

/** The name a library has for scripts that aren't modules. */
const GLOBALS: Record<string, string> = {
  react: "React",
  "react-dom": "ReactDOM",
  recharts: "Recharts",
  motion: "Motion",
  "framer-motion": "Motion",
  "lucide-react": "LucideReact",
  three: "THREE",
};

/* ---- Colours that were chosen for a white page ---- */

const COLOR_ATTRIBUTES = { fill: "fill", stroke: "stroke", "stop-color": "stop-color", color: "color", bgcolor: "background" };
/** With what they stand for if the page doesn't set them. */
const KNOWN_NAME_RE = /var\(\s*--(?:bg|background|card|border|text|fg|foreground|primary)\s*,(?:[^()]|\([^()]*\))*\)/g;

const needsWhite = (css: string) =>
  cssNeedsWhite(css.replace(/\/\*[\s\S]*?(?:\*\/|$)/g, " ").replace(KNOWN_NAME_RE, " "));

/** In JSX a style sheet is a text. */
const jsxSheets = (source: string): string =>
  Array.from(source.matchAll(/<style\b[^<>]*>([\s\S]*?)(?:<\/style>|$)/g), ([, body]) => body).join("\n");

/** And a style an object. */
function jsxNeedsWhite(source: string): boolean {
  const objects = Array.from(source.matchAll(/\bstyle\s*=\s*\{\{([\s\S]*?)(?:\}\}|$)/g), ([, body]) =>
    body.replace(/([a-z])([A-Z])/g, "$1-$2").replace(/,(?![^(]*\))/g, ";"),
  );
  return [...objects, jsxSheets(source)].some(needsWhite);
}

/* ---- Reading a page ---- */

const LINE_RE = /\r\n|\r|\n/g;
const breaksIn = (text: string) => text.match(LINE_RE)?.length ?? 0;
/** The lines above a place, and the characters in front of it on its own. */
function placeOf(text: string, offset: number): { line: number; column: number } {
  const before = text.slice(0, offset);
  const start = Math.max(before.lastIndexOf("\n"), before.lastIndexOf("\r")) + 1;
  return { line: breaksIn(before), column: offset - start };
}
const attribute = (element: Element, name: string) => element.attrs.find((attr) => attr.name === name)?.value;
const textOf = (element: Element) =>
  element.childNodes.map((node) => ("value" in node ? node.value : "")).join("");

function elementsOf(root: Node): Element[] {
  const found: Element[] = [];
  const nodes: Node[] = [root];
  for (let node = nodes.pop(); node; node = nodes.pop()) {
    if ("tagName" in node) found.push(node);
    const children = "childNodes" in node ? node.childNodes : [];
    for (let i = children.length - 1; i >= 0; i -= 1) nodes.push(children[i]);
  }
  return found;
}

function readImportMap(text: string): ImportMap {
  try {
    const map = JSON.parse(text);
    return map && typeof map === "object" ? { ...map, imports: { ...map.imports } } : { imports: {} };
  } catch {
    return { imports: {} };
  }
}

/** Where an import map points a name. The longest folder wins, as in browsers. */
function mapped(name: string, { imports }: ImportMap): string {
  if (typeof imports[name] === "string") return imports[name];
  const folder = Object.keys(imports)
    .filter((key) => key.endsWith("/") && name.startsWith(key))
    .sort((a, b) => b.length - a.length)[0];
  return folder ? imports[folder] + name.slice(folder.length) : name;
}

/** Otherwise the library brings a second React, and its hooks fail. */
function withOurReact(address: string): string {
  if (!/^https:\/\/esm\.sh\//.test(address) || /[?&]external=/.test(address)) return address;
  return `${address}${address.includes("?") ? "&" : "?"}external=react,react-dom`;
}

const LABEL_RE = /<label\b[^>]*\stext\s*=/i;

/** Names the parts of a picture as in a drawing. Pictures that a script writes stay as they are. */
function placeLabels(source: string): string {
  if (!LABEL_RE.test(source) || typeof DOMParser === "undefined") return source;
  return source
    .split(/(<script\b[\s\S]*?<\/script>)/i)
    .map((part, i) =>
      i % 2
        ? part
        : part.replace(/<svg\b[\s\S]*?<\/svg>/gi, (picture) => {
            const svg = LABEL_RE.test(picture) && new DOMParser().parseFromString(picture, "text/html").getElementsByTagName("svg")[0];
            if (!svg) return picture;
            svg.setAttribute("viewBox", layOut(svg, viewBoxOf(svg), false).join(" "));
            return svg.outerHTML;
          }),
    )
    .join("");
}

export function createPageBuilder({ runtime, compile, compileReact, addressScripts = false }: PageTools) {
  const { available } = runtime;
  const reactNames = available.filter((name) => /^react(?:-dom)?(?:\/|$)/.test(name));

  /** The library files in load order. All but three.js need React in front of them. */
  const loadLibraries = async (ids: readonly string[]): Promise<string> => {
    const { names } = runtime.resolve(ids);
    const files = ids.every((id) => packageName(id) === "three") ? names.filter((name) => name !== "react") : names;
    return (await Promise.all(files.map(runtime.load))).map(script).join("");
  };

  /** What goes before the model's code, once it is known whether it needs white and what its own CSS is. */
  type Front = (light: boolean, css: string) => string;

  interface How {
    front: Front;
    network: boolean;
    /** Give the model's scripts an address. */
    address: boolean;
    signal?: AbortSignal;
  }

  const buildHtml = async (
    source: string,
    { front, network, address: addressed, signal }: How,
  ): Promise<BuiltPage | NoPage> => {
    const { parse } = await import("parse5");
    const page = parse(source, { sourceCodeLocationInfo: true });
    const elements = elementsOf(page);
    const cuts: { startOffset: number; endOffset: number }[] = [];
    const cut = (element: Element) => {
      if (element.sourceCodeLocation) cuts.push(element.sourceCodeLocation);
    };
    const wanted = new Map<string, string>();
    const globals = new Set<string>();
    const missing: MissingLibrary[] = [];
    let own: ImportMap = { imports: {} };
    let tailwind = false;
    let light = false;
    let css = "";
    const imported = new Set<string>();
    const translate: Element[] = [];
    const plain: Element[] = [];

    for (const element of elements) {
      if (needsWhite(attribute(element, "style") ?? "")) light = true;
      for (const [name, property] of Object.entries(COLOR_ATTRIBUTES)) {
        if (needsWhite(`${property}:${attribute(element, name) ?? ""}`)) light = true;
      }
      if (element.tagName === "style") {
        css += `${textOf(element)}\n`;
        if (needsWhite(textOf(element))) light = true;
        if (attribute(element, "type") === "text/tailwindcss") tailwind = true;
      }
      if (network && element.tagName === "link" && /\bstylesheet\b/i.test(attribute(element, "rel") ?? "")) {
        // What it says is unknown, but only one for a font names no colour.
        if (!/font/i.test(attribute(element, "href") ?? "")) light = true;
      }
      if (element.tagName !== "script") continue;
      const type = (attribute(element, "type") ?? "").trim().toLowerCase();
      const address = attribute(element, "src")?.trim();
      if (type === "importmap") {
        own = readImportMap(textOf(element));
        cut(element);
      } else if (address) {
        const library = libraryOf(address, available);
        if (library.kind === "tailwind") tailwind = true;
        if (library.kind === "shipped") {
          const name = packageName(library.id);
          wanted.set(library.id, library.id);
          globals.add(GLOBALS[name]);
        }
        if (library.kind !== "other") cut(element);
        else if (ADDRESS_RE.test(address)) missing.push({ name: library.name, address });
      } else if (type === "text/babel" || type === "text/jsx") {
        translate.push(element);
        cut(element);
      } else if (/^$|^module$|(?:java|ecma)script$/.test(type)) {
        for (const name of findImports(textOf(element)).names) imported.add(name);
        // With an address, the others would start to count.
        const counts = ["src", "async", "defer", "integrity"].some((name) => attribute(element, name) !== undefined);
        if (addressed && type !== "module" && !counts) plain.push(element);
      }
    }

    let end = "";
    if (translate.length > 0) {
      // On the page's own lines, so a compile error names the right one.
      let code = "";
      for (const element of translate) {
        const location = element.sourceCodeLocation;
        const start = location?.startTag?.endOffset ?? 0;
        const place = placeOf(source, start);
        const line = Math.max(0, place.line - breaksIn(code));
        code += "\n".repeat(line) + (line > 0 || code === "" ? " ".repeat(place.column) : "");
        code += `${source.slice(start, location?.endTag?.startOffset ?? location?.endOffset ?? start)};`;
      }
      light ||= jsxNeedsWhite(code);
      css += jsxSheets(code);
      // The compiler takes no import(), so for it the browser's own goes by another name.
      const { calls } = findImports(code);
      for (const at of [...calls].reverse()) code = `${code.slice(0, at)}_load_${code.slice(at + "import".length)}`;
      // JSX is a part of TSX, and some of these scripts have types.
      const result = await compile(code, "tsx", signal);
      if (result.status === "unavailable") return { reason: result.reason };
      if (result.status === "error") {
        end = script(compileErrorScript(result.diagnostics));
      } else {
        for (const name of result.deps) imported.add(name);
        for (const name of findImports(translate.map(textOf).join(";\n")).names) imported.add(name);
        const load = calls.length > 0 ? "const _load_ = (id) => import(id);\n" : "";
        end = `<script type="module">${escapeInlineScript(pageModule(load + result.code, "page.tsx", result.deps))}</script>`;
      }
    }

    // Names in the map for what the page loads itself, and those it asks us for.
    const others: string[] = [];
    for (const name of imported) {
      const address = mapped(name, own);
      if (/^(?:\.{0,2}\/(?!\/)|data:|blob:)/.test(address) && libraryOf(name, available).kind !== "shipped") continue;
      const [direct, library] = [libraryOf(name, available), libraryOf(address, available)];
      const found = library.kind === "shipped" ? library : direct;
      if (found.kind === "shipped") {
        wanted.set(name, found.id);
        continue;
      }
      others.push(name);
      missing.push({ name: library.kind === "other" ? library.name : packageName(name), address });
    }
    if (network && others.length > 0) {
      // What the page loads may import these by the names the page's map gives them.
      for (const [name, address] of Object.entries(own.imports)) {
        const library = [address, name].map((entry) => libraryOf(entry, available)).find(({ kind }) => kind === "shipped");
        if (library?.kind === "shipped" && !name.endsWith("/")) wanted.set(name, library.id);
      }
      if ([...wanted.values()].some((id) => packageName(id) !== "three")) {
        for (const name of reactNames) wanted.set(name, name);
        for (const name of others) {
          const address = withOurReact(mapped(name, own));
          if (address !== name) own.imports[name] = address;
        }
      }
    }

    let libraries = "";
    if (tailwind) {
      // Pages set colours on it. They aren't applied, but the script goes on.
      libraries += script("window.tailwind={}") + script(await runtime.load(runtime.tailwind));
    }
    if (wanted.size > 0) libraries += await loadLibraries([...new Set(wanted.values())]);
    if (wanted.size > 0 || Object.keys(own.imports).length > 0) {
      const settings = [Object.fromEntries(wanted), own, [...globals]].map((value) => JSON.stringify(value));
      libraries += script(`(${connectLibraries.toString()})(${settings.join(",").replace(/</g, "\\u003c")});`);
    }

    // Without a doctype, or with a very old one, the height could never shrink.
    const doctype = page.childNodes.find((node) => node.nodeName === "#documentType")?.sourceCodeLocation;
    const at = doctype?.endOffset ?? 0;
    light ||= tailwind;
    // Lines and columns after it stay the page's own.
    const inFront = `${front(light, css)}${libraries}\n${" ".repeat(placeOf(source, at).column)}`;
    const added = breaksIn(inFront) - breaksIn(source.slice(doctype?.startOffset ?? 0, at));

    const edits = cuts.map(({ startOffset, endOffset }) => {
      const lines = source.slice(startOffset, endOffset).match(LINE_RE) ?? [];
      return { startOffset, endOffset, text: lines.join("") };
    });
    for (const element of plain) {
      const tag = element.sourceCodeLocation?.startTag;
      if (!tag) continue;
      const { line, column } = placeOf(source, tag.endOffset);
      // On the page's own lines too, and without halves of a character, which have no address.
      const code = "\n".repeat(added + line) + " ".repeat(column) + textOf(element).replace(/\p{Cs}/gu, "\ufffd");
      const offset = tag.startOffset + "<script".length;
      const text = ` src="data:text/javascript;charset=utf-8,${encodeURIComponent(code)}"`;
      edits.push({ startOffset: offset, endOffset: offset, text });
    }

    let html = `${source.slice(0, doctype?.startOffset ?? 0)}<!doctype html>${inFront}`;
    let from = at;
    for (const { startOffset, endOffset, text } of edits.sort((a, b) => a.startOffset - b.startOffset)) {
      html += source.slice(from, startOffset) + text;
      from = endOffset;
    }
    return {
      html: html + source.slice(from) + end,
      light,
      missing: network ? [] : missing.filter(({ name }, i) => missing.findIndex((other) => other.name === name) === i),
      added,
      lines: breaksIn(source) + 1,
    };
  };

  const buildReact = async (
    { source, title }: PageBlock,
    lang: "jsx" | "tsx",
    { front, signal }: How,
  ): Promise<BuiltPage | NoPage> => {
    const prepared = await compileReact({ source, lang, title, signal });
    if (prepared.status === "unavailable") return { reason: prepared.reason };
    const light = usesTailwind(source) || jsxNeedsWhite(source);
    const html = prepared.html.replace(/^<!doctype html>/i, (doctype) => doctype + front(light, jsxSheets(source)));
    return { html, light, missing: [], added: 0, lines: 0 };
  };

  const build = async (block: PageBlock, how: How) => {
    try {
      const page =
        block.lang === "jsx" || block.lang === "tsx"
          ? await buildReact(block, block.lang, how)
          : await buildHtml(placeLabels(block.source), how);
      how.signal?.throwIfAborted();
      return page;
    } catch (error) {
      if (how.signal?.aborted) throw error;
      // A library file that didn't load, or a compiler that failed.
      return { reason: "failed" } satisfies NoPage;
    }
  };

  return {
    /** For the frame in a reply. */
    livePage: (block: PageBlock, { scheme, page, white, data, close, font, network, signal }: LivePageOptions) => {
      const front: Front = (light, css) =>
        styles(light ? "light" : scheme, light ? white : page, { light, css, font }) +
        script(pageScript({ data, close, network }));
      return build(block, { front, network, address: addressScripts, signal });
    },
    /** For the side panel and for a file: light, with nothing of Studio in it. */
    standalonePage: (block: PageBlock, { white, signal }: Pick<LivePageOptions, "white" | "signal">) => {
      const front: Front = (_, css) => styles("light", white, { light: true, css }) + script("window.ask=()=>{}");
      return build(block, { front, network: true, address: false, signal });
    },
  };
}
