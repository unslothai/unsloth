// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DefaultTreeAdapterMap } from "parse5";
import {
  compileErrorScript,
  escapeInlineScript,
  pageModule,
  usesTailwind,
} from "../artifacts/react-preview/build-html.ts";
import type { CompileResult, UnavailableReason } from "../artifacts/react-preview/compile-api";
import type { PreparedReactPreview } from "../artifacts/react-preview/react-preview";
import type { createRuntimeLoader } from "../artifacts/react-preview/runtime-loader.ts";
import { layOut } from "./drawing-layout.ts";
import { cssNeedsWhite, type LiveColorSet } from "./drawing-style.ts";
import { viewBoxOf } from "./drawing-svg.ts";
import { pageScript } from "./page-script.ts";

interface PageTools {
  runtime: ReturnType<typeof createRuntimeLoader>;
  compile: (source: string, lang: "tsx", signal?: AbortSignal) => Promise<CompileResult>;
  compileReact: (block: {
    source: string;
    lang: "jsx" | "tsx";
    title: string;
    signal?: AbortSignal;
  }) => Promise<PreparedReactPreview>;
  addressScripts?: boolean;
}

export interface PageBlock {
  source: string;
  lang: string;
  title: string;
}

export interface LivePageOptions {
  scheme: "light" | "dark";
  page: LiveColorSet;
  white: LiveColorSet;
  data: Record<string, string>;
  close: string;
  font?: PageFont;
  network: boolean;
  signal?: AbortSignal;
}

export interface PageFont {
  family: string;
  face: string;
  size?: number;
}

interface MissingLibrary {
  name: string;
  address: string;
}

export interface BuiltPage {
  html: string;
  light: boolean;
  missing: MissingLibrary[];
  added: number;
  lines: number;
}

export type NoPage = { reason: UnavailableReason };

type Node = DefaultTreeAdapterMap["node"];
type Element = DefaultTreeAdapterMap["element"];
type Specifiers = Record<string, string>;
type ImportMap = { imports: Specifiers; scopes: Record<string, Specifiers>; integrity: Specifiers };
type Library =
  | { kind: "shipped"; id: string }
  | { kind: "tailwind" }
  | { kind: "onlineOnly" }
  | { kind: "other"; name: string };

const TAILWIND = "@tailwindcss/browser";
const ONLINE_ONLY = ["@babel/standalone", "prop-types", "react-is"];
const ALIASES: Record<string, string> = {
  "three.js": "three",
  threejs: "three",
  "babel-standalone": "@babel/standalone",
  "tailwindcss-cdn": TAILWIND,
};
const ORBIT_CONTROLS = "three/addons/controls/OrbitControls.js";
const ADDRESS_RE = /^(?:https?:)?\/\//i;
const BEFORE_PACKAGE_RE =
  /^(?:[^/]+\/(?:npm|ajax\/libs|gh\/[^/]+)|(?:www\.)?(?:unpkg\.com|esm\.run|cdn\.skypack\.dev|esm\.sh(?:\/(?:v\d+|stable))?))\//;
const COMBINED_RE = /^((?:https?:)?\/\/[\w.-]*\bjsdelivr\.net\/)combine\/(.+)$/i;
const QUALIFIER_RE =
  /[.-](?:[vr]?\d+(?:\.\d+)*|production|development|profiling|prod|dev|min|slim|module|umd|esm|cjs|global|bundle|browser)(?=[.-]|$)/gi;

const packageName = (specifier: string) =>
  specifier
    .split("/")
    .slice(0, specifier.startsWith("@") ? 2 : 1)
    .join("/");
const withoutVersion = (part: string) => part.replace(/^(?:npm:|\*)+/, "").replace(/(?!^)@.*$/, "");
const fileName = (path: string) =>
  (path.split("/").pop() ?? "").replace(/\.(?:[cm]?js|[jt]sx?|css)$/i, "").replace(QUALIFIER_RE, "");

function urlOf(specifier: string): URL | null {
  try {
    return ADDRESS_RE.test(specifier) ? new URL(specifier, "https://cdn") : null;
  } catch {
    return null;
  }
}

function addressesIn(address: string): string[] {
  const [, server, files] = COMBINED_RE.exec(address) ?? [];
  return files ? files.split(",").map((file) => server + file) : [address];
}

function packageAt({ hostname, pathname }: URL, parts: readonly string[], isShipped: (part: string) => boolean): number {
  const marked = parts.findIndex((part) => /^(?:npm:|\*?@)|[^@]@/.test(part));
  if (marked >= 0) return marked;
  const [before] = BEFORE_PACKAGE_RE.exec(hostname + pathname) ?? [];
  if (before) return before.split("/").length - 2;
  const version = parts.map((part) => /^v?\d+\.\d+\.\d/.test(part)).lastIndexOf(true);
  if (version > 0) return version - 1;
  const shipped = parts.findIndex(isShipped);
  return shipped >= 0 ? shipped : parts.findIndex((_, i) => /^(?:npm|libs)$/.test(parts[i - 1] ?? ""));
}

export function libraryOf(specifier: string, available: readonly string[]): Library {
  const url = urlOf(specifier);
  if (url?.hostname === "cdn.tailwindcss.com") return { kind: "tailwind" };
  const parts = (url ? url.pathname : specifier).split("/").filter(Boolean);
  const ofThree = url !== null && /(?:^|\.)threejs\.org$/.test(url.hostname);
  if (ofThree) parts.unshift("three");
  const shipped = new Set([...available.map(packageName), TAILWIND, ...ONLINE_ONLY]);
  const known = (plain: string) => ALIASES[plain.toLowerCase()] ?? plain;
  const at = url && !ofThree ? packageAt(url, parts, (part) => shipped.has(known(withoutVersion(part)))) : 0;
  const part = parts[at] ?? "";
  const scoped = /^(?:npm:|\*)*@/.test(part) && at + 1 < parts.length;
  const plain = withoutVersion(scoped ? `${part}/${parts[at + 1]}` : part);
  const name = known(plain);
  if (!shipped.has(name)) {
    const file = url && fileName(url.pathname);
    const inFolder =
      url && /^\d/.test(parts[at + 1] ?? "") && !BEFORE_PACKAGE_RE.test(url.hostname + url.pathname) &&
      /^[^/]+\/(?:js\/)?[^/]+$/.test(parts.slice(at + 1).join("/")) && !/^(?:index|main)?$/i.test(file ?? "");
    return { kind: "other", name: (inFolder && file) || plain || file || url?.hostname || specifier };
  }
  if (name === TAILWIND) return { kind: "tailwind" };
  if (ONLINE_ONLY.includes(name)) return { kind: "onlineOnly" };
  const rest = parts.slice(at + (scoped ? 2 : 1));
  if (/^[vr]?\d[\w.-]*$/.test(rest[0] ?? "")) rest.shift();
  if (rest.at(-1) === "+esm") rest.pop();
  const path = rest.join("/");
  const file = fileName(path);
  if (name === "three" && file === "OrbitControls") return { kind: "shipped", id: ORBIT_CONTROLS };
  const sub = path.replace(/\.[cm]?js$/, "");
  const id = [`${name}/${sub}`, `${name}/${sub}.js`].find((entry) => available.includes(entry));
  if (id) return { kind: "shipped", id };
  if (path === "" || ["index", name].includes(file.toLowerCase())) return { kind: "shipped", id: name };
  return { kind: "other", name: /^(?:examples|addons)\//.test(path) ? file : `${name}/${sub}` };
}

const NAMED = String.raw`(?:[\w$]+|\{[^{}]*\}|\*\s*as\s+[\w$]+)`;
/** With only one way to read each comment, or a row of them would take ages. */
const LINE_COMMENT = String.raw`\/\/.*(?=[\r\n\u2028\u2029]|$)`;
const SPACE = String.raw`(?:\s|${LINE_COMMENT}|\/\*(?:[^*]|\*(?!\/))*\*\/)*`;
const TOKEN_RE = new RegExp(
  [
    String.raw`(${LINE_COMMENT}|\/\*[\s\S]*?(?:\*\/|$)|\s+)`,
    String.raw`import${SPACE}(?:${NAMED}(?:\s*,\s*${NAMED})?${SPACE}from${SPACE})?(["'])([^"'\n]+)\2`,
    String.raw`export\s*(?:\*(?:\s*as\s+[\w$]+)?|\{[^{}]*\})${SPACE}from${SPACE}(["'])([^"'\n]+)\4`,
    String.raw`(import${SPACE}\()(?:${SPACE}(["'\`])([^"'\`\n$]+)\7(?=${SPACE}[,)]))?`,
    String.raw`"(?:[^"\\\n]|\\[\s\S])*"|'(?:[^'\\\n]|\\[\s\S])*'`,
    String.raw`(\/(?:[^\\/[\n]|\\.|\[(?:[^\]\\\n]|\\.)*\])+\/[a-z]*)`,
    String.raw`\.?\s*[\w$]+|\\?[\s\S]`,
  ].join("|"),
  "g",
);
const VALUE_END_RE = /[\w$)\]}"'`]$/;
const KEYWORD_RE = /^(?:return|typeof|case|in|of|do|else|void|delete|throw|new|await|yield)$/;

export function findImports(code: string) {
  const names = new Set<string>();
  const calls: number[] = [];
  let computed = false;
  const interpolations: number[] = [];
  let depth = 0;
  let before = "";
  TOKEN_RE.lastIndex = 0;
  for (let token = TOKEN_RE.exec(code); token; token = TOKEN_RE.exec(code)) {
    const [text, space, , fixed, , passed, call, , called, pattern] = token;
    if (space) continue;
    if (text === "`" || (text === "}" && interpolations.at(-1) === depth)) {
      if (text === "}") interpolations.pop();
      before = "`";
      let i = TOKEN_RE.lastIndex;
      while (i < code.length) {
        const c = code[i++];
        if (c === "\\") i++;
        else if (c === "`") break;
        else if (c === "$" && code[i] === "{") {
          interpolations.push(depth);
          i++;
          before = "{";
          break;
        }
      }
      TOKEN_RE.lastIndex = i;
      continue;
    }
    if (text === "{") depth++;
    else if (text === "}") depth--;
    if (pattern && VALUE_END_RE.test(before) && !KEYWORD_RE.test(before)) {
      TOKEN_RE.lastIndex = token.index + 1;
      before = "/";
      continue;
    }
    const name = fixed ?? passed ?? called;
    if (name) names.add(name);
    if (call) {
      calls.push(token.index);
      computed ||= !called;
    }
    before = text;
  }
  return { names: [...names], calls, computed };
}

const FONT = 'system-ui,-apple-system,"Segoe UI",sans-serif';
const mix = (color: string, share: number, base = "transparent") => `color-mix(in srgb,${color} ${share}%,${base})`;
const words = (name: string) => mix(`var(--${name})`, 75, "var(--ink)");
const RING = "box-shadow:inset 0 0 0 1px var(--live-edge)";
const FIELDS = "input:not([type=checkbox],[type=radio],[type=range],[type=color],[type=image],[type=button],[type=submit],[type=reset])";
const BASE_STYLES = [
  `:root{--live-edge:${mix("var(--ink)", 14)};--live-fill:${mix("var(--ink)", 8, "var(--surface)")};` +
    "--bg:var(--surface);--background:var(--surface);--card:var(--surface);--border:var(--live-edge);" +
    "--text:var(--ink);--fg:var(--ink);--foreground:var(--ink);--primary:var(--accent)}",
  `body{box-sizing:border-box;margin:0 3px;color:var(--ink);accent-color:${mix("var(--accent)", 92, "#000")};` +
    `font:var(--live-size,15px)/1.6 var(--live-font,${FONT});-webkit-font-smoothing:antialiased;overflow-wrap:break-word}`,
  "body>svg,canvas{display:block;max-width:100%}canvas{border-radius:12px}",
  "svg:not([fill]){fill:currentColor}",
  "h1,h2,h3,h4,h5,h6{margin:1.2em 0 .5em;font-weight:600;line-height:1.3;letter-spacing:-.01em;text-wrap:balance}",
  "h1{font-size:1.35em}h2{font-size:1.15em}h3,h4,h5,h6{font-size:1em}",
  "p,ul,ol,table,figure{margin:.75em 0}p,li,figcaption{text-wrap:pretty}",
  "body>:first-child{margin-top:0}body>:last-child{margin-bottom:0}",
  `a{color:${words("accent")}}` +
    "small,figcaption,th,legend{color:var(--muted);font-size:.87em}",
  `button,${FIELDS},select,textarea{box-sizing:border-box;max-width:100%;min-height:40px;margin:0;border:0;` +
    "color:var(--ink);font:inherit}",
  `${FIELDS},select,textarea{padding:8px 12px;border-radius:10px;background:var(--surface);${RING}}`,
  "button{padding:8px 16px;border-radius:20px;background:var(--live-fill);font-weight:500;cursor:pointer;" +
    "transition:background-color .15s ease-out,box-shadow .15s ease-out,scale .15s ease-out}",
  `button:hover:enabled{background:${mix("var(--ink)", 14, "var(--surface)")}}button:active:enabled{scale:.96}`,
  "button[aria-pressed=true]{background:var(--ink);color:var(--surface)}",
  "button:disabled{cursor:default}button:disabled:not(.good,.bad){opacity:.5}",
  ":focus-visible{outline:2px solid var(--accent);outline-offset:2px}" +
    `:is(button,${FIELDS},select,textarea):focus-visible{outline-offset:-2px}`,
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
  ".recharts-text{fill:var(--muted)}.recharts-cartesian-grid line{stroke:var(--live-edge)}" +
    ".recharts-default-tooltip{border:0!important;border-radius:10px;background:var(--surface)!important;" +
    "box-shadow:0 0 0 1px var(--live-edge),0 4px 12px rgb(0 0 0/.12)}",
  "@media (prefers-reduced-motion:reduce){button{transition:none}}",
  "[hidden]:not([hidden=until-found]){display:revert-layer}",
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
  good: `.good{color:${words("good")}}${stated("good")}`,
  bad: `.bad{color:${words("bad")}}${stated("bad")}`,
};
const ANSWER_GAP =
  ":where(:not([style*=flex],[style*=grid],[class*=flex],[class*=grid],[class*=space-]))>" +
  "button:where(.choice)+:where(.choice){margin-top:8px}";
const OWN_ROWS_RE = /\.choice\s*[,{]|\bgap\s*:|\bfloat\s*:|\bdisplay\s*:\s*(?:inline-|flex|grid)/i;
const WHITE_PAGE = "body{margin:20px;background:#fff}";

const style = (css: string) => `<style>@layer unsloth{${css}}</style>`;
const script = (code: string) => `<script>${escapeInlineScript(code)}</script>`;

function styles(
  scheme: "light" | "dark",
  colors: LiveColorSet,
  { light, css, font }: { light: boolean; css: string; font?: PageFont },
): string {
  const names = Object.entries(colors).map(([name, value]) => `--${name}:${value}`);
  const classes = Object.entries(CLASSES).map(([name, rules]) =>
    new RegExp(`\\.${name}\\s*[,{]`).test(css) ? "" : rules,
  );
  const typeface = font ? `${font.face}:root{--live-font:${font.family};--live-size:${font.size ?? 15}px}` : "";
  return (
    style(typeface + BASE_STYLES + classes.join("") + (OWN_ROWS_RE.test(css) ? "" : ANSWER_GAP) + (light ? WHITE_PAGE : "")) +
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

const GLOBALS: Record<string, string> = {
  react: "React",
  "react-dom": "ReactDOM",
  recharts: "Recharts",
  motion: "Motion",
  "framer-motion": "Motion",
  "lucide-react": "LucideReact",
  three: "THREE",
};

const COLOR_ATTRIBUTES = { fill: "fill", stroke: "stroke", "stop-color": "stop-color", color: "color", bgcolor: "background" };
const KNOWN_NAME_RE = /var\(\s*--(?:bg|background|card|border|text|fg|foreground|primary)\s*,(?:[^()]|\([^()]*\))*\)/g;

const needsWhite = (css: string) =>
  cssNeedsWhite(css.replace(/\/\*[\s\S]*?(?:\*\/|$)/g, " ").replace(KNOWN_NAME_RE, " "));

const jsxSheets = (source: string): string =>
  Array.from(source.matchAll(/<style\b[^<>]*>([\s\S]*?)(?:<\/style>|$)/g), ([, body]) => body).join("\n");

function jsxNeedsWhite(source: string): boolean {
  const objects = Array.from(source.matchAll(/\bstyle\s*=\s*\{\{([\s\S]*?)(?:\}\}|$)/g), ([, body]) =>
    body.replace(/([a-z])([A-Z])/g, "$1-$2").replace(/,(?![^(]*\))/g, ";"),
  );
  return [...objects, jsxSheets(source)].some(needsWhite);
}

const LINE_RE = /\r\n|\r|\n/g;
const breaksIn = (text: string) => text.match(LINE_RE)?.length ?? 0;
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

function mergeImportMap(own: ImportMap, text: string): void {
  let map: Partial<ImportMap>;
  try {
    map = JSON.parse(text);
  } catch {
    return;
  }
  const merge = (target: Specifiers, entries?: Specifiers) => {
    for (const [name, url] of Object.entries(entries ?? {})) {
      if (typeof url === "string" && !Object.hasOwn(target, name)) target[name] = url;
    }
  };
  merge(own.imports, map?.imports);
  merge(own.integrity, map?.integrity);
  for (const [scope, entries] of Object.entries(map?.scopes ?? {})) {
    merge(own.scopes[scope] ??= Object.create(null), entries);
  }
}

function mapped(name: string, { imports }: ImportMap): string {
  if (typeof imports[name] === "string") return imports[name];
  const folder = Object.keys(imports)
    .filter((key) => key.endsWith("/") && name.startsWith(key))
    .sort((a, b) => b.length - a.length)[0];
  return folder ? imports[folder] + name.slice(folder.length) : name;
}

function withOurReact(address: string): string {
  if (!/^https:\/\/esm\.sh\//.test(address) || /[?&]external=/.test(address)) return address;
  return `${address}${address.includes("?") ? "&" : "?"}external=react,react-dom`;
}

const LABEL_RE = /<label\b[^>]*\stext\s*=/i;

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
            const viewBox = layOut(svg, viewBoxOf(svg), false);
            if (!viewBox) return picture;
            svg.setAttribute("viewBox", viewBox.join(" "));
            return svg.outerHTML;
          }),
    )
    .join("");
}

export function createPageBuilder({ runtime, compile, compileReact, addressScripts = false }: PageTools) {
  const { available } = runtime;
  const reactNames = available.filter((name) => /^react(?:-dom)?(?:\/|$)/.test(name));

  const loadLibraries = async (ids: readonly string[]): Promise<string> => {
    const { names } = runtime.resolve(ids);
    const files = ids.every((id) => packageName(id) === "three") ? names.filter((name) => name !== "react") : names;
    return (await Promise.all(files.map(runtime.load))).map(script).join("");
  };

  type Front = (light: boolean, css: string) => string;

  interface How {
    front: Front;
    network: boolean;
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
    const own: ImportMap = { imports: Object.create(null), scopes: Object.create(null), integrity: Object.create(null) };
    let tailwind = false;
    let light = false;
    let css = "";
    const imported = new Set<string>();
    let computed = false;
    const collect = (imports: ReturnType<typeof findImports>) => {
      for (const name of imports.names) imported.add(name);
      computed ||= imports.computed;
    };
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
        if (!/font/i.test(attribute(element, "href") ?? "")) light = true;
      }
      if (element.tagName !== "script") continue;
      const type = (attribute(element, "type") ?? "").trim().toLowerCase();
      const address = attribute(element, "src")?.trim();
      if (type === "importmap") {
        mergeImportMap(own, textOf(element));
        cut(element);
      } else if (address) {
        const libraries = addressesIn(address).map((each) => libraryOf(each, available));
        for (const library of libraries) {
          if (library.kind === "tailwind") tailwind = true;
          if (library.kind === "shipped") {
            const name = packageName(library.id);
            wanted.set(library.id, library.id);
            globals.add(GLOBALS[name]);
          }
          if (library.kind === "other" && ADDRESS_RE.test(address)) missing.push({ name: library.name, address });
        }
        if (libraries.every(({ kind }) => kind !== "other" && !(network && kind === "onlineOnly"))) cut(element);
      } else if (type === "text/babel" || type === "text/jsx") {
        translate.push(element);
        cut(element);
      } else if (/^$|^module$|(?:java|ecma)script$/.test(type)) {
        collect(findImports(textOf(element)));
        const counts = ["src", "async", "defer", "integrity"].some((name) => attribute(element, name) !== undefined);
        if (addressed && type !== "module" && !counts) plain.push(element);
      }
    }

    let end = "";
    if (translate.length > 0) {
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
      const imports = findImports(code);
      const { calls } = imports;
      for (const at of [...calls].reverse()) code = `${code.slice(0, at)}_load_${code.slice(at + "import".length)}`;
      const result = await compile(code, "tsx", signal);
      if (result.status === "unavailable") return { reason: result.reason };
      if (result.status === "error") {
        end = script(compileErrorScript(result.diagnostics));
      } else {
        for (const name of result.deps) imported.add(name);
        collect(imports);
        const load = calls.length > 0 ? "const _load_ = (id) => import(id);\n" : "";
        end = `<script type="module">${escapeInlineScript(pageModule(load + result.code, "page.tsx", result.deps))}</script>`;
      }
    }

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
    const external = network && others.length > 0;
    if (computed || external) {
      for (const [name, address] of Object.entries(own.imports)) {
        if (name.endsWith("/") || wanted.has(name)) continue;
        const library = [address, name].map((entry) => libraryOf(entry, available)).find(({ kind }) => kind === "shipped");
        if (library?.kind === "shipped") wanted.set(name, library.id);
      }
      if (external && [...wanted.values()].some((id) => packageName(id) !== "three")) {
        for (const name of reactNames) wanted.set(name, name);
        for (const name of others) {
          const address = withOurReact(mapped(name, own));
          if (address !== name) own.imports[name] = address;
        }
      }
    }

    let libraries = "";
    if (tailwind) {
      libraries += script("window.tailwind={}") + script(await runtime.load(runtime.tailwind));
    }
    if (wanted.size > 0) libraries += await loadLibraries([...new Set(wanted.values())]);
    if (wanted.size > 0 || Object.values(own).some((map) => Object.keys(map).length > 0)) {
      const settings = [Object.fromEntries(wanted), own, [...globals]].map((value) => JSON.stringify(value));
      libraries += script(`(${connectLibraries.toString()})(${settings.join(",").replace(/</g, "\\u003c")});`);
    }

    const doctype = page.childNodes.find((node) => node.nodeName === "#documentType")?.sourceCodeLocation;
    const at = doctype?.endOffset ?? 0;
    light ||= tailwind;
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
      return { reason: "failed" } satisfies NoPage;
    }
  };

  return {
    livePage: (block: PageBlock, { scheme, page, white, data, close, font, network, signal }: LivePageOptions) => {
      const front: Front = (light, css) =>
        styles(light ? "light" : scheme, light ? white : page, { light, css, font }) +
        script(pageScript({ data, close, network }));
      return build(block, { front, network, address: addressScripts, signal });
    },
    standalonePage: async (block: PageBlock, { white, signal }: Pick<LivePageOptions, "white" | "signal">) => {
      const front: Front = (_, css) => styles("light", white, { light: true, css }) + script("window.ask=()=>{}");
      const page = await build(block, { front, network: true, address: false, signal });
      // Downloads are UTF-8 even when the source declared a different encoding.
      if ("html" in page) page.html = "\uFEFF" + page.html;
      return page;
    },
  };
}
