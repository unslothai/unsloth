// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";

import { type Rolldown, build } from "vite";
import {
  asciiOnly,
  cutIntoParts,
  joinStartFiles,
  runOrder,
  startParts,
} from "../vite-plugin-start-files.ts";

type Info = { isEntry?: boolean; importedIds: string[]; code?: string };

function graph(modules: Record<string, Info>) {
  return {
    getModuleIds: () => Object.keys(modules),
    getModuleInfo: (id: string) => modules[id] ?? null,
  };
}

const CHAT = "/app/src/features/chat/chat-page.tsx";

const START = {
  "/app/index.html": { isEntry: true, importedIds: ["/app/main.ts"] },
  "/app/main.ts": { importedIds: ["/app/auth.ts"] },
  "/app/auth.ts": { importedIds: ["/app/main.ts"] },
  [CHAT]: { importedIds: ["/app/auth.ts", "/app/thread.ts"] },
  "/app/thread.ts": { importedIds: [] },
  "/app/hub.ts": { importedIds: ["/app/thread.ts", "/app/hub-card.ts"] },
  "/app/hub-card.ts": { importedIds: [] },
};

test("a start is what the entry and the Chat page import, cycles included", () => {
  const { entry, chat } = startParts(graph(START));
  assert.deepEqual(
    [...entry.keys()],
    ["/app/auth.ts", "/app/main.ts", "/app/index.html"],
  );
  assert.deepEqual([...chat.keys()].sort(), [
    "/app/auth.ts",
    "/app/main.ts",
    "/app/thread.ts",
  ]);
  assert.deepEqual([...new Set([...entry.values(), ...chat.values()])], [0]);
});

test(
  "a Windows module id still names the Chat page",
  {
    skip: process.platform !== "win32",
  },
  () => {
    const { chat } = startParts(
      graph({
        "C:\\app\\index.html": { isEntry: true, importedIds: [] },
        "C:\\app\\src\\features\\chat\\chat-page.tsx": {
          importedIds: ["t.ts"],
        },
      }),
    );
    assert.deepEqual([...chat.keys()], ["t.ts"]);
  },
);

test("two pages in one build stay apart", () => {
  const { entry, chat } = startParts(
    graph({
      ...START,
      "/app/smoke.html": { isEntry: true, importedIds: ["/app/thread.ts"] },
    }),
  );
  assert.equal(entry.size + chat.size, 0);
});

test("modules run after what they import, in the order it is written", () => {
  const order = runOrder(
    graph({
      main: { importedIds: ["b", "a", "shared"] },
      a: { importedIds: ["shared"] },
      b: { importedIds: ["shared", "deep"] },
      shared: { importedIds: [] },
      deep: { importedIds: [] },
    }),
    "main",
  );
  assert.deepEqual(order, ["shared", "deep", "b", "a", "main"]);
});

test("a module with many imports is read once", () => {
  const names = Array.from({ length: 50 }, (_, index) => `icon${index}`);
  const icons = graph({ index: { importedIds: names } });
  let reads = 0;
  const order = runOrder(
    {
      ...icons,
      getModuleInfo: (id) => {
        reads += id === "index" ? 1 : 0;
        return icons.getModuleInfo(id);
      },
    },
    "index",
  );
  assert.deepEqual(order, [...names, "index"]);
  assert.equal(reads, 1);
});

test("the parts are even, run in order and never split a cycle", () => {
  const code = "x".repeat(100);
  const modules: Record<string, Info> = {};
  const names = Array.from({ length: 12 }, (_, index) => `m${index}`);
  for (const [index, name] of names.entries()) {
    modules[name] = { importedIds: names.slice(0, index), code };
  }
  assert.deepEqual(
    [...cutIntoParts(graph(modules), names, 100).values()],
    [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
  );
  // m1 also imports m7, so m1 to m7 are one cycle.
  modules.m1.importedIds = ["m0", "m7"];
  const parts = cutIntoParts(graph(modules), names, 100);
  assert.equal(
    new Set(names.slice(1, 8).map((name) => parts.get(name))).size,
    1,
  );
  assert.ok((parts.get("m11") as number) > (parts.get("m7") as number));
  // Too little code for a second file.
  assert.deepEqual(
    [...new Set(cutIntoParts(graph(modules), names, 2000).values())],
    [0],
  );
});

const APP: Record<string, string> = {
  "index.html":
    '<!doctype html><html><head></head><body><script type="module" src="/src/main.ts"></script></body></html>',
  "src/main.ts": `import { log } from "./log";
import { icon } from "./icon";
import { sign } from "./auth";
log("main", icon, sign);
void import("./features/chat/chat-page");
if (location.hash) void import("./hub");`,
  "src/log.ts":
    "export const log = (...of: unknown[]) => { (globalThis as Record<string, unknown>).seen = of; };",
  "src/icon.ts": 'export const icon = "icon-module \u2192 \u{1f9a5}";',
  // The cycle breaker of the app: import() of a module the start already carries.
  "src/auth.ts": `export const sign = "auth-module";
export const again = () => import("./icon");`,
  "src/features/chat/chat-page.tsx": `import { log } from "../../log";
import { thread } from "../../thread";
import { shared } from "../../shared";
log("chat-page-module", thread, shared);`,
  "src/thread.ts": `import "./thread.css";
export const thread = "thread-module";`,
  "src/thread.css": ".thread { color: red; }",
  "src/shared.ts":
    'import { icon } from "./icon"; export const shared = `shared-module ${icon}`;',
  "src/hub.ts": `import { log } from "./log";
import { shared } from "./shared";
import { card } from "./hub-card";
log("hub-module", shared, card);`,
  "src/hub-card.ts": 'export const card = "hub-card-module \u2192";',
};

async function buildApp(smallest?: number) {
  const root = realpathSync(mkdtempSync(join(tmpdir(), "start-files-")));
  try {
    for (const [name, text] of Object.entries(APP)) {
      mkdirSync(dirname(join(root, name)), { recursive: true });
      writeFileSync(join(root, name), text);
    }
    const warnings: string[] = [];
    const result = (await build({
      root,
      configFile: false,
      logLevel: "silent",
      plugins: [joinStartFiles(smallest)],
      build: {
        rolldownOptions: {
          onLog: (_level, log) => {
            warnings.push(log.code ?? log.message);
          },
        },
      },
    })) as Rolldown.RolldownOutput;
    return {
      chunks: result.output.filter((file) => file.type === "chunk"),
      html: readFileSync(join(root, "dist", "index.html"), "utf8"),
      warnings,
    };
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

test("a small start ships as two files and other pages stay split", async () => {
  const { chunks, html, warnings } = await buildApp();
  const holder = (text: string) => {
    const found = chunks.filter((chunk) => chunk.code.includes(text));
    assert.equal(found.length, 1, `${text} ships once`);
    return found[0];
  };
  const start = holder("auth-module");
  assert.equal(holder("icon-module"), start);
  assert.ok(start.isEntry);
  assert.deepEqual(start.imports, []);
  const chatStart = holder("thread-module");
  assert.equal(holder("shared-module"), chatStart);
  assert.deepEqual(chatStart.imports, [start.fileName]);
  const page = holder("chat-page-module");
  assert.ok(page.isDynamicEntry && page !== chatStart);
  assert.equal(holder("hub-card-module"), holder("hub-module"));
  assert.equal(chunks.length, 4);
  assert.ok(!html.includes("modulepreload"), html);
  assert.ok(!warnings.includes("INEFFECTIVE_DYNAMIC_IMPORT"), `${warnings}`);
});

test("a start in parts loads them in the order they run", async () => {
  const { chunks, html } = await buildApp(1);
  const byName = new Map(chunks.map((chunk) => [chunk.fileName, chunk]));
  const ran: string[] = [];
  const run = (name: string) => {
    const chunk = byName.get(name);
    if (!chunk || ran.includes(name)) return;
    for (const imported of chunk.imports) run(imported);
    ran.push(name);
  };
  const entry = chunks.find((chunk) => chunk.isEntry);
  run(entry?.fileName as string);
  const modules = ran.flatMap((name) =>
    (byName.get(name)?.moduleIds ?? [])
      .filter((id) => id.includes("/src/"))
      .map((id) => id.split("/").pop()),
  );
  assert.ok(ran.length > 2, `${ran}`);
  assert.deepEqual(modules, ["log.ts", "icon.ts", "auth.ts", "main.ts"]);
  for (const name of ran.slice(0, -1)) {
    assert.ok(html.includes(`rel="modulepreload" crossorigin href="/${name}"`));
  }
});

test("the start files are ASCII, a page's own files keep their text", async () => {
  const { chunks } = await buildApp();
  const code = (text: string) =>
    chunks.find((chunk) => chunk.code.includes(text))?.code ?? "";
  const isAscii = (text: string) =>
    [...text].every((character) => character < "\u0080");
  assert.ok(isAscii(code("icon-module")));
  assert.ok(isAscii(code("thread-module")));
  assert.ok(code("hub-card-module").includes("\u2192"));
});

test("escaped code does the same, and text a program can see stays", () => {
  const source =
    "/*! @license \u00a9 */const raw=String.raw`\u2192`;out=[`\u2192 ${1} \u{1f9a5}`,raw,/^[\u2192\u{1f9a5}]$/u.test('\u{1f9a5}'),{\u00e9:2}.\u00e9,'\\u2192'.length];";
  const run = (code: string) =>
    new Function(`let out;${code};return out`)() as unknown[];
  const escaped = asciiOnly("a.js", source);
  assert.deepEqual(run(escaped), run(source));
  assert.deepEqual(run(source), ["\u2192 1 \u{1f9a5}", "\u2192", true, 2, 1]);
  assert.ok(escaped.includes("@license \u00a9"));
  assert.throws(() => asciiOnly("broken.js", "let = ;;("), /broken\.js/);
});

test("a pattern built from the source of an escaped one matches the same", () => {
  const source =
    "const part=/[\\u2044\u2032\u{1f9a5}-\u{1f9a9}]|(?<\u00e9>\u2192)/u;out=['\u2032','\u{1f9a7}','\u{1f9aa}','\u2192','x'].map((text)=>new RegExp(`^(?:${part.source})$`,'u').test(text));";
  const run = (code: string) =>
    new Function(`let out;${code};return out`)() as boolean[];
  const matches = [true, true, false, true, false];
  assert.deepEqual(run(source), matches);
  assert.deepEqual(run(asciiOnly("a.js", source)), matches);
});

test("the vite build joins the start files", () => {
  const config = readFileSync(
    new URL("../vite.config.ts", import.meta.url),
    "utf8",
  );
  assert.match(config, /joinStartFiles\(\)/);
});
