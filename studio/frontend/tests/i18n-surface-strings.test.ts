// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// English strings of lazily loaded surfaces live in src/i18n/en/surfaces.ts, off the startup path.
// translate() is synchronous, so a module that names one of those keys must import that file
// itself: then the strings are registered before any of its code can ask for them.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

import { enStartup } from "../src/i18n/en/startup.ts";
import { enSurfaces } from "../src/i18n/en/surfaces.ts";
import {
  addEnglishMessages,
  currentEnglishMessages,
  mergeMessageTrees,
} from "../src/i18n/english.ts";
import { en } from "../src/i18n/locales/en.ts";

const TS_FILE = /\.tsx?$/;
const IMPORTS_FULL_CATALOG =
  /^import\s+(?!type\b)[^;]*from\s+["'][^"']*i18n\/locales\/en(?:\.ts)?["']/m;
const OBJECT_KEY = /^\s*([A-Za-z_$][\w$]*|"[^"]+"|'[^']+')\s*:\s*\{\s*$/;
const LEAF_KEY = /^\s*([A-Za-z_$][\w$]*|"[^"]+"|'[^']+')\s*:\s*(?:["'`]|$)/;
const CLOSE = /^\s*\}/;
const SRC = join(dirname(fileURLToPath(import.meta.url)), "..", "src");

type Tree = { readonly [key: string]: string | Tree };

function leaves(tree: Tree, prefix = ""): string[] {
  return Object.entries(tree).flatMap(([key, value]) => {
    const path = prefix ? `${prefix}.${key}` : key;
    return typeof value === "string" ? [path] : leaves(value, path);
  });
}

function sourceFiles(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) {
      return sourceFiles(path);
    }
    return TS_FILE.test(entry.name) ? [path] : [];
  });
}

/** A key, or a `prefix.${...}` template, that reaches into the surfaces catalog. */
function namesSurfaceKey(path: string[]): boolean {
  let node: string | Tree = enSurfaces;
  for (const segment of path) {
    if (typeof node === "string" || !Object.hasOwn(node, segment)) {
      return false;
    }
    node = node[segment] as string | Tree;
  }
  return true;
}

const NAMESPACES = Object.keys(enSurfaces).join("|");
const KEY_LITERAL = new RegExp(
  `["'\`]((?:${NAMESPACES})(?:\\.[A-Za-z0-9_]+)+)(?=["'\`]|\\.\\$\\{)`,
  "g",
);
const IMPORTS_SURFACES =
  /^import\s+["'][^"']*i18n\/en\/surfaces(?:\.ts)?["'];/m;

const STARTUP_FILE = "src/i18n/en/startup.ts";
const SURFACES_FILE = "src/i18n/en/surfaces.ts";

/** How far `path` reaches into `tree`, and how many leaves sit under the deepest node reached. */
function reach(tree: Tree, path: string[]): [number, number] {
  let node: string | Tree = tree;
  let depth = 0;
  for (const segment of path) {
    if (typeof node === "string" || !Object.hasOwn(node, segment)) {
      break;
    }
    node = node[segment] as string | Tree;
    depth += 1;
  }
  return [depth, typeof node === "string" ? 1 : leaves(node).length];
}

/** The part a key belongs in: the one already holding most of its parent; new namespaces start up front. */
function homeOf(key: string): string {
  const parent = key.split(".").slice(0, -1);
  const [inSurfaces, surfaceLeaves] = reach(enSurfaces, parent);
  const [inStartup, startupLeaves] = reach(enStartup, parent);
  const surfaces =
    inSurfaces > inStartup ||
    (inSurfaces === inStartup && inSurfaces > 0 && surfaceLeaves > startupLeaves);
  return surfaces ? SURFACES_FILE : STARTUP_FILE;
}

function moveMessage(keys: string[]): string {
  return [
    "English strings live in src/i18n/en/startup.ts (startup) or src/i18n/en/surfaces.ts",
    "(lazily loaded surfaces), never in src/i18n/locales/en.ts (see src/i18n/README.md):",
    ...keys.map((key) => `  move "${key}" to ${homeOf(key)}`),
    `Use ${SURFACES_FILE} only when every module using the key loads lazily and imports it.`,
  ].join("\n");
}

/** `key: "..."` and `key: {` lines of a source file, as dotted paths. */
function literalKeys(source: string): string[] {
  const stack: string[] = [];
  const found: string[] = [];
  for (const raw of source.replace(/\/\*[\s\S]*?\*\//g, "").split("\n")) {
    const line = raw.replace(/^\s*\/\/.*$/, "");
    const open = OBJECT_KEY.exec(line);
    if (open) {
      stack.push(unquote(open[1] as string));
      continue;
    }
    const leaf = LEAF_KEY.exec(line);
    if (leaf) {
      found.push([...stack, unquote(leaf[1] as string)].join("."));
    }
    if (CLOSE.test(line) && stack.length > 0) {
      stack.pop();
    }
  }
  return found;
}

function unquote(name: string): string {
  return name.replace(/^["']|["']$/g, "");
}

test("locales/en.ts holds no strings of its own", () => {
  const source = readFileSync(join(SRC, "i18n", "locales", "en.ts"), "utf8");
  const keys = literalKeys(source);
  assert.deepEqual(keys, [], moveMessage(keys));
});

test("the two English parts are disjoint and together are the whole catalog", () => {
  const startup = leaves(enStartup);
  const surfaces = leaves(enSurfaces);
  const parts = new Set([...startup, ...surfaces]);
  const extra = leaves(en as Tree).filter((key) => !parts.has(key));
  assert.deepEqual(extra, [], moveMessage(extra));
  assert.equal(parts.size, startup.length + surfaces.length);
  assert.equal(leaves(en as Tree).length, parts.size);
  assert.throws(() => mergeMessageTrees(enStartup, enStartup), /both define/);
});

test("importing the surfaces part makes its strings readable", () => {
  // A fresh process, so the live catalog is observed before en/surfaces.ts has ever loaded.
  const english = pathToFileURL(join(SRC, "i18n", "english.ts")).href;
  const surfaces = pathToFileURL(join(SRC, "i18n", "en", "surfaces.ts")).href;
  const script = `
    const count = (tree) => Object.values(tree).reduce(
      (n, v) => n + (typeof v === "object" ? count(v) : 1), 0);
    const { currentEnglishMessages } = await import(${JSON.stringify(english)});
    const before = count(currentEnglishMessages());
    await import(${JSON.stringify(surfaces)});
    console.log(JSON.stringify({ before, after: count(currentEnglishMessages()) }));
  `;
  const run = spawnSync(
    process.execPath,
    ["--experimental-strip-types", "--no-warnings", "--input-type=module", "-e", script],
    { encoding: "utf8" },
  );
  assert.equal(run.status, 0, run.stderr);
  const { before, after } = JSON.parse(run.stdout.trim().split("\n").at(-1) ?? "{}");
  assert.equal(before, leaves(enStartup).length);
  assert.equal(after, leaves(en as Tree).length);
  // Registering the same part again is a no-op, not a "both define" error.
  addEnglishMessages(enSurfaces);
  assert.equal(leaves(currentEnglishMessages() as Tree).length, after);
});

test("every module that names a surface string imports en/surfaces", () => {
  const missing: string[] = [];
  let users = 0;
  for (const file of sourceFiles(SRC)) {
    const rel = relative(SRC, file).replaceAll("\\", "/");
    if (rel.startsWith("i18n/")) {
      continue;
    }
    const text = readFileSync(file, "utf8");
    const named = [...text.matchAll(KEY_LITERAL)].filter((m) =>
      namesSurfaceKey((m[1] as string).split(".")),
    );
    if (named.length === 0) {
      continue;
    }
    users += 1;
    if (!IMPORTS_SURFACES.test(text)) {
      missing.push(
        `src/${rel} names "${named[0]?.[1]}", which lives in ${SURFACES_FILE}: add \`import "@/i18n/en/surfaces";\` to src/${rel}, or move the key to ${STARTUP_FILE} if a startup module needs it`,
      );
    }
  }
  assert.ok(users > 0, "no module names a surface string: the scan is broken");
  assert.deepEqual(missing, [], missing.join("\n"));
});

test("the app never imports the complete English catalog", () => {
  const offenders = sourceFiles(SRC)
    .filter((file) => !relative(SRC, file).startsWith("i18n"))
    .filter((file) => IMPORTS_FULL_CATALOG.test(readFileSync(file, "utf8")))
    .map((file) => relative(SRC, file));
  assert.deepEqual(offenders, []);
});
