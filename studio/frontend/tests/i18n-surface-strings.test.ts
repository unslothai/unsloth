// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// English strings of lazily loaded surfaces live in src/i18n/en/surfaces.ts, off the startup path.
// translate() is synchronous, so a module that names one of those keys must import that file
// itself: then the strings are registered before any of its code can ask for them.

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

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

test("the two English parts are disjoint and together are the whole catalog", () => {
  const all = leaves(en as Tree);
  const startup = leaves(enStartup);
  const surfaces = leaves(enSurfaces);
  assert.equal(startup.length + surfaces.length, all.length);
  assert.deepEqual(new Set(all), new Set([...startup, ...surfaces]));
  assert.throws(() => mergeMessageTrees(enStartup, enStartup), /both define/);
});

test("importing the surfaces part makes its strings readable", () => {
  addEnglishMessages(enSurfaces);
  const live = currentEnglishMessages() as Tree;
  assert.deepEqual(new Set(leaves(live)), new Set(leaves(en as Tree)));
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
      missing.push(`${rel} (${named[0]?.[1]})`);
    }
  }
  assert.ok(users > 0, "no module names a surface string: the scan is broken");
  assert.deepEqual(missing, [], 'add `import "@/i18n/en/surfaces";` to these');
});

test("the app never imports the complete English catalog", () => {
  const offenders = sourceFiles(SRC)
    .filter((file) => !relative(SRC, file).startsWith("i18n"))
    .filter((file) => IMPORTS_FULL_CATALOG.test(readFileSync(file, "utf8")))
    .map((file) => relative(SRC, file));
  assert.deepEqual(offenders, []);
});
