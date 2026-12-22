// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// locales/en.ts is the one English catalog. src/i18n/en/split.ts derives a startup part and a
// lazy-surface part from it; builds inline each part so en.ts never joins the startup bundle.
// translate() is synchronous, so a module that names a lazy key must import en/surfaces itself.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

import { LAZY_SURFACES, splitEnglish } from "../src/i18n/en/split.ts";
import { enStartup } from "../src/i18n/en/startup.ts";
import { enSurfaces } from "../src/i18n/en/surfaces.ts";
import {
  addEnglishMessages,
  currentEnglishMessages,
  mergeMessageTrees,
} from "../src/i18n/english.ts";
import { en } from "../src/i18n/locales/en.ts";
import { englishSplit, startupModule, surfacesModule } from "../vite-plugin-english-split.ts";

const TS_FILE = /\.tsx?$/;
const IMPORTS_FULL_CATALOG =
  /^import\s+(?!type\b)[^;]*from\s+["'][^"']*i18n\/locales\/en(?:\.ts)?["']/m;
const IMPORTS_SURFACES = /^import\s+["'][^"']*i18n\/en\/surfaces(?:\.ts)?["'];/m;
const SRC = join(dirname(fileURLToPath(import.meta.url)), "..", "src");

type Tree = { readonly [key: string]: string | Tree };

function leaves(tree: Tree, prefix = ""): string[] {
  return Object.entries(tree).flatMap(([key, value]) => {
    const path = prefix ? `${prefix}.${key}` : key;
    return typeof value === "string" ? [path] : leaves(value, path);
  });
}

function flat(tree: Tree): Map<string, string> {
  const out = new Map<string, string>();
  const walk = (node: Tree, prefix: string) => {
    for (const [key, value] of Object.entries(node)) {
      const path = prefix ? `${prefix}.${key}` : key;
      if (typeof value === "string") out.set(path, value);
      else walk(value, path);
    }
  };
  walk(tree, "");
  return out;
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

/** A key, or a `prefix.${...}` template, that reaches into the lazy-surface part. */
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

const LAZY_NAMESPACES = Object.keys(LAZY_SURFACES).join("|");
// A quoted key needs a segment after its namespace (a bare "translate" is a route, not a key).
const KEY_LITERAL = new RegExp(
  `["'\`]((?:${LAZY_NAMESPACES})(?:\\.[A-Za-z0-9_]+)+)(?=["'\`]|\\.\\$\\{)`,
  "g",
);
// A template key: `skills.${name}` (prefix is the namespace) or `skills.section${suffix}`
// (the last segment is partial, so its parent is the key that must exist).
const KEY_TEMPLATE = new RegExp(
  `\`((?:${LAZY_NAMESPACES})(?:\\.[A-Za-z0-9_]+)*)(\\.?)\\$\\{`,
  "g",
);

function namedSurfaceKeys(text: string): string[] {
  const quoted = [...text.matchAll(KEY_LITERAL)]
    .map((m) => m[1] as string)
    .filter((key) => namesSurfaceKey(key.split(".")));
  const templated = [...text.matchAll(KEY_TEMPLATE)]
    .map((m) => {
      const path = (m[1] as string).split(".");
      return m[2] === "." || path.length === 1 ? path : path.slice(0, -1);
    })
    .filter((path) => namesSurfaceKey(path))
    .map((path) => `${path.join(".")}.*`);
  return [...quoted, ...templated];
}

test("the two parts are disjoint and together are exactly locales/en.ts", () => {
  const startup = flat(enStartup as Tree);
  const surfaces = flat(enSurfaces as Tree);
  const whole = flat(en as Tree);
  assert.deepEqual([...startup.keys()].filter((key) => surfaces.has(key)), []);
  assert.equal(startup.size + surfaces.size, whole.size);
  for (const [key, value] of [...startup, ...surfaces]) {
    assert.equal(value, whole.get(key), key);
  }
  assert.throws(() => mergeMessageTrees(enStartup, enStartup), /both define/);
});

test("every namespace and startup subtree LAZY_SURFACES names exists in locales/en.ts", () => {
  for (const [namespace, keep] of Object.entries(LAZY_SURFACES)) {
    assert.ok(Object.hasOwn(en, namespace), namespace);
    for (const path of keep) {
      assert.ok(leaves(enStartup as Tree).some((key) => key === path || key.startsWith(`${path}.`)), path);
    }
  }
  assert.throws(
    () => splitEnglish({ ...en, chatPage: undefined } as unknown as Tree),
    /LAZY_SURFACES names "chatPage", which locales\/en.ts does not define/,
  );
});

test("a key added to locales/en.ts reaches the app without touching any other file", () => {
  const added = {
    ...en,
    shell: { ...en.shell, addedForTest: "startup" },
    translate: { ...en.translate, addedForTest: "lazy" },
  } as unknown as Tree;
  const { startup, surfaces } = splitEnglish(added);
  assert.equal(flat(startup as Tree).get("shell.addedForTest"), "startup");
  assert.equal(flat(surfaces as Tree).get("translate.addedForTest"), "lazy");
});

test("the build inlines the same parts the runtime split computes", async () => {
  const plugin = englishSplit();
  assert.equal(plugin.apply, "build");
  const transform = plugin.transform as (code: string, id: string) => { code: string } | null;
  const startupCode = transform("", "/repo/studio/frontend/src/i18n/en/startup.ts")?.code ?? "";
  const surfacesCode = transform("", "C:\\repo\\studio\\frontend\\src\\i18n\\en\\surfaces.ts?v=1")?.code ?? "";
  assert.equal(startupCode, startupModule(enStartup));
  assert.equal(surfacesCode, surfacesModule(enSurfaces));
  assert.equal(transform("", "/repo/studio/frontend/src/i18n/english.ts"), null);
  // The inlined modules carry no import of the complete catalog.
  assert.doesNotMatch(startupCode + surfacesCode, /locales\/en/);
  const literal = (code: string) =>
    JSON.parse(code.slice(code.indexOf(" = ") + 3, code.indexOf(";\n", code.indexOf(" = "))));
  assert.deepEqual(literal(startupCode), JSON.parse(JSON.stringify(enStartup)));
  assert.deepEqual(literal(surfacesCode), JSON.parse(JSON.stringify(enSurfaces)));
  assert.match(surfacesCode, /\naddEnglishMessages\(enSurfaces\);/);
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
  assert.equal(before, leaves(enStartup as Tree).length);
  assert.equal(after, leaves(en as Tree).length);
  // Registering the same part again is a no-op, not a "both define" error.
  addEnglishMessages(enSurfaces);
  assert.equal(leaves(currentEnglishMessages() as Tree).length, after);
});

test("every module that names a lazy string imports en/surfaces", () => {
  const missing: string[] = [];
  let users = 0;
  for (const file of sourceFiles(SRC)) {
    const rel = relative(SRC, file).replaceAll("\\", "/");
    if (rel.startsWith("i18n/")) {
      continue;
    }
    const text = readFileSync(file, "utf8");
    const named = namedSurfaceKeys(text);
    if (named.length === 0) {
      continue;
    }
    users += 1;
    if (!IMPORTS_SURFACES.test(text)) {
      const key = named[0] ?? "";
      missing.push(
        `src/${rel} names "${key}", which loads with lazy surfaces: add \`import "@/i18n/en/surfaces";\` to src/${rel}, or, if a startup module renders it, add its subtree to LAZY_SURFACES.${key.split(".")[0]} in src/i18n/en/split.ts`,
      );
    }
  }
  assert.ok(users > 0, "no module names a lazy string: the scan is broken");
  assert.deepEqual(missing, [], missing.join("\n"));
});

test("template keys into a lazy namespace count as using it", () => {
  assert.deepEqual(namedSurfaceKeys("t(`skills.${name}`)"), ["skills.*"]);
  assert.deepEqual(namedSurfaceKeys("t(`skills.section${suffix}`)"), ["skills.*"]);
  assert.deepEqual(namedSurfaceKeys('navigate("translate")'), []);
});

test("the app never imports the complete English catalog", () => {
  const offenders = sourceFiles(SRC)
    .filter((file) => !relative(SRC, file).startsWith("i18n"))
    .filter((file) => IMPORTS_FULL_CATALOG.test(readFileSync(file, "utf8")))
    .map((file) => relative(SRC, file));
  assert.deepEqual(offenders, []);
});
