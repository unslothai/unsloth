// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import {
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, test } from "node:test";
import { fileURLToPath } from "node:url";

const SCRIPT = join(
  dirname(fileURLToPath(import.meta.url)),
  "..",
  "scripts",
  "check-bundle-budget.ts",
);

/** Reuse this process's TS flags, since strip-types flags vary by node version. */
const TS_FLAGS = process.execArgv.filter((flag) =>
  /^--(experimental-)?(strip-types|transform-types)/.test(flag),
);

const MEASURED_TWO = /eager startup JS: .* raw, .* transfer, 2 chunks/;

const INDEX_HTML = `<!doctype html><html><head>
<script type="module" crossorigin src="/assets/index-aaa.js"></script>
<link rel="modulepreload" crossorigin href="/assets/react-bbb.js">
<link rel="stylesheet" crossorigin href="/assets/index-ccc.css">
</head><body><div id="root"></div></body></html>`;

const folders: string[] = [];

afterEach(() => {
  // A link before its target: Node 23 does not remove a dangling one.
  for (const folder of folders.splice(0).reverse())
    rmSync(folder, { recursive: true, force: true });
});

function fixture(
  options: { html?: string | null; bigChunk?: boolean } = {},
): string {
  const root = mkdtempSync(join(tmpdir(), "bundle-budget-"));
  folders.push(root);
  mkdirSync(join(root, "scripts"), { recursive: true });
  copyFileSync(SCRIPT, join(root, "scripts", "check-bundle-budget.ts"));
  const html = options.html === undefined ? INDEX_HTML : options.html;
  if (html !== null) {
    mkdirSync(join(root, "dist", "assets"), { recursive: true });
    writeFileSync(join(root, "dist", "index.html"), html);
    writeFileSync(
      join(root, "dist", "assets", "index-aaa.js"),
      'import{a}from"./react-bbb.js";console.log(a)\n',
    );
    writeFileSync(
      join(root, "dist", "assets", "react-bbb.js"),
      options.bigChunk ? randomBytes(6 * 1024 * 1024) : "export const a = 1\n",
    );
  }
  return root;
}

function runIn(root: string, scriptDir = root, args: string[] = []) {
  const r = spawnSync(
    process.execPath,
    [...TS_FLAGS, join(scriptDir, "scripts", "check-bundle-budget.ts"), ...args],
    { encoding: "utf8" },
  );
  return { code: r.status, out: r.stdout ?? "", err: r.stderr ?? "" };
}

test("a passing run prints the measurement it passed on", () => {
  const { code, out } = runIn(fixture());
  assert.equal(code, 0);
  assert.ok(MEASURED_TWO.test(out), out);
  assert.ok(out.includes("within budget"), out);
});

test("running through a symlinked checkout still runs the check", () => {
  // argv[1] may be a symlinked path (macOS /tmp) while import.meta.url is real.
  const root = fixture();
  const link = `${root}-link`;
  folders.push(link);
  try {
    symlinkSync(root, link, "junction");
  } catch {
    return; // Windows may refuse symlinks without developer mode.
  }
  const { code, out } = runIn(root, link);
  assert.equal(code, 0);
  assert.ok(
    out.includes("eager startup JS"),
    "the script ran but measured nothing",
  );
});

test("an import the page does not preload is a shape change, not a small app", () => {
  const html = INDEX_HTML.replace(/<link rel="modulepreload"[^>]*>\n?/, "");
  const { code, err } = runIn(fixture({ html }));
  assert.equal(code, 2);
  assert.ok(err.includes("assets/react-bbb.js"), err);
  assert.ok(err.includes("modulepreload"), err);
  assert.ok(err.includes("nothing trustworthy to measure"), err);
});

test("a start joined into one file is measured", () => {
  const html = INDEX_HTML.replace(/<link rel="modulepreload"[^>]*>\n?/, "");
  const root = fixture({ html });
  writeFileSync(
    join(root, "dist", "assets", "index-aaa.js"),
    "const sample = 'import x from \"./not-built.js\"';console.log(sample);import(\"./react-bbb.js\")\n",
  );
  const { code, out } = runIn(root);
  assert.equal(code, 0);
  assert.match(out, /transfer, 1 chunks/);
});

test("a start split into many files exits 1 and names the plugin", () => {
  const names = Array.from({ length: 40 }, (_, i) => `part-${i}.js`);
  const links = names
    .map(
      (name) =>
        `<link rel="modulepreload" crossorigin href="/assets/${name}">`,
    )
    .join("\n");
  const root = fixture({ html: INDEX_HTML.replace("</head>", `${links}</head>`) });
  for (const name of names) {
    writeFileSync(join(root, "dist", "assets", name), "export {};\n");
  }
  const { code, err } = runIn(root);
  assert.equal(code, 1);
  assert.ok(err.includes("vite-plugin-start-files.ts"), err);
});

test("the inlined-entry layout is measured, not rejected", () => {
  // Vite may emit one module script per chunk without preloads; that must pass.
  const html = `<!doctype html><html><head>
<script type="module" crossorigin src="/assets/index-aaa.js"></script>
<script type="module" crossorigin src="/assets/react-bbb.js"></script>
</head><body></body></html>`;
  const { code, out } = runIn(fixture({ html }));
  assert.equal(code, 0);
  assert.ok(out.includes("2 chunks"), out);
});

test("preload links without a module entry are a shape change, not a measurement", () => {
  const html = INDEX_HTML.replace(/<script type="module"[^>]*><\/script>\n?/, "");
  const { code, err } = runIn(fixture({ html }));
  assert.equal(code, 2);
  assert.ok(err.includes("no module entry"), err);
  assert.ok(err.includes("nothing trustworthy to measure"), err);
});

test("hrefs that are not site-root asset paths are reported, not silently skipped", () => {
  const html = INDEX_HTML.replace(/"\/assets\//g, '"./assets/');
  const { code, err } = runIn(fixture({ html }));
  assert.equal(code, 2);
  assert.ok(err.includes("`base`"), err);
});

test("a referenced chunk missing from the build fails cleanly, not with a stack", () => {
  const html = INDEX_HTML.replace("react-bbb.js", "react-does-not-exist.js");
  const { code, err } = runIn(fixture({ html }));
  assert.equal(code, 2);
  assert.ok(err.includes("react-does-not-exist.js"), err);
  assert.ok(!err.includes("at Object."), "should not be an uncaught exception");
});

test("no build at all exits 2 rather than passing at zero bytes", () => {
  const { code, err } = runIn(fixture({ html: null }));
  assert.equal(code, 2);
  assert.ok(err.includes("npm run build"), err);
});

test("over the budget exits 1 and says what to do about it", () => {
  const { code, out, err } = runIn(fixture({ bigChunk: true }));
  assert.equal(code, 1);
  assert.ok(out.includes("eager startup JS"), out);
  assert.ok(err.includes("over the startup budget"), err);
  assert.ok(err.includes("raise BUDGET"), err);
});

test("React-preview runtime code on the startup path exits 1 and names the chunk", () => {
  const root = fixture();
  writeFileSync(
    join(root, "dist", "assets", "react-bbb.js"),
    "export const run = (id) => __vite_ssr_import__(id);\n",
  );
  const { code, out, err } = runIn(root);
  assert.equal(code, 1);
  assert.ok(out.includes("eager startup JS"), out);
  assert.ok(
    err.includes("assets/react-bbb.js contains __vite_ssr_import__"),
    err,
  );
});

test("--bytes prints both totals exactly, so a small raise can be measured", () => {
  const root = fixture();
  const plain = runIn(root);
  const exact = runIn(root, root, ["--bytes"]);
  assert.equal(exact.code, 0);
  assert.doesNotMatch(plain.out, /startup transfer=/);
  const measured = exact.out.match(/startup transfer=(\d+) raw=(\d+)/);
  assert.ok(measured, exact.out + exact.err);
  const [, transfer, raw] = measured;
  // Bytes, not the rounded KB beside them: 0.1 KB cannot show a 20-byte change.
  assert.ok(Number(transfer) > 0 && Number(raw) > 0);
  // The flag reports, it does not change the verdict.
  assert.match(exact.out, MEASURED_TWO);
  assert.equal(plain.code, exact.code);
});
