// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { stripRemoteDiagramImages } from "../src/components/assistant-ui/mermaid-guard.ts";
import { findCodeBlockRegions, preprocessLaTeX } from "../src/lib/latex.ts";
import { markdownPluginNeeds } from "../src/lib/markdown-plugins.ts";

// CPU time, far above what is needed and far below what the old patterns took (5 to 20 s).
const LIMIT_MS = 2_000;

function cpuMs(run: () => unknown): number {
  const before = process.cpuUsage();
  run();
  const used = process.cpuUsage(before);
  return (used.user + used.system) / 1000;
}

test("deeply nested quote and list markers", () => {
  const line = `${"> ".repeat(27)}the price is $5\n`;
  assert.ok(cpuMs(() => preprocessLaTeX(line)) < LIMIT_MS);
  assert.ok(
    cpuMs(() => findCodeBlockRegions(`${"> ".repeat(8_000)}a\n`)) < LIMIT_MS,
  );
  assert.ok(
    cpuMs(() => findCodeBlockRegions(`${"- ".repeat(8_000)}a\n`)) < LIMIT_MS,
  );
  assert.ok(
    cpuMs(() => findCodeBlockRegions(`- ${" ".repeat(16_000)}a\n`)) < LIMIT_MS,
  );
});

test("a row of diagram directives", () => {
  assert.ok(
    cpuMs(() => stripRemoteDiagramImages(`@${"%%{0}%%".repeat(28)}`)) <
      LIMIT_MS,
  );
});

test("a long run of backticks or tildes", () => {
  assert.ok(cpuMs(() => markdownPluginNeeds("`".repeat(60_000))) < LIMIT_MS);
  assert.ok(cpuMs(() => markdownPluginNeeds("~".repeat(60_000))) < LIMIT_MS);
});

const regionText = (text: string) =>
  findCodeBlockRegions(text).map(([a, b]) => text.slice(a, b));

test("code inside quotes and lists is still found", () => {
  const code = "```js\n$a$\n```";
  for (const prefix of [
    "> ",
    ">",
    ">\t",
    "> > ",
    ">> ",
    ">    > ",
    "> - ",
    "> 1. - ",
  ]) {
    const under = prefix.replace(/[-\d.]/g, " ");
    const text = `${prefix}${code.split("\n").join(`\n${under}`)}\n\ntext $5`;
    assert.ok(regionText(text).join("").includes("$a$"), JSON.stringify(text));
  }
  assert.ok(regionText("a\n\n>     $a$\n\nb").join("").includes("$a$"));
  assert.deepEqual(regionText("> > quoted $a$ and $5\n"), []);
});

test("directives between @ and { are still removed", () => {
  for (const row of [
    "%%{a}%%",
    "%%{a}%%%%{b}%%",
    " %%{a}%% \t%%{b\n}}%% ",
    "%%{a}%% x %%{b}%%",
  ]) {
    const out = stripRemoteDiagramImages(
      `flowchart LR\n  A@${row}{ img: "https://example.test/c", w: 1 }`,
    );
    assert.ok(!out.includes("example.test"), out);
  }
});

test("a mermaid block is still noticed", () => {
  for (const text of ["```mermaid", "`````  mermaid", "a ~~~~\tmermaid x"]) {
    assert.equal(markdownPluginNeeds(text).mermaid, true, text);
  }
  assert.equal(markdownPluginNeeds("``mermaid").mermaid, false);
});
