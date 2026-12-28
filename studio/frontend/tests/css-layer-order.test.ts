// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { createRequire } from "node:module";
import { basename } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const src = new URL("../src/", import.meta.url);
const read = (file: string) => readFileSync(new URL(file, src), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
const firstLayer = (css: string) => /@layer[^;{]*[;{]/.exec(css)?.[0].replace(/\s+/g, " ");

test("a style sheet of its own that uses layers starts with Tailwind's layer order", () => {
  const files = readdirSync(fileURLToPath(src), { recursive: true, encoding: "utf8" })
    .map((file) => file.replaceAll("\\", "/"))
    .filter((file) => file.endsWith(".css") && file !== "index.css");
  const index = read("index.css");
  const separate = files.filter((file) => !index.includes(`/${basename(file)}"`) && firstLayer(read(file)));
  assert.ok(separate.includes("features/create/create.css"), "the search finds the files");
  const tailwind = readFileSync(createRequire(import.meta.url).resolve("tailwindcss/index.css"), "utf8");
  const order = firstLayer(tailwind);
  assert.match(order ?? "", /^@layer .*;$/);
  for (const file of separate) {
    assert.equal(firstLayer(read(file)), order, `${file}: loaded first, it would put its layer below the others`);
  }
});
