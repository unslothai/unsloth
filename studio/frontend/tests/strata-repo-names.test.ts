// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import ts from "@typescript/typescript6";
import { classifyUnslothSupport } from "../src/features/hub/lib/unsloth-support.ts";
import { isGgufLike } from "../src/features/hub/lib/model-identifiers.ts";
import { ggufRepoParams } from "../src/lib/model-size.ts";

function extract(
  path: string,
  marker: string,
  names: string[],
  deps: unknown[],
) {
  const source = readFileSync(new URL(path, import.meta.url), "utf8");
  const start = source.indexOf(marker);
  assert.notEqual(start, -1, marker);
  const end = source.indexOf("\n}\n", start) + 2;
  const body = ts.transpileModule(source.slice(start, end), {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  }).outputText;
  const name = marker.replace(/^function /, "").replace(/\($/, "");
  return new Function(...names, `${body}; return ${name};`)(...deps);
}

const makeMapModel = extract(
  "../src/features/hub/hooks/use-hub-model-search.ts",
  "function makeMapModel(",
  [
    "classifyUnslothSupport",
    "EMBEDDING_TAGS",
    "isGgufLike",
    "estimateSizeFromDtypes",
    "detectBaseModel",
    "ggufRepoParams",
  ],
  [
    classifyUnslothSupport,
    new Set<string>(),
    isGgufLike,
    () => undefined,
    () => null,
    ggufRepoParams,
  ],
);

test("the picker keeps a .strata-only repo, which the Hub never tags gguf", () => {
  const map = makeMapModel(false, true, "", "cuda", true);
  const inkling = {
    name: "strata-engine/Inkling-2-Mini-Strata",
    pipeline_tag: "image-text-to-text",
    tags: ["inkling2_loop", "strata", "image-text-to-text"],
  };
  assert.equal(map(inkling)?.id, inkling.name);
  // An empty -GGUF placeholder is still dropped.
  assert.equal(map({ name: "unsloth/Foo-GGUF", tags: ["unsloth"] }), null);
});

const hasGgufSuffix = extract(
  "../src/features/model-picker/components/model-selector/pickers.tsx",
  "function hasGgufSuffix(",
  [],
  [],
);

test("only a trailing -Strata marks a repo as a variant repo", () => {
  assert.equal(hasGgufSuffix("strata-engine/Qwen4-35B-A3B-Strata"), true);
  assert.equal(hasGgufSuffix("/models/Qwen4-35B-A3B-Balanced.strata"), true);
  assert.equal(hasGgufSuffix("unsloth/Qwen3-8B-GGUF"), true);
  assert.equal(
    hasGgufSuffix("Stormtrooperaim/Qwen3.5-0.8B-Strata-distilled"),
    false,
  );
  assert.equal(
    hasGgufSuffix("Ganenalla/atacama-28b-a3b-reap-strata-mlx"),
    false,
  );
});
