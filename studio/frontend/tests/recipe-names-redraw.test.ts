// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as shallow from "zustand/shallow";
import type { NodeConfig } from "../src/features/recipe-studio/types/index.ts";
import * as variables from "../src/features/recipe-studio/utils/variables.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Configs = Record<string, NodeConfig>;
const llm = (id: string, prompt = "") => ({ id, kind: "llm", llm_type: "text", name: id, prompt }) as unknown as NodeConfig;
const seed = { id: "s", kind: "seed", name: "s", seed_columns: ["photo", "a:b"] } as unknown as NodeConfig;

/** One mounted hook: React keeps useMemo / useCallback values while their inputs stay the same. */
function mounted() {
  const kept: { deps: unknown[]; value: unknown }[] = [];
  let at = 0;
  const keep = (make: () => unknown, deps: unknown[]) => {
    const was = kept[at];
    if (!was || deps.some((dep, index) => !Object.is(dep, was.deps[index]))) kept[at] = { deps, value: make() };
    return kept[at++].value;
  };
  let configs: Configs = {};
  const hooks = loadWithStubs<{ useAvailableVariableEntries: (id: string) => unknown[] }>(
    new URL("../src/features/recipe-studio/hooks/use-config-names.ts", import.meta.url),
    {
      react: { useMemo: keep, useCallback: (fn: unknown, deps: unknown[]) => keep(() => fn, deps) },
      "zustand/shallow": shallow,
      "../stores/recipe-studio": { useRecipeStudioStore: (select: (state: object) => unknown) => select({ configs }) },
      "../utils/variables": variables,
    },
  );
  return (next: Configs, id = "x") => {
    configs = next;
    at = 0;
    return hooks.useAvailableVariableEntries(id);
  };
}

test("typing a prompt in one step keeps the names the other steps show", () => {
  const read = mounted();
  const first = read({ x: llm("x"), y: llm("y"), s: seed });
  assert.deepEqual(first, [
    { source: "column", name: "y" },
    { source: "seed", name: "photo" },
    { source: "seed", name: "a:b" },
  ]);
  assert.equal(read({ x: llm("x"), y: llm("y", "typed"), s: seed }), first);
});

test("a renamed, added or removed step still reaches them", () => {
  const read = mounted();
  const names = (configs: Configs, id?: string) => (read(configs, id) as { name: string }[]).map((entry) => entry.name);
  assert.deepEqual(names({ x: llm("x"), y: llm("y") }), ["y"]);
  assert.deepEqual(names({ x: llm("x"), y: { ...llm("y"), name: "z" } as NodeConfig }), ["z"]);
  assert.deepEqual(names({ x: llm("x"), y: llm("y"), w: llm("w") }), ["y", "w"]);
  assert.deepEqual(names({ x: llm("x"), y: llm("y"), w: llm("w") }, "y"), ["x", "w"]);
  assert.deepEqual(names({ x: llm("x") }), []);
});

test("no step on the canvas listens to the settings of all steps", () => {
  for (const file of ["recipe-graph-aux-node", "inline/inline-llm", "inline/inline-expression"]) {
    assert.doesNotMatch(readSrc(`features/recipe-studio/components/${file}.tsx`), /state\.configs\)/, file);
  }
});
