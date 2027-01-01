// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { buildSignature } from "../src/features/recipe-studio/executions/execution-helpers.ts";
import type { RecipePayload } from "../src/features/recipe-studio/utils/payload/types.ts";
import { readSrc } from "./helpers/kit.ts";

const payload = (rows: unknown, x = 0) =>
  ({
    recipe: { columns: [{ prompt: 'a "quote" $& "\u0000seed-rows' }] },
    ui: { nodes: [{ id: "n", x }], seed_preview_rows: rows, seed_total_rows: 3 },
  }) as unknown as RecipePayload;

test("the signature is the plain JSON of the recipe, so saved runs still match", () => {
  const rows = [{ text: "$1 $& \u0000 \u2028", photo: { data: "A".repeat(50) } }, {}];
  for (const value of [payload(rows), payload([]), payload(undefined), {} as RecipePayload]) {
    for (let time = 0; time < 2; time += 1) {
      assert.equal(buildSignature('My "recipe"', value), JSON.stringify({ name: 'My "recipe"', payload: value }));
    }
  }
});

test("dragging a step does not write out the seed pictures again", () => {
  let writes = 0;
  const rows = [{ toJSON: () => { writes += 1; return { photo: "x" }; } }];
  const drags = [1, 2, 3, 4].map((x) => buildSignature("r", payload(rows, x)));
  assert.equal(writes, 1);
  assert.equal(new Set(drags).size, 4);
  buildSignature("r", payload([...rows]));
  assert.equal(writes, 2);
});

test("the canvas gets the same edge options and change handler while a step is dragged", () => {
  const page = readSrc("features/recipe-studio/recipe-studio-page.tsx");
  assert.match(page, /defaultEdgeOptions=\{DEFAULT_EDGE_OPTIONS\}/);
  const graph = readSrc("features/recipe-studio/hooks/use-recipe-editor-graph.ts");
  assert.match(graph, /\[nodeIdList\]/);
});
