// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createTable, getCoreRowModel } from "@tanstack/react-table";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { datasetColumnAccessor } = await import(
  "../src/features/recipe-studio/components/executions/executions-view-helpers.ts"
);

test("dotted dataset headers read the literal cells and keep distinct column IDs", () => {
  const table = createTable<Record<string, unknown>>({
    columns: ["review.score", "review_score", "review"].map((name) => ({
      ...datasetColumnAccessor(name),
      header: name,
    })),
    data: [{ "review.score": 4, review_score: 2, review: { score: 1 } }],
    getCoreRowModel: getCoreRowModel(),
    state: {},
    onStateChange: () => {},
    renderFallbackValue: null,
  });
  assert.deepEqual(
    table.getAllColumns().map(({ id }) => id),
    ["review.score", "review_score", "review"],
  );
  assert.equal(table.getRowModel().rows[0]?.getValue("review.score"), 4);
  assert.equal(table.getRowModel().rows[0]?.getValue("review_score"), 2);
  assert.deepEqual(table.getRowModel().rows[0]?.getValue("review"), { score: 1 });
});
