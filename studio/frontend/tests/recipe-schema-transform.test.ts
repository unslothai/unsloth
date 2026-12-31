// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { buildRecipePayload } = await import(
  "../src/features/recipe-studio/utils/payload/build-payload.ts"
);
const { buildDefaultSchemaTransform } = await import(
  "../src/features/recipe-studio/utils/processors.ts"
);
const { importRecipePayload } = await import(
  "../src/features/recipe-studio/utils/import/importer.ts"
);
const { parseJsonObject } = await import(
  "../src/features/recipe-studio/utils/parse.ts"
);

const config = {
  id: "a",
  kind: "sampler",
  sampler_type: "gaussian",
  name: "answer",
  mean: "10",
  std: "2.5",
} as const;
const node = {
  id: "a",
  type: "sampler",
  position: { x: 0, y: 0 },
  data: {},
} as never;
const build = (template: string) =>
  buildRecipePayload(
    { a: config },
    [node],
    [],
    [{ ...buildDefaultSchemaTransform(), name: "out", template }],
  );

test("an enabled schema transform requires a nonblank template", () => {
  for (const template of ["", "  \n "]) {
    const result = build(template);
    assert.deepEqual(result.payload.recipe.processors, []);
    assert.deepEqual(result.errors, [
      "Schema transform out template: required.",
    ]);
  }
});

test("a restored unfinished transform without a template is reported", () => {
  const saved = {
    recipe: { columns: [] },
    ui: {
      unfinished: {
        processors: [
          { id: "p", processor_type: "schema_transform", name: "out" },
        ],
      },
    },
  };
  const { snapshot } = importRecipePayload(JSON.stringify(saved), {
    saved: true,
  });
  assert.ok(snapshot);
  const { configs, nodes, edges, processors } = snapshot;
  assert.ok(
    buildRecipePayload(configs, nodes, edges, processors).errors.includes(
      "Schema transform out template: required.",
    ),
  );
});

test("valid transforms survive a save and reopen, and disabled transforms build", () => {
  const result = build('{"text":"{{ answer }}"}');
  assert.deepEqual(result.errors, []);
  const imported = importRecipePayload(JSON.stringify(result.payload), {
    saved: true,
  });
  assert.ok(imported.snapshot);
  const { configs, nodes, edges, processors } = imported.snapshot;
  const rebuilt = buildRecipePayload(configs, nodes, edges, processors);
  assert.deepEqual(rebuilt.errors, []);
  assert.deepEqual(rebuilt.payload.recipe.processors, [
    {
      processor_type: "schema_transform",
      name: "out",
      template: { text: "{{ answer }}" },
    },
  ]);
  const disabled = buildRecipePayload({ a: config }, [node], [], []);
  assert.deepEqual(disabled.errors, []);
  assert.deepEqual(disabled.payload.recipe.processors, []);
});

test("invalid JSON, arrays, and optional JSON retain their behavior", () => {
  assert.deepEqual(build("{").errors, [
    "Schema transform out template: invalid JSON.",
  ]);
  assert.deepEqual(build("[]").errors, [
    "Schema transform out template: must be a JSON object.",
  ]);
  const errors: string[] = [];
  assert.equal(parseJsonObject("  ", "optional", errors), undefined);
  assert.deepEqual(errors, []);
});
