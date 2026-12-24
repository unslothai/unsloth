// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { importRecipePayload } =
  await import("../src/features/recipe-studio/utils/import/importer.ts");
const { buildRecipePayload } =
  await import("../src/features/recipe-studio/utils/payload/build-payload.ts");
const { applyRecipeConnection } =
  await import("../src/features/recipe-studio/utils/graph/recipe-graph-connection.ts");
const { applyRenameToConfig, applyRemovalToConfig } =
  await import("../src/features/recipe-studio/stores/helpers/reference-sync.ts");
const { makeImageConfig, makeModelConfig, makeSamplerConfig } =
  await import("../src/features/recipe-studio/utils/config-factories.ts");
const { HANDLE_IDS } =
  await import("../src/features/recipe-studio/utils/handles.ts");
const { resolveImagePreview } =
  await import("../src/features/recipe-studio/utils/image-preview.ts");

const PRODUCT_PHOTOS = readFileSync(
  new URL(
    "../src/features/data-recipes/learning-recipes/product-photos.json",
    import.meta.url,
  ),
  "utf8",
);

function rebuild(input: string) {
  const imported = importRecipePayload(input);
  assert.deepEqual(imported.errors, []);
  assert.ok(imported.snapshot);
  const { configs, nodes, edges, processors, layoutDirection } =
    imported.snapshot;
  return {
    configs,
    built: buildRecipePayload(
      configs,
      nodes,
      edges,
      processors,
      layoutDirection,
    ),
  };
}

test("the product photos template round-trips through two saves", () => {
  const source = JSON.parse(PRODUCT_PHOTOS).recipe;
  const first = rebuild(PRODUCT_PHOTOS).built;
  const saved = JSON.parse(JSON.stringify(first.payload.recipe));
  assert.deepEqual(first.errors, []);
  assert.deepEqual(saved.columns, source.columns);
  assert.deepEqual(saved.model_configs, source.model_configs);

  const second = rebuild(JSON.stringify(first.payload)).built.payload;
  assert.deepEqual(second.recipe, first.payload.recipe);
});

test("an AI text step on an image preset, or an Image block on a text preset, is refused", () => {
  const recipe = JSON.parse(PRODUCT_PHOTOS);
  recipe.recipe.model_configs.push({
    alias: "writer",
    model: "unsloth/Qwen3-0.6B",
    provider: "Local Model",
  });
  recipe.recipe.columns.push({
    column_type: "llm-text",
    name: "caption",
    model_alias: "image_model",
    prompt: "Describe {{ subject }}",
  });
  recipe.recipe.columns[2].model_alias = "writer";

  const { built } = rebuild(JSON.stringify(recipe));

  assert.ok(
    built.errors.includes(
      "LLM caption: image_model is an image model preset; pick a text one.",
    ),
  );
  assert.ok(
    built.errors.includes(
      "Image photo: writer is a text model preset; pick an image one.",
    ),
  );
});

test("an Image block needs a prompt and an image preset", () => {
  const image = makeImageConfig("i1", []);
  const { built } = rebuild(
    JSON.stringify({
      recipe: {
        columns: [
          {
            column_type: "image",
            name: image.name,
            model_alias: "",
            prompt: "",
          },
        ],
      },
    }),
  );

  assert.ok(built.errors.includes("image_1: Prompt is required."));
  assert.equal(
    built.errors.filter((error) => /prompt/i.test(error)).length,
    1,
    "an empty prompt is reported once",
  );
  assert.ok(
    built.errors.some((error) =>
      error.includes("Choose an image model preset"),
    ),
  );
});

test("connecting an image preset sets the block's model and a field adds its reference", () => {
  const preset = { ...makeModelConfig("m1", []), generation: "image" as const };
  const subject = makeSamplerConfig("s1", "category", []);
  const image = makeImageConfig("i1", []);
  const configs = { m1: preset, s1: subject, i1: image };

  const withModel = applyRecipeConnection(
    {
      source: "m1",
      target: "i1",
      sourceHandle: HANDLE_IDS.semanticOut,
      targetHandle: HANDLE_IDS.dataIn,
    },
    configs,
    [],
  );
  assert.equal(withModel.edges[0].type, "semantic");
  const modelled = withModel.configs?.i1;
  assert.ok(modelled?.kind === "image");
  assert.equal(modelled.model_alias, preset.name);

  const withField = applyRecipeConnection(
    {
      source: "s1",
      target: "i1",
      sourceHandle: HANDLE_IDS.dataOut,
      targetHandle: HANDLE_IDS.dataIn,
    },
    { ...configs, i1: modelled },
    withModel.edges,
  );
  const prompted = withField.configs?.i1;
  assert.ok(prompted?.kind === "image");
  assert.equal(prompted.prompt, `{{ ${subject.name} }}`);
});

test("renaming or removing a field or preset updates the Image block", () => {
  const image = {
    ...makeImageConfig("i1", []),
    prompt: "A {{ style }} photo",
    model_alias: "painter",
  };

  const renamed = applyRenameToConfig(
    applyRenameToConfig(image, "style", "look"),
    "painter",
    "artist",
  );
  assert.ok(renamed.kind === "image");
  assert.equal(renamed.prompt, "A {{ look }} photo");
  assert.equal(renamed.model_alias, "artist");

  const removed = applyRemovalToConfig(renamed, "artist");
  assert.ok(removed.kind === "image");
  assert.equal(removed.model_alias, "");
});

test("a cell holding several generated images previews the first with its count", () => {
  const data =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

  assert.deepEqual(resolveImagePreview({ type: "image", data, count: 3 }), {
    kind: "ready",
    src: `data:image/jpeg;base64,${data}`,
    count: 3,
  });
  assert.equal(
    resolveImagePreview({ type: "image", data, count: 1 })?.kind,
    "ready",
  );
  assert.equal(
    "count" in (resolveImagePreview({ type: "image", data }) ?? {}),
    false,
  );
});

test("a local preset switched from Text to Image sends no leftover chat model", () => {
  const recipe = JSON.parse(PRODUCT_PHOTOS);
  Object.assign(recipe.recipe.model_configs[0], {
    model: "unsloth/Qwen3-4B-GGUF",
    gguf_variant: "Q4_K_M",
  });

  const { built } = rebuild(JSON.stringify(recipe));
  const preset = JSON.parse(JSON.stringify(built.payload.recipe))
    .model_configs[0];
  assert.equal(preset.model, "local");
  assert.equal("gguf_variant" in preset, false);
});

test("connecting one Image block to another adds no prompt reference", () => {
  const first = { ...makeImageConfig("a", []), name: "photo" };
  const second = { ...makeImageConfig("b", [first]), name: "photo2" };

  const result = applyRecipeConnection(
    {
      source: "a",
      target: "b",
      sourceHandle: HANDLE_IDS.dataOut,
      targetHandle: HANDLE_IDS.dataIn,
    },
    { a: first, b: second },
    [],
  );
  assert.equal(result.configs?.b, undefined);
});

test("a local image preset outside the image endpoint's bounds is reported before the run", () => {
  const recipe = JSON.parse(PRODUCT_PHOTOS);
  recipe.recipe.model_configs[0].inference_parameters.extra_body = {
    size: "128x128",
    steps: 150,
    guidance: 25,
  };

  const { built } = rebuild(JSON.stringify(recipe));
  assert.deepEqual(
    built.errors.filter((error: string) => error.includes("image")),
    [
      "Model image_model: image size must be 256 to 2048 on each side, in steps of 16.",
      "Model image_model: image steps must be a whole number from 1 to 100.",
      "Model image_model: image guidance must be 0 to 20.",
    ],
  );
});

test("a malformed size in a local image preset's extra_body is reported once", () => {
  const imported = importRecipePayload(PRODUCT_PHOTOS);
  assert.ok(imported.snapshot);
  const { configs, nodes, edges, processors, layoutDirection } =
    imported.snapshot;
  const preset = Object.values(configs).find(
    (config) => config.kind === "model_config",
  );
  assert.ok(preset?.kind === "model_config");
  const withSize = {
    ...configs,
    [preset.id]: { ...preset, inference_extra_body: '{"size": "square"}' },
  };

  const built = buildRecipePayload(
    withSize,
    nodes,
    edges,
    processors,
    layoutDirection,
  );
  assert.deepEqual(
    built.errors.filter((error: string) => error.includes("image size")),
    ["Model image_model: image size must look like 1024x1024."],
  );
});

test("an image preset accepts the endpoint's auto size, in any case", () => {
  for (const size of ["auto", "AUTO", "1024X1024"]) {
    const recipe = JSON.parse(PRODUCT_PHOTOS);
    recipe.recipe.model_configs[0].inference_parameters.extra_body = { size };

    const { built } = rebuild(JSON.stringify(recipe));
    assert.deepEqual(
      built.errors.filter((error: string) => error.includes("image size")),
      [],
      size,
    );
  }
});

test("values the image endpoint accepts in extra_body pass Check", () => {
  const imported = importRecipePayload(PRODUCT_PHOTOS);
  assert.ok(imported.snapshot);
  const { configs, nodes, edges, processors, layoutDirection } =
    imported.snapshot;
  const preset = Object.values(configs).find(
    (config) => config.kind === "model_config",
  );
  assert.ok(preset?.kind === "model_config");
  const check = (extraBody: Record<string, unknown>) =>
    buildRecipePayload(
      {
        ...configs,
        [preset.id]: {
          ...preset,
          inference_extra_body: JSON.stringify(extraBody),
        },
      },
      nodes,
      edges,
      processors,
      layoutDirection,
    ).errors;

  for (const extraBody of [
    { size: null, steps: null, guidance: null },
    { size: "" },
    { size: "1024 x 1024" },
    { steps: "30", guidance: "7.5" },
  ]) {
    assert.deepEqual(check(extraBody), [], JSON.stringify(extraBody));
  }
  assert.deepEqual(check({ size: "128 x 1024", steps: "150", guidance: "" }), [
    "Model image_model: image size must be 256 to 2048 on each side, in steps of 16.",
    "Model image_model: image steps must be a whole number from 1 to 100.",
    "Model image_model: image guidance must be 0 to 20.",
  ]);
});

test("fractional steps in a local image preset's extra_body are reported", () => {
  const recipe = JSON.parse(PRODUCT_PHOTOS);
  recipe.recipe.model_configs[0].inference_parameters.extra_body = {
    steps: 1.5,
  };

  const imported = importRecipePayload(JSON.stringify(recipe));
  assert.ok(imported.snapshot);
  const { configs, nodes, edges, processors, layoutDirection } =
    imported.snapshot;
  const preset = Object.values(configs).find(
    (config) => config.kind === "model_config",
  );
  assert.ok(preset?.kind === "model_config");
  const built = buildRecipePayload(
    {
      ...configs,
      [preset.id]: { ...preset, inference_extra_body: '{"steps": 1.5}' },
    },
    nodes,
    edges,
    processors,
    layoutDirection,
  );
  assert.ok(
    built.errors.includes(
      "Model image_model: image steps must be a whole number from 1 to 100.",
    ),
  );
});

test("an unused local image preset's settings are not checked", () => {
  const recipe = JSON.parse(PRODUCT_PHOTOS);
  recipe.recipe.model_configs.push({
    ...recipe.recipe.model_configs[0],
    alias: "spare",
    inference_parameters: {
      generation_type: "image",
      extra_body: { steps: 500 },
    },
  });

  const { built } = rebuild(JSON.stringify(recipe));
  assert.deepEqual(
    built.errors.filter((error: string) => error.includes("spare")),
    [],
  );
});

test("an image preset with no provider is checked as local when the first connection is local", () => {
  const recipe = JSON.parse(PRODUCT_PHOTOS);
  const preset = recipe.recipe.model_configs[0];
  delete preset.provider;
  preset.model = "some/image-model";
  preset.inference_parameters.extra_body = { size: "4096x4096" };

  const { built } = rebuild(JSON.stringify(recipe));
  assert.ok(
    built.errors.includes(
      "Model image_model: image size must be 256 to 2048 on each side, in steps of 16.",
    ),
  );
});

test("an image preset with no provider and no model passes Check when the first connection is local", () => {
  const recipe = JSON.parse(PRODUCT_PHOTOS);
  const preset = recipe.recipe.model_configs[0];
  delete preset.provider;
  delete preset.model;

  const { built } = rebuild(JSON.stringify(recipe));
  assert.deepEqual(built.errors, []);
});

test("an unused preset with no provider does not pull in the first connection's checks", () => {
  const recipe = JSON.parse(PRODUCT_PHOTOS);
  recipe.recipe.model_providers.unshift({
    name: "Remote",
    endpoint: "",
    provider_type: "openai",
    extra_headers: {},
    extra_body: {},
    is_local: false,
  });
  recipe.recipe.model_configs.push({
    alias: "spare",
    model: "some/model",
    inference_parameters: {},
  });

  const { built } = rebuild(JSON.stringify(recipe));
  assert.deepEqual(
    built.errors.filter((error: string) => error.includes("Remote")),
    [],
  );
});
