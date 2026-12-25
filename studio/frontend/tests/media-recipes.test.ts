// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";

import {
  DEFAULT_GEN,
  defaultsFor,
  defaultsKeyFor,
  loadedRecipeFor,
} from "../src/features/images/image-generation-defaults.ts";
import {
  currentMediaCatalog,
  setMediaCatalog,
} from "../src/features/media-catalog/catalog-store.ts";
import {
  EMPTY_MEDIA_CATALOG,
  type MediaScope,
  type RemoteSettings,
  mergeMediaCatalog,
} from "../src/features/media-catalog/media-catalog.ts";
import {
  SIZES_BEFORE_ANSWER,
  VIDEO_DEFAULT_GEN,
  recipeFor,
  recommendedRecipe,
  videoDefaultsFor,
  videoDefaultsKeyFor,
} from "../src/features/media-catalog/recipes.ts";
import {
  savedSettingsFor,
  setSavedSettings,
} from "../src/features/media-catalog/saved-settings-store.ts";
import { readText } from "./helpers/kit.ts";
import { SERVER_RECIPES, seedServerRecipes } from "./helpers/media-recipes.ts";

type NameCase = {
  kind: MediaScope;
  repo: string;
  file?: string;
  family?: string;
  steps: number;
  guidance: number;
};

// test_media_recipes.py reads the same names.
const NAMES = JSON.parse(
  readText("../../backend/tests/fixtures/model_recipe_names.json"),
) as NameCase[];

const publish = (settings: RemoteSettings[]) =>
  setMediaCatalog({ ...currentMediaCatalog(), settings });

beforeEach(seedServerRecipes);
afterEach(() => {
  setMediaCatalog(mergeMediaCatalog(EMPTY_MEDIA_CATALOG));
  setSavedSettings(null);
});

test("a name gets the same recipe on the pages as in the backend", () => {
  assert.ok(NAMES.length > 60);
  for (const { kind, repo, file, family, steps, guidance } of NAMES) {
    const got = recipeFor(kind, repo, { filename: file, family });
    assert.deepEqual(
      { steps: got.steps, guidance: got.guidance },
      { steps, guidance },
      `${repo} ${file ?? ""}`,
    );
  }
});

test("the page's own lookups give those recipes too", () => {
  for (const { kind, repo, file, family, steps, guidance } of NAMES) {
    if (kind === "video" && file) continue;
    const got =
      kind === "image"
        ? defaultsFor(defaultsKeyFor(repo, family ?? "auto", file))
        : videoDefaultsFor(videoDefaultsKeyFor(repo, family ?? "auto"), family);
    assert.deepEqual({ ...got }, { steps, guidance }, `${repo} ${file ?? ""}`);
  }
});

test("the source says where a recipe came from", () => {
  const source = (kind: MediaScope, id: string, family?: string) =>
    recipeFor(kind, id, { family }).source;
  assert.equal(source("image", "black-forest-labs/FLUX.1-dev"), "recommended");
  assert.equal(source("image", "/models/opaque", "sdxl"), "family");
  assert.equal(source("image", "someone/sdxl-lightning"), "family");
  assert.equal(source("image", "someone/opaque"), "guess");
  assert.equal(source("video", "Lightricks/LTX-2.5"), "recommended");
  assert.equal(source("video", "/models/opaque", "minimax-h3"), "family");
  assert.equal(source("video", "someone/opaque"), "guess");
});

test("saved settings win, then the published list, which an explicit family skips", () => {
  const id = "black-forest-labs/FLUX.1-dev";
  publish([
    {
      scope: "image",
      model: id,
      steps: 24,
      guidance: 3,
      width: 1280,
      height: 720,
      note: "Draft",
    },
  ]);
  assert.deepEqual(recipeFor("image", id), {
    steps: 24,
    guidance: 3,
    width: 1280,
    height: 720,
    source: "recommended",
  });
  assert.equal(recipeFor("image", id, { family: "auto" }).steps, 24);
  assert.equal(recipeFor("image", id, { family: "flux.1" }).steps, 20);
  setSavedSettings({
    image: [{ model: id, steps: 33, guidance: 2 }],
    video: [],
  });
  assert.deepEqual(recipeFor("image", id), {
    steps: 33,
    guidance: 2,
    width: 1280,
    height: 720,
    source: "saved",
  });
  assert.equal(recipeFor("video", id).source, "guess");
});

test("what the loaded model reports beats the built-in list, not the published one", () => {
  const reported = { steps: 25, guidance: 7 };
  const opaque = recommendedRecipe(
    "image",
    { repoId: "someone/opaque" },
    reported,
  );
  assert.deepEqual(opaque, { ...reported, source: "family" });
  const same = recommendedRecipe(
    "image",
    { repoId: "someone/opaque" },
    DEFAULT_GEN,
  );
  assert.equal(same.source, "guess");
  const id = "black-forest-labs/FLUX.1-dev";
  assert.equal(recommendedRecipe("image", { repoId: id }, reported).steps, 25);
  publish([{ scope: "image", model: id, steps: 24, guidance: 3 }]);
  assert.equal(recommendedRecipe("image", { repoId: id }, reported).steps, 24);
});

test("a saved file is found by its path, its folder and its repo, in any case", () => {
  setSavedSettings({
    image: [
      { model: "/models/Merges/Mine.safetensors", steps: 30, guidance: 5 },
      {
        model: "unsloth/FLUX.1-dev-GGUF/flux1-dev-Q4_K_M.gguf",
        steps: 12,
        guidance: 3,
      },
    ],
  });
  assert.equal(
    savedSettingsFor("image", "/models/merges/mine.safetensors")?.steps,
    30,
  );
  assert.equal(
    savedSettingsFor(
      "image",
      "/models/merges/mine.safetensors",
      "mine.safetensors",
    )?.steps,
    30,
  );
  assert.equal(
    savedSettingsFor("image", "\\models\\merges\\", "Mine.safetensors")?.steps,
    30,
  );
  assert.equal(
    savedSettingsFor(
      "image",
      "Unsloth/flux.1-dev-gguf",
      "flux1-dev-q4_k_m.gguf",
    )?.steps,
    12,
  );
  assert.equal(
    savedSettingsFor(
      "image",
      "unsloth/FLUX.1-dev-GGUF",
      "flux1-dev-UD-Q8_K_XL.gguf",
    )?.steps,
    12,
    "every quant shares its checkpoint's settings",
  );
  assert.equal(savedSettingsFor("image", "unsloth/FLUX.1-dev-GGUF"), null);
});

test("before the server answers every recipe is a guess, and sizes are already the server's", () => {
  assert.deepEqual(SERVER_RECIPES.image.sizes, SIZES_BEFORE_ANSWER);
  setMediaCatalog(mergeMediaCatalog(EMPTY_MEDIA_CATALOG));
  assert.deepEqual(recipeFor("image", "black-forest-labs/FLUX.1-dev"), {
    ...DEFAULT_GEN,
    source: "guess",
  });
  assert.deepEqual(recipeFor("video", "Lightricks/LTX-2.5-dev"), {
    ...VIDEO_DEFAULT_GEN,
    source: "guess",
  });
  assert.equal(recipeFor("image", "MiniMaxAI/MiniMax-H3-Image").width, 2048);
});

test("the loaded model corrects a recipe its name only hinted at, never one its name decided", () => {
  const loaded = { steps: 8, guidance: 3.5 };
  assert.deepEqual(
    loadedRecipeFor(defaultsFor("someone/my-merge-8steps"), "x", loaded),
    loaded,
  );
  assert.equal(
    loadedRecipeFor(defaultsFor("someone/sdxl-lightning"), "x", loaded),
    null,
  );
});
