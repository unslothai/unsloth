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
  for (const { kind, repo, file, family, ...want } of NAMES) {
    const name = `${repo} ${file ?? ""}`;
    const { steps, guidance } = recipeFor(kind, repo, { filename: file, family });
    assert.deepEqual({ steps, guidance }, want, name);
    if (kind === "video" && file) continue;
    const page =
      kind === "image"
        ? defaultsFor(defaultsKeyFor(repo, family ?? "auto", file))
        : videoDefaultsFor(videoDefaultsKeyFor(repo, family ?? "auto"), family);
    assert.deepEqual({ ...page }, want, name);
  }
});

test("saved settings win, then the published list, which an explicit family skips", () => {
  const id = "black-forest-labs/FLUX.1-dev";
  const size = { width: 1280, height: 720 };
  publish([{ scope: "image", model: id, steps: 24, guidance: 3, ...size, note: "Draft" }]);
  assert.deepEqual(recipeFor("image", id), { steps: 24, guidance: 3, ...size, source: "recommended" });
  assert.equal(recipeFor("image", id, { family: "auto" }).steps, 24);
  assert.equal(recipeFor("image", id, { family: "flux.1" }).steps, 20);
  setSavedSettings({ image: [{ model: id, steps: 33, guidance: 2 }], video: [] });
  assert.deepEqual(recipeFor("image", id), { steps: 33, guidance: 2, ...size, source: "saved" });
  assert.equal(recipeFor("video", id).source, "guess");
});

test("what the loaded model reports beats the built-in list, not the published one", () => {
  const reported = { steps: 25, guidance: 7 };
  const from = (repoId: string, loaded = reported) => recommendedRecipe("image", { repoId }, loaded);
  assert.deepEqual(from("someone/opaque"), { ...reported, source: "family" });
  assert.equal(from("someone/opaque", DEFAULT_GEN).source, "guess");
  const id = "black-forest-labs/FLUX.1-dev";
  assert.equal(from(id).steps, 25);
  publish([{ scope: "image", model: id, steps: 24, guidance: 3 }]);
  assert.equal(from(id).steps, 24);
});

test("a saved file is found by its path, its folder and its repo, in any case and quant", () => {
  setSavedSettings({
    image: [
      { model: "/models/Merges/Mine.safetensors", steps: 30, guidance: 5 },
      { model: "unsloth/FLUX.1-dev-GGUF/flux1-dev-Q4_K_M.gguf", steps: 12, guidance: 3 },
    ],
  });
  for (const [model, file, steps] of [
    ["/models/merges/mine.safetensors", undefined, 30],
    ["/models/merges/mine.safetensors", "mine.safetensors", 30],
    ["\\models\\merges\\", "Mine.safetensors", 30],
    ["Unsloth/flux.1-dev-gguf", "flux1-dev-q4_k_m.gguf", 12],
    ["unsloth/FLUX.1-dev-GGUF", "flux1-dev-UD-Q8_K_XL.gguf", 12],
    ["unsloth/FLUX.1-dev-GGUF", undefined, undefined],
  ] as const)
    assert.equal(savedSettingsFor("image", model, file)?.steps, steps, `${model} ${file}`);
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

test("a speed LoRA sets its own steps where the model has published settings", () => {
  publish([{ scope: "video", model: "unsloth/Wan2.2-TI2V-5B-GGUF", steps: 20, guidance: 5 }]);
  const model = { repoId: "unsloth/Wan2.2-TI2V-5B-GGUF", filename: "Wan2.2-TI2V-5B-Q4_K_M.gguf" };
  const steps = (reported: { steps: number; guidance: number; fromLora?: boolean }) => {
    const recipe = recommendedRecipe("video", model, reported);
    return [recipe.steps, recipe.guidance];
  };
  assert.deepEqual(steps({ steps: 4, guidance: 1, fromLora: true }), [4, 1]);
  assert.deepEqual(steps({ steps: 50, guidance: 5 }), [20, 5]);
});
