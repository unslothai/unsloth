// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type RestoredPrecision,
  pickRunsRecipe,
  precisionBeforeRestore,
  precisionForLoad,
  recipeModelReloadNote,
  recipeModelToReload,
  restorePrecision,
} from "../src/lib/recipe-precision.ts";
import { readSrc } from "./helpers/kit.ts";

function restoreBody(page: string, end: string): string {
  const src = readSrc(page);
  const start = src.indexOf("const restoreSettings = useCallback(");
  assert.ok(start > 0, page);
  return src.slice(start, src.indexOf(end, start));
}

test("a recipe from another model is named for a reload, the resident one is not", () => {
  const loaded = { loaded: true, repo_id: "/cache/snap", display_repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers" };
  assert.equal(recipeModelToReload({ model: "wan-ai/Wan2.2-TI2V-5B-Diffusers" }, loaded), null);
  assert.equal(recipeModelToReload({ model: "Lightricks/LTX-2" }, loaded), "Lightricks/LTX-2");
  assert.equal(recipeModelToReload({ model: "Lightricks/LTX-2" }, { loaded: false }), "Lightricks/LTX-2");
  assert.equal(recipeModelToReload({ model: "Lightricks/LTX-2" }, null), "Lightricks/LTX-2");
  assert.equal(recipeModelToReload({ model: "gpt-image", model_kind: "connection" }, null), null);
  assert.equal(recipeModelToReload({ model: null }, null), null);
});

test("another GGUF file or build kind of the resident repo is still named", () => {
  const repo = "QuantStack/Wan2.2-TI2V-5B-GGUF";
  const q8 = { model: repo, model_kind: "gguf", gguf_filename: "Wan2.2-TI2V-5B-Q8_0.gguf" };
  const label = (f: string) => f.replace(/\.gguf$/i, "").split("-").pop() ?? "";
  const q4File = { loaded: true, repo_id: repo, model_kind: "gguf", gguf_filename: "Wan2.2-TI2V-5B-Q4_K_M.gguf" };
  assert.equal(recipeModelToReload(q8, q4File), repo);
  assert.equal(recipeModelToReload(q8, { ...q4File, gguf_filename: "sub/Wan2.2-TI2V-5B-Q8_0.gguf" }), null);
  const q4Variant = { loaded: true, repo_id: repo, model_kind: "gguf", gguf_variant: "Q4_K_M" };
  assert.equal(recipeModelToReload(q8, q4Variant, label), repo);
  assert.equal(recipeModelToReload(q8, { ...q4Variant, gguf_variant: "Q8_0" }, label), null);
  assert.equal(recipeModelToReload(q8, { loaded: true, repo_id: repo, model_kind: "pipeline" }), repo);
  assert.match(recipeModelReloadNote(q8, "clip"), /^Wan2\.2-TI2V-5B-Q8_0\.gguf is not loaded\. .*this clip/);
  assert.doesNotMatch(recipeModelReloadNote({ model: repo, model_kind: "pipeline" }, "image"), /not loaded/);
});

test("Images Restore puts back Precision and Text encoder precision, and names a different model", () => {
  const body = restoreBody("features/images/images-page.tsx", "// Like dropping an image on ComfyUI");
  assert.match(body, /if \(via === "restore" && image\.model_kind !== "connection"\) \{/);
  assert.match(body, /showPrecisionOf\(image, \{/);
  // An explicit precision would load an MLX picture's model without MLX.
  assert.match(body, /transformerQuant: mlx \? null : clipPrecisionSelection\(image\.transformer_quant, image\.model_kind\)/);
  assert.match(body, /textEncoderQuant: mlx \? null : clipTextEncoderPrecisionSelection\(image\.text_encoder_quant, image\.model_kind\)/);
  assert.match(body, /recipeModelToReload\(image, status, ggufQuantLabel\)/);
  assert.doesNotMatch(body, /handleModelSelect|loadModel\(/);
});

test("Video Restore names a different model without loading it", () => {
  const body = restoreBody("features/video/video-page.tsx", "\n  );\n");
  assert.match(body, /recipeModelToReload\(video, restoreStatusRef\.current, ggufQuantLabel\)/);
  assert.match(body, /toast\.info\(`This clip was made with \$\{reloadModel\}`/);
  assert.doesNotMatch(body, /handleModelSelect|loadModel\(/);
});

test("a pick is matched to the recipe by repo, file and folder", () => {
  const repo = { model: "Org/Model", model_kind: "pipeline" };
  assert.ok(pickRunsRecipe(repo, "org/model"));
  assert.ok(!pickRunsRecipe(repo, "org/other"));
  assert.ok(!pickRunsRecipe(repo, "org/model", "model-Q4_K_M.gguf"));
  assert.ok(pickRunsRecipe({ ...repo, model: "/cache/snap" }, "org/model", null, "/cache/snap"));
  const q8 = { model: "org/model-GGUF", model_kind: "gguf", gguf_filename: "model-Q8_0.gguf" };
  assert.ok(pickRunsRecipe(q8, "org/model-GGUF", "model-Q8_0.gguf"));
  assert.ok(pickRunsRecipe(q8, "org/model-GGUF/model-Q8_0.gguf"));
  assert.ok(!pickRunsRecipe(q8, "org/model-GGUF", "model-Q4_K_M.gguf"));
  assert.ok(!pickRunsRecipe(q8, "org/model-GGUF"));
  const local = { model: "C:\\models", model_kind: "gguf", gguf_filename: "mine.gguf" };
  assert.ok(pickRunsRecipe(local, "C:/models/mine.gguf", "mine.gguf"));
  assert.ok(!pickRunsRecipe(local, "C:/models/other.gguf", "other.gguf"));
  const file = { model: "/models", model_kind: "single_file", gguf_filename: "mine.safetensors" };
  assert.ok(pickRunsRecipe(file, "/models/mine.safetensors", "mine.safetensors"));
  assert.ok(!pickRunsRecipe(file, "/models/other.safetensors", "other.safetensors"));
  const other = { loaded: true, repo_id: "/models", model_kind: "single_file", gguf_filename: "other.safetensors" };
  assert.equal(recipeModelToReload(file, other), "/models");
  assert.equal(recipeModelToReload(file, { ...other, gguf_filename: "mine.safetensors" }), null);
  // The Video page picks a catalog file as repo/file and passes what it loads from on its own.
  const dev = { model: "Lightricks/LTX-2.3", model_kind: "single_file", gguf_filename: "ltx-2.3-22b-dev.safetensors" };
  assert.ok(!pickRunsRecipe(dev, "Lightricks/LTX-2.3/ltx-2.3-22b-distilled.safetensors", null, "Lightricks/LTX-2.3"));
  assert.ok(pickRunsRecipe({ ...dev, model: "/cache/snap" }, "Lightricks/LTX-2.3/ltx-2.3-22b-dev.safetensors", null, "/cache/snap"));
  // Recorded before builds were.
  assert.ok(pickRunsRecipe({ model: "org/model-GGUF" }, "org/model-GGUF", "model-Q4_K_M.gguf"));
});

type Restored = RestoredPrecision<string, string>;
const AUTO = { transformerQuant: "auto", textEncoderQuant: "auto" };
const OFF = { transformerQuant: "none", textEncoderQuant: "none" };
const FP8 = { transformerQuant: "fp8", textEncoderQuant: "fp8" };
const recipe = { model: "org/a-GGUF", model_kind: "gguf", gguf_filename: "a-Q4_K_M.gguf" };

test("a restored precision is used for the recipe's model and no other", () => {
  const restored: Restored = { recipe, set: OFF, before: AUTO };
  assert.equal(precisionForLoad(OFF, restored, "org/a-GGUF", "a-Q4_K_M.gguf"), OFF);
  assert.equal(precisionForLoad(OFF, restored, "/cache/snap", "a-Q4_K_M.gguf", "org/a-GGUF"), OFF);
  assert.deepEqual(precisionForLoad(OFF, restored, "org/a-GGUF", "a-Q8_0.gguf"), AUTO);
  assert.deepEqual(precisionForLoad(OFF, restored, "org/b"), AUTO);
  assert.equal(precisionForLoad(OFF, null, "org/b"), OFF);
});

test("a precision the user chose before or after the restore is kept", () => {
  const restored: Restored = { recipe, set: OFF, before: FP8 };
  assert.deepEqual(precisionForLoad(OFF, restored, "org/b"), FP8);
  assert.deepEqual(precisionForLoad({ ...OFF, transformerQuant: "int8" }, restored, "org/b"), { transformerQuant: "int8", textEncoderQuant: "fp8" });
});

test("two restores in a row go back to the choice from before the first one", () => {
  const none = { transformerQuant: null, textEncoderQuant: null };
  const first = restorePrecision(recipe, OFF, AUTO, null);
  assert.deepEqual([first.set, first.before], [OFF, AUTO]);
  const second = restorePrecision({ model: "org/b" }, FP8, first.set, first);
  assert.deepEqual([second.set, second.before], [FP8, AUTO]);
  assert.deepEqual(precisionBeforeRestore(second.set, second), AUTO);
  // A picture without a precision record does not keep the one of the picture restored before it.
  const old = restorePrecision({ model: "org/c" }, none, first.set, first);
  assert.deepEqual([old.set, old.before], [AUTO, AUTO]);
  const partial = restorePrecision({ model: "org/c" }, { ...none, textEncoderQuant: "none" }, AUTO, null);
  assert.deepEqual(partial.set, { transformerQuant: "auto", textEncoderQuant: "none" });
});
