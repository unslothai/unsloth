// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { defaultsFor, defaultSizeFor, resolutionFor } from "../src/features/images/image-generation-defaults.ts";
import { modelPathIdentity } from "../src/lib/model-path-identity.ts";
import { seedServerRecipes } from "./helpers/media-recipes.ts";

seedServerRecipes();

// The backend test reads the same file.
const CASES: Array<[string, string]> = JSON.parse(
  readFileSync(new URL("../../backend/tests/fixtures/model_path_identity.json", import.meta.url), "utf8"),
);

test("a path names the same model on the page and in the backend", () => {
  assert.ok(CASES.length > 10);
  for (const [path, identity] of CASES) assert.equal(modelPathIdentity(path), identity, path);
});

test("a folder above a local image model does not pick its steps, guidance or size", () => {
  const dev = defaultsFor("black-forest-labs/FLUX.1-dev");
  assert.deepEqual(defaultsFor("/data/z-image-turbo and more/FLUX.1-dev"), dev);
  assert.deepEqual(defaultsFor("D:\\sdxl-turbo\\FLUX.1-dev\\transformer\\model.safetensors"), dev);
  assert.equal(defaultSizeFor("/data/MiniMax-H3-Image/FLUX.1-dev"), null);
  assert.deepEqual(resolutionFor("/data/sdxl-turbo/FLUX.1-dev", {}), { width: 1024, height: 1024 });
  assert.deepEqual(resolutionFor("/data/sdxl-turbo/", {}), { width: 512, height: 512 });
});
