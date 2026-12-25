// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  currentMediaCatalog,
  setMediaCatalog,
} from "../../src/features/media-catalog/catalog-store.ts";
import type { BuiltInRecipes } from "../../src/features/media-catalog/media-catalog.ts";
import { readText } from "./kit.ts";

/** The steps / guidance list the server sends; test_media_recipes.py keeps the file equal to it. */
export const SERVER_RECIPES = JSON.parse(
  readText("../../backend/tests/fixtures/media_recipes.json"),
) as BuiltInRecipes;

export function seedServerRecipes(): void {
  setMediaCatalog({ ...currentMediaCatalog(), recipes: SERVER_RECIPES });
}
