// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GalleryImage } from "../api";
import type { EditSizing } from "../edit-conditioning";
import { type SizeLimits, restorableSize, xyGridCellSize } from "../image-size.ts";
import { recipeWorkflowTab } from "../workflows.ts";
import {
  type HiresCapability,
  type HiresChoice,
  hiresBaseSize,
  hiresFromRecipe,
  resolveRestoredHires,
} from "./hires-choice.ts";

/** The part of a recipe that has to fit a model. */
export interface RecipeForm {
  base: { width: number; height: number };
  size: { width: number; height: number };
  overLimit: boolean;
  /** null when the recipe is not an edit. */
  editSizing: EditSizing | null;
  hires: HiresChoice;
}

export function recipeForm(
  image: GalleryImage,
  limits: SizeLimits,
  hires: HiresCapability | null | undefined,
): RecipeForm {
  // Hires fix records the output size; Width/Height take the base pass.
  const base = hiresBaseSize(image) ?? xyGridCellSize(image) ?? { width: image.width, height: image.height };
  const edit = recipeWorkflowTab(image.workflow) === "edit";
  // An edit over the model's limit cannot be repeated at its own size, so it matches Image 1.
  const overLimit =
    edit &&
    (Math.max(base.width, base.height) > limits.maxSide || base.width * base.height > limits.maxPixels);
  return {
    base,
    size: restorableSize(base.width, base.height, image.workflow, limits),
    overLimit,
    editSizing: edit ? (overLimit || image.edit_match_source === true ? "source" : "custom") : null,
    hires: resolveRestoredHires(hiresFromRecipe(image), hires),
  };
}
