// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Edge, XYPosition } from "@xyflow/react";
import type {
  LayoutDirection,
  NodeConfig,
  RecipeNode,
  RecipeProcessorConfig,
} from "../../types";
import { withDraftNames } from "../draft-names";
import { buildRecipePayload } from "./build-payload";
import type { RecipePayloadResult } from "./types";

type StudioRecipe = {
  configs: Record<string, NodeConfig>;
  nameDrafts: Record<string, string>;
  nodes: RecipeNode[];
  edges: Edge[];
  processors: RecipeProcessorConfig[];
  layoutDirection: LayoutDirection;
  auxNodePositions: Record<string, XYPosition>;
};

/** Saves the last usable names, as a recipe with an empty or repeated name cannot be reopened. */
export function buildStudioPayload(recipe: StudioRecipe): RecipePayloadResult {
  const build = (configs: Record<string, NodeConfig>) =>
    buildRecipePayload(
      configs,
      recipe.nodes,
      recipe.edges,
      recipe.processors,
      recipe.layoutDirection,
      recipe.auxNodePositions,
    );
  const result = build(recipe.configs);
  const shown = withDraftNames(recipe.configs, recipe.nameDrafts);
  // A run still has to be refused for the name on screen.
  return shown === recipe.configs
    ? result
    : { ...result, errors: build(shown).errors };
}
