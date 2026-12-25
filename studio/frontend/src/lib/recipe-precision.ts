// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

interface RecipeBuild {
  model?: string | null;
  model_kind?: string | null;
  gguf_filename?: string | null;
}

interface ResidentBuild {
  loaded?: boolean;
  repo_id?: string | null;
  display_repo_id?: string | null;
  model_kind?: string | null;
  gguf_filename?: string | null;
  gguf_variant?: string | null;
}

function norm(value: string | null | undefined): string {
  return (value ?? "").trim().replace(/\\/g, "/").toLowerCase();
}

function basename(path: string): string {
  const p = norm(path);
  return p.slice(p.lastIndexOf("/") + 1);
}

function residentRunsRecipe(
  model: string,
  recipe: RecipeBuild,
  status: ResidentBuild,
  variantOf?: (filename: string) => string,
): boolean {
  const repo = norm(model);
  if (!status.loaded || (repo !== norm(status.repo_id) && repo !== norm(status.display_repo_id))) return false;
  const kind = norm(recipe.model_kind);
  const residentKind = norm(status.model_kind);
  if (kind && residentKind && kind !== residentKind) return false;
  const file = recipe.gguf_filename?.trim();
  if (!file) return true;
  if (status.gguf_filename?.trim()) return basename(status.gguf_filename) === basename(file);
  if (kind !== "gguf") return true;
  if (status.gguf_variant?.trim() && variantOf) return norm(variantOf(basename(file))) === norm(status.gguf_variant);
  return true;
}

/** The recipe's model when the resident build does not run it. Restore only names it; never loads it. */
export function recipeModelToReload(
  recipe: RecipeBuild,
  status: ResidentBuild | null | undefined,
  variantOf?: (filename: string) => string,
): string | null {
  const model = recipe.model?.trim();
  if (!model || recipe.model_kind === "connection") return null;
  if (status && residentRunsRecipe(model, recipe, status, variantOf)) return null;
  return model;
}

/** A restored recipe whose model is not loaded: a pick of that model keeps the restored values, once. */
export interface RestoredRecipe<Recipe> {
  recipe: Recipe;
  step: "waiting" | "loading" | "passed";
  /** What the model still loaded cut its steps to. */
  cutTo?: number;
}

/** Whether the picked `id` is the build the recipe names. A local file is picked by its full path but recorded as
 *  its folder and its name, and a cached repo is recorded by the snapshot (`loadId`) it loads from. */
export function pickRunsRecipe(
  recipe: RecipeBuild,
  id: string,
  filename?: string | null,
  loadId?: string | null,
): boolean {
  const model = norm(recipe.model);
  const made = norm(recipe.gguf_filename);
  if (made && norm(id) === `${model}/${made}`) return true;
  if (norm(id) !== model && norm(loadId) !== model) return false;
  const picked = basename(filename ?? (/\.(?:gguf|safetensors)$/i.test(id) ? id : ""));
  if (made && picked) return basename(made) === picked;
  return !recipe.model_kind || (norm(recipe.model_kind) === "gguf") === picked.endsWith(".gguf");
}

/** Moves the restored recipe on for this pick; true when the pick keeps its values. `repick`: the last pick has not
 *  landed yet, so choosing the same model again while it downloads keeps them too. */
export function pickKeepsRestored(
  restored: RestoredRecipe<RecipeBuild> | null,
  repick: boolean,
  id: string,
  filename?: string | null,
  loadId?: string | null,
): boolean {
  if (!restored) return false;
  const open = restored.step === "waiting" || (repick && restored.step === "loading");
  const kept = open && pickRunsRecipe(restored.recipe, id, filename, loadId);
  restored.step = kept ? "loading" : "passed";
  return kept;
}

export function restoredModelLanded(
  restored: RestoredRecipe<RecipeBuild>,
  status: ResidentBuild | null,
  variantOf?: (filename: string) => string,
): boolean {
  return restored.step !== "passed" && recipeModelToReload(restored.recipe, status, variantOf) === null;
}

export function recipeModelReloadNote(recipe: RecipeBuild, what: "image" | "clip"): string {
  const file = recipe.model_kind === "gguf" && recipe.gguf_filename ? `${recipe.gguf_filename} is not loaded. ` : "";
  return `${file}Load it from the model picker to reproduce this ${what}; the restored precision applies to that load.`;
}
