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
  return (value ?? "").trim().toLowerCase();
}

function basename(path: string): string {
  const p = path.replace(/\\/g, "/");
  return norm(p.slice(p.lastIndexOf("/") + 1));
}

/** Same repo, same build kind, and for a GGUF recipe the same file (or quant, when the status names only that). */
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
  if (kind !== "gguf" || !file) return true;
  if (status.gguf_filename?.trim()) return basename(status.gguf_filename) === basename(file);
  if (status.gguf_variant?.trim() && variantOf) return norm(variantOf(basename(file))) === norm(status.gguf_variant);
  return true;
}

/**
 * The recipe's model when the resident build does not run its checkpoint (another repo, another GGUF file of the same
 * repo, or nothing loaded), else null. Restore names it for the user to load; it never loads it.
 */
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

export function recipeModelReloadNote(recipe: RecipeBuild, what: "image" | "clip"): string {
  const file = recipe.model_kind === "gguf" && recipe.gguf_filename ? `${recipe.gguf_filename} is not loaded. ` : "";
  return `${file}Load it from the model picker to reproduce this ${what}; the restored precision applies to that load.`;
}
