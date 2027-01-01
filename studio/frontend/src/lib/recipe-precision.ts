// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { h3ModeOf, H3_MODE_NAMES, otherH3Mode } from "./loaded-checkpoint.ts";

interface RecipeBuild {
  conditioning?: string | null;
  model?: string | null;
  model_kind?: string | null;
  gguf_filename?: string | null;
}

interface ResidentBuild {
  h3_task?: string | null;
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

/** An MP4 saved by Studio names a GGUF without its ending, and any file without its folder. */
function recipeFile(recipe: RecipeBuild): string {
  const file = recipe.gguf_filename?.trim() ?? "";
  return file && norm(recipe.model_kind) === "gguf" && !/\.gguf$/i.test(file) ? `${file}.gguf` : file;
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
  if (otherH3Mode(recipe, status.h3_task)) return false;
  const file = recipeFile(recipe);
  if (!file) return true;
  if (status.gguf_filename?.trim()) return basename(status.gguf_filename) === basename(file);
  if (kind !== "gguf") return true;
  if (status.gguf_variant?.trim() && variantOf) return norm(variantOf(basename(file))) === norm(status.gguf_variant);
  return true;
}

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

export interface RestoredRecipe<Recipe> {
  recipe: Recipe;
  step: "waiting" | "loading" | "passed";
}

/** Local picks use full paths but record folder + name; cached repos use loadId. */
export function pickRunsRecipe(
  recipe: RecipeBuild,
  id: string,
  filename?: string | null,
  loadId?: string | null,
  h3Task?: string | null,
): boolean {
  if (otherH3Mode(recipe, h3Task)) return false;
  const model = norm(recipe.model);
  const recorded = norm(recipe.gguf_filename);
  const made = norm(recipeFile(recipe));
  if (made && norm(id) === `${model}/${made}`) return true;
  const folderUnknown = made !== "" && !made.includes("/") && !recorded.endsWith(".gguf");
  if (folderUnknown && norm(id).startsWith(`${model}/`) && basename(id) === made) return true;
  if (norm(id) !== model && norm(loadId) !== model) return false;
  const picked = basename(filename ?? (/\.(?:gguf|safetensors)$/i.test(id) ? id : ""));
  if (made && picked) return basename(made) === picked;
  return !recipe.model_kind || (norm(recipe.model_kind) === "gguf") === picked.endsWith(".gguf");
}

/** Advances the recipe; true keeps values. repick: last pick not landed. */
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

export function recipeModelReloadNote(recipe: RecipeBuild, what: "image" | "clip", asksH3Mode = false): string {
  const mode = asksH3Mode ? h3ModeOf(recipe) : null;
  if (mode) {
    return `Pick MiniMax H3 in the model picker and choose “${H3_MODE_NAMES[mode]}” to reproduce this ${what}; the restored precision applies to that load.`;
  }
  const file = recipe.model_kind === "gguf" && recipe.gguf_filename ? `${recipeFile(recipe)} is not loaded. ` : "";
  return `${file}Load it from the model picker to reproduce this ${what}; the restored precision applies to that load.`;
}

export interface PrecisionChoice<T, E> {
  transformerQuant: T;
  textEncoderQuant: E;
}

export interface RestoredPrecision<T, E> {
  recipe: RecipeBuild;
  set: PrecisionChoice<T, E>;
  before: PrecisionChoice<T, E>;
  /** Selects changed since the restore, even if set back to the restored value. */
  chosen?: PrecisionChoice<boolean, boolean>;
}

function changedSinceRestore<T, E>(now: PrecisionChoice<T, E>, { set, chosen }: RestoredPrecision<T, E>): PrecisionChoice<boolean, boolean> {
  return {
    transformerQuant: chosen?.transformerQuant || now.transformerQuant !== set.transformerQuant,
    textEncoderQuant: chosen?.textEncoderQuant || now.textEncoderQuant !== set.textEncoderQuant,
  };
}

export function withChosen<T, E>(now: PrecisionChoice<T, E>, restored: RestoredPrecision<T, E>): RestoredPrecision<T, E> {
  const chosen = changedSinceRestore(now, restored);
  const known = restored.chosen;
  const same = chosen.transformerQuant === !!known?.transformerQuant && chosen.textEncoderQuant === !!known?.textEncoderQuant;
  return same ? restored : { ...restored, chosen };
}

export function precisionBeforeRestore<T, E>(
  now: PrecisionChoice<T, E>,
  restored: RestoredPrecision<T, E> | null,
): PrecisionChoice<T, E> {
  if (!restored) return now;
  const chosen = changedSinceRestore(now, restored);
  return {
    transformerQuant: chosen.transformerQuant ? now.transformerQuant : restored.before.transformerQuant,
    textEncoderQuant: chosen.textEncoderQuant ? now.textEncoderQuant : restored.before.textEncoderQuant,
  };
}

export function restorePrecision<T, E>(
  recipe: RecipeBuild,
  made: PrecisionChoice<T | null, E | null>,
  now: PrecisionChoice<T, E>,
  restored: RestoredPrecision<T, E> | null,
): RestoredPrecision<T, E> {
  const before = precisionBeforeRestore(now, restored);
  return {
    recipe,
    set: {
      transformerQuant: made.transformerQuant ?? before.transformerQuant,
      textEncoderQuant: made.textEncoderQuant ?? before.textEncoderQuant,
    },
    before,
  };
}

export function reseedRestored<T, E>(
  record: PrecisionChoice<T | null, E | null>,
  now: PrecisionChoice<T, E>,
  restored: RestoredPrecision<T, E>,
): { now: PrecisionChoice<T, E>; restored: RestoredPrecision<T, E> } {
  const { before } = restored;
  const chosen = changedSinceRestore(now, restored);
  const transformerQuant = record.transformerQuant ?? before.transformerQuant;
  const textEncoderQuant = record.textEncoderQuant ?? before.textEncoderQuant;
  return {
    now: {
      transformerQuant: chosen.transformerQuant ? (record.transformerQuant ?? now.transformerQuant) : now.transformerQuant,
      textEncoderQuant: chosen.textEncoderQuant ? (record.textEncoderQuant ?? now.textEncoderQuant) : now.textEncoderQuant,
    },
    restored: { ...restored, before: { transformerQuant, textEncoderQuant } },
  };
}

export function precisionForLoad<T, E>(
  now: PrecisionChoice<T, E>,
  restored: RestoredPrecision<T, E> | null,
  id: string,
  filename?: string | null,
  loadId?: string | null,
  h3Task?: string | null,
): PrecisionChoice<T, E> {
  if (!restored || pickRunsRecipe(restored.recipe, id, filename, loadId, h3Task)) return now;
  return precisionBeforeRestore(now, restored);
}
