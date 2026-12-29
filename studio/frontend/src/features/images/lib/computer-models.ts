// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { buildExternalModelId, parseExternalModelId } from "../../chat/external-providers.ts";

export interface ReplacedModel {
  kind: string;
  model: string;
}

/** What another computer running Unsloth has downloaded, but not loaded. */
export interface ComputerModels {
  provider_id: string;
  provider_name: string;
  models: { id: string; label: string }[];
  may_unload: ReplacedModel[];
}

export interface ComputerLoad {
  /** null until this Unsloth has taken the order */
  load_id: string | null;
  provider_id: string;
  model: string;
  label: string;
  phase: "loading" | "ready" | "error" | "cancelled";
  fraction: number | null;
  message: string | null;
  error: string | null;
}

const LOAD_PREFIX = "load:";

export function loadChoice(providerId: string, modelId: string): string {
  return LOAD_PREFIX + buildExternalModelId(providerId, modelId);
}

export function parseLoadChoice(value: string): { providerId: string; modelId: string } | null {
  return value.startsWith(LOAD_PREFIX) ? parseExternalModelId(value.slice(LOAD_PREFIX.length)) : null;
}

function named({ kind, model }: ReplacedModel): string {
  const what = kind === "image" ? "image model" : `${kind} model`;
  return model ? `the ${what} ${model}` : `its ${what}`;
}

export function mayUnloadNote(models: readonly ReplacedModel[]): string | null {
  if (models.length === 0) return null;
  const names = models.map(named);
  const last = names.pop();
  return `Loading a model there can unload ${names.length > 0 ? `${names.join(", ")} and ` : ""}${last}.`;
}

export function loadingLine(load: ComputerLoad, name: string): string {
  if (load.message) return load.message;
  const done = load.fraction === null ? "" : ` ${Math.round(load.fraction * 100)}%`;
  return `Loading ${load.label} on ${name}…${done}`;
}

/** The pick a load was started for: while it runs, nothing may be drawn with another model instead. */
export function isLoadPick(load: ComputerLoad | null, picked: string | null): boolean {
  if (!load || !picked) return false;
  const parsed = parseExternalModelId(picked);
  return parsed?.providerId === load.provider_id && parsed.modelId === load.model;
}
