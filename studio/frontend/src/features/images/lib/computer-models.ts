// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { buildExternalModelId, parseExternalModelId } from "../../chat/external-providers.ts";
import { REMOTE_UNSLOTH_PROVIDER_TYPE } from "../../chat/provider-types.ts";
import type { ExternalModelOption } from "../../model-picker/components/model-selector/types";
import type { UnreachableComputer } from "./connected-models";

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
  /** Why it lists nothing, in words. */
  problem?: string | null;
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
const LOADED_FIRST = 1_000;
export const NO_MODEL = "No image model is loaded. Pick one to load it there.";

export function loadChoice(providerId: string, modelId: string): string {
  return LOAD_PREFIX + buildExternalModelId(providerId, modelId);
}

export function parseLoadChoice(value: string): { providerId: string; modelId: string } | null {
  return value.startsWith(LOAD_PREFIX) ? parseExternalModelId(value.slice(LOAD_PREFIX.length)) : null;
}

export function findOffer(
  downloaded: readonly ComputerModels[] | null,
  choice: { providerId: string; modelId: string },
): { id: string; label: string } | undefined {
  return downloaded?.find((c) => c.provider_id === choice.providerId)?.models.find((m) => m.id === choice.modelId);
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

/** What each computer without a loaded model says about itself; the models it could load say it better. */
export function computerProblems(
  unreachable: readonly UnreachableComputer[],
  downloaded: readonly ComputerModels[] | null,
): UnreachableComputer[] {
  return unreachable.map((computer) => {
    const there = downloaded?.find((c) => c.provider_id === computer.provider_id);
    const problem = there?.models.length ? NO_MODEL : (there?.problem ?? computer.problem);
    return { ...computer, problem };
  });
}

/** What the model list shows of the connected computers beside their loaded models: the same offers as Run on. */
export function computerRows(
  unreachable: readonly UnreachableComputer[],
  downloaded: readonly ComputerModels[] | null,
): ExternalModelOption[] {
  const row = (computer: { provider_id: string; provider_name: string }) => ({
    providerId: computer.provider_id,
    providerName: computer.provider_name,
    providerType: REMOTE_UNSLOTH_PROVIDER_TYPE,
  });
  const line = (computer: { provider_id: string; provider_name: string }, text: string) => ({
    ...row(computer),
    id: `text:${computer.provider_id}`,
    name: computer.provider_name,
    order: LOADED_FIRST,
    text,
  });
  const offering = (downloaded ?? []).filter((computer) => computer.models.length > 0);
  return [
    ...offering.flatMap((computer) => {
      const note = mayUnloadNote(computer.may_unload);
      return [
        ...(note ? [line(computer, note)] : []),
        ...computer.models.map((model, index) => ({
          ...row(computer),
          id: loadChoice(computer.provider_id, model.id),
          name: model.label,
          description: `Loads on ${computer.provider_name}`,
          order: LOADED_FIRST + 1 + index,
          mark: "Load there",
          offer: true,
        })),
      ];
    }),
    ...computerProblems(unreachable, downloaded)
      .filter((computer) => !offering.some((c) => c.provider_id === computer.provider_id))
      .map((computer) => line(computer, computer.problem)),
  ];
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
