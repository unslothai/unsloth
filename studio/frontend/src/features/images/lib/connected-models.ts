// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { buildExternalModelId, parseExternalModelId } from "../../chat/external-providers.ts";
import type { DiffusionConditioning } from "../api";

export interface ConnectedImageChoice {
  field: string;
  label: string;
  options: string[];
  default: string;
  hint?: string;
}

export interface RemoteImageModel {
  family: string | null;
  workflows: string[];
  defaults: { steps: number; guidance: number; width: number; height: number };
  conditioning: DiffusionConditioning;
  supports_negative_prompt: boolean;
  negative_prompt_min_guidance: number | null;
  supports_guidance: boolean;
  supports_inpaint_only_masked: boolean;
  prompt_hint?: string | null;
}

export interface UnreachableComputer {
  provider_id: string;
  provider_name: string;
  problem: string;
}

export interface ConnectedImageModel {
  provider_id: string;
  provider_name: string;
  provider_type: string;
  id: string;
  label: string;
  note: string;
  max_images: number;
  max_inputs: number;
  choices: ConnectedImageChoice[];
  size_limits?: { multiple: number; max_side: number; max_pixels: number; min_pixels?: number } | null;
  remote?: RemoteImageModel | null;
}

export function connectedModelId(model: Pick<ConnectedImageModel, "provider_id" | "id">): string {
  return buildExternalModelId(model.provider_id, model.id);
}

export function findConnectedModel(
  models: readonly ConnectedImageModel[],
  id: string | null | undefined,
): ConnectedImageModel | null {
  const parsed = id ? parseExternalModelId(id) : null;
  if (!parsed) return null;
  return models.find((m) => m.provider_id === parsed.providerId && m.id === parsed.modelId) ?? null;
}

/** Never another account's connection: a picture without a known one keeps the current pick, or the only match. */
export function connectionForRestore(
  models: readonly ConnectedImageModel[],
  image: { model?: string | null; provider_id?: string | null },
  current: string | null | undefined,
  /** A file can come from another install, whose connection ids mean nothing here. */
  fromFile = false,
): ConnectedImageModel | null {
  const offering = models.filter((m) => m.id === image.model);
  const known = !fromFile || models.some((m) => m.provider_id === image.provider_id);
  if (image.provider_id && known) return offering.find((m) => m.provider_id === image.provider_id) ?? null;
  return findConnectedModel(offering, current) ?? (offering.length === 1 ? offering[0] : null);
}

export function connectedConditioning(model: ConnectedImageModel | null): DiffusionConditioning | null {
  if (!model) return null;
  if (model.remote) return model.remote.conditioning;
  return {
    max_condition_images: model.max_inputs,
    multi_image_edit: model.max_inputs > 1,
    dimension_multiple: model.size_limits?.multiple ?? 0,
    max_output_side: model.size_limits?.max_side ?? 0,
    max_output_pixels: model.size_limits?.max_pixels ?? 0,
    min_output_pixels: model.size_limits?.min_pixels ?? 0,
    alpha: false,
    reference_resolutions: [],
    unified_edit: false,
    localized_edit_modes: [],
  };
}

export function connectedChoiceValues(
  model: ConnectedImageModel | null,
  kept: Readonly<Record<string, string>>,
): Record<string, string> {
  return Object.fromEntries(
    (model?.choices ?? []).map((choice) => {
      const value = kept[choice.field];
      return [choice.field, choice.options.includes(value) ? value : choice.default];
    }),
  );
}

/** Sent only when set away from the defaults, so a new default on the server applies. */
export function connectionOptionsField(
  model: ConnectedImageModel | null,
  kept: Readonly<Record<string, string>>,
): { connection_options?: Record<string, string> } {
  const values = connectedChoiceValues(model, kept);
  const changed = Object.fromEntries(
    (model?.choices ?? []).filter((c) => values[c.field] !== c.default).map((c) => [c.field, values[c.field]]),
  );
  return Object.keys(changed).length > 0 ? { connection_options: changed } : {};
}

const OPTION_LABELS: Readonly<Record<string, string>> = { xhigh: "Extra high" };

export function choiceOptionLabel(option: string): string {
  return OPTION_LABELS[option] ?? option.charAt(0).toUpperCase() + option.slice(1);
}

export interface ImageConnections {
  models: ConnectedImageModel[];
  unreachable: UnreachableComputer[];
  /** Connections that have not answered yet; null before the first answer. */
  checking: string[] | null;
}

/** A computer still being asked keeps its last answer: without it Generate would run on this one. */
export function keptWhileChecking(
  before: ImageConnections,
  next: ImageConnections,
  checking: readonly string[],
): ImageConnections {
  const asked = (row: { provider_id: string }) => checking.includes(row.provider_id);
  const models = before.models.filter(asked);
  const unreachable = before.unreachable.filter(asked);
  const kept = new Set([...models, ...unreachable].map((row) => row.provider_id));
  return {
    models: [...next.models, ...models],
    unreachable: [...next.unreachable, ...unreachable],
    checking: checking.filter((id) => !kept.has(id)),
  };
}

/** A pick not yet confirmed by its connection, as after a reload. Nothing may run elsewhere meanwhile. */
export function pickUnconfirmed(connections: ImageConnections, picked: string | null): boolean {
  const providerId = picked ? parseExternalModelId(picked)?.providerId : null;
  if (!providerId || findConnectedModel(connections.models, picked) || lostComputer(connections.unreachable, picked))
    return false;
  return connections.checking === null || connections.checking.includes(providerId);
}

/** What "Connected" opens: the last pick, that connection's current model, or that computer even while it is off,
 *  rather than whichever billed provider comes first. */
export function connectionToOpen(
  options: readonly { id: string; providerId: string }[],
  unreachable: readonly UnreachableComputer[],
  last: string | null,
): string | null {
  const providerId = last ? parseExternalModelId(last)?.providerId : null;
  if (options.some((option) => option.id === last)) return last;
  const same = options.find((option) => option.providerId === providerId);
  if (same) return same.id;
  if (lostComputer(unreachable, last)) return last;
  return options[0]?.id ?? null;
}

/** The picked computer when it cannot draw now: running here instead would be a surprise. */
export function lostComputer(
  unreachable: readonly UnreachableComputer[],
  picked: string | null,
): UnreachableComputer | null {
  const providerId = picked ? parseExternalModelId(picked)?.providerId : null;
  return unreachable.find((computer) => computer.provider_id === providerId) ?? null;
}

export function replacedOnComputer(
  models: readonly ConnectedImageModel[],
  picked: string | null,
): ConnectedImageModel | null {
  const parsed = picked ? parseExternalModelId(picked) : null;
  if (!parsed || findConnectedModel(models, picked)) return null;
  return models.find((model) => model.remote && model.provider_id === parsed.providerId) ?? null;
}

export function runNote(model: ConnectedImageModel): string {
  if (model.remote)
    return `Runs on ${model.provider_name}. Your prompt and images are sent to that computer.`;
  return `${model.note} ${billingNote(model)}`;
}

function billingNote(model: Pick<ConnectedImageModel, "provider_name">): string {
  return `Your prompt and images go to ${model.provider_name}, which bills your account for each image.`;
}
