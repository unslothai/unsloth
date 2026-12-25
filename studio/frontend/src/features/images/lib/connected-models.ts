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

export function billingNote(model: Pick<ConnectedImageModel, "provider_name">): string {
  return `Your prompt and images go to ${model.provider_name}, which bills your account for each image.`;
}
