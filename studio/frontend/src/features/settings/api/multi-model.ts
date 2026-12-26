// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import {
  AUTO_SWITCH_UPDATED_EVENT,
  loadOpenAIAutoSwitchSettings,
  updateOpenAIAutoSwitchSettings,
} from "./openai-auto-switch";

export async function loadMultiModelEnabled(
  fallbackMessage: string,
): Promise<boolean> {
  const res = await authFetch("/api/settings/multi-model");
  if (!res.ok) {
    throw new Error(await readFastApiError(res, fallbackMessage));
  }
  return Boolean((await res.json()).enabled);
}

export const MULTI_MODEL_MODES = ["off", "fit", "always"] as const;
export type MultiModelMode = (typeof MULTI_MODEL_MODES)[number];

export function isMultiModelMode(value: unknown): value is MultiModelMode {
  return (MULTI_MODEL_MODES as readonly unknown[]).includes(value);
}

export function normaliseMultiModelMode(json: unknown): MultiModelMode {
  const body = (json ?? {}) as { mode?: unknown; enabled?: unknown };
  if (isMultiModelMode(body.mode)) {
    return body.mode;
  }
  // Older backends and unknown modes use the enabled bool.
  return body.enabled === true ? "fit" : "off";
}

export const keepsModelsLoaded = (mode: MultiModelMode): boolean =>
  mode !== "off";

export async function loadMultiModelMode(
  fallbackMessage: string,
): Promise<MultiModelMode> {
  const res = await authFetch("/api/settings/multi-model");
  if (!res.ok) {
    throw new Error(await readFastApiError(res, fallbackMessage));
  }
  return normaliseMultiModelMode(await res.json());
}

export async function updateMultiModelMode(
  mode: MultiModelMode,
  fallbackMessage: string,
): Promise<MultiModelMode> {
  const res = await authFetch("/api/settings/multi-model", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode }),
  });
  if (!res.ok) {
    throw new Error(await readFastApiError(res, fallbackMessage));
  }
  return normaliseMultiModelMode(await res.json());
}

/** Keeps the user's download-missing and idle timer settings. */
export async function enableSwitchingForMultiModel(): Promise<void> {
  const current = await loadOpenAIAutoSwitchSettings();
  if (current.enabled && current.mediaAutoSwitchModel) return;
  await updateOpenAIAutoSwitchSettings({
    enabled: true,
    mediaAutoSwitchModel: true,
  });
  window.dispatchEvent(new Event(AUTO_SWITCH_UPDATED_EVENT));
}
