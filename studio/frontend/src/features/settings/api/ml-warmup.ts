// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

export const ML_WARMUP_FEATURES = [
  "hardware",
  "text",
  "datasets",
  "media",
  "quantization",
] as const;

export type MlWarmupFeature = (typeof ML_WARMUP_FEATURES)[number];

export type MlWarmupSettings = {
  features: MlWarmupFeature[];
  effectiveFeatures: MlWarmupFeature[];
  /** On without having been selected. */
  automaticFeatures: MlWarmupFeature[];
  disabledByEnv: boolean;
};

type ApiMlWarmupSettings = {
  features: MlWarmupFeature[];
  effective_features: MlWarmupFeature[];
  automatic_features?: MlWarmupFeature[];
  disabled_by_env: boolean;
};

function fromApi(settings: ApiMlWarmupSettings): MlWarmupSettings {
  return {
    features: settings.features,
    effectiveFeatures: settings.effective_features,
    automaticFeatures: settings.automatic_features ?? [],
    disabledByEnv: settings.disabled_by_env,
  };
}

export async function loadMlWarmupSettings(): Promise<MlWarmupSettings> {
  const res = await authFetch("/api/settings/ml-warmup");
  if (!res.ok) {
    throw new Error(
      await readFastApiError(res, "Failed to load startup warmup settings"),
    );
  }
  return fromApi(await res.json());
}

export async function updateMlWarmupSettings(
  features: readonly MlWarmupFeature[],
  keepMediaAutomatic = false,
): Promise<MlWarmupSettings> {
  const res = await authFetch("/api/settings/ml-warmup", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      features,
      ...(keepMediaAutomatic && { keep_media_automatic: true }),
    }),
  });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(res, "Failed to save startup warmup settings"),
    );
  }
  return fromApi(await res.json());
}

export function updateWarmupSelection(
  selected: readonly MlWarmupFeature[],
  feature: MlWarmupFeature,
  enabled: boolean,
): MlWarmupFeature[] {
  const next = new Set(selected);
  if (enabled) next.add(feature);
  else next.delete(feature);
  return ML_WARMUP_FEATURES.filter((item) => next.has(item));
}

/** Media that is on by itself stays so while another option changes; its own switch ends it. */
export function keepsMediaAutomatic(
  settings: Pick<MlWarmupSettings, "automaticFeatures">,
  changed: MlWarmupFeature,
): boolean {
  return changed !== "media" && settings.automaticFeatures.includes("media");
}

export function hardwareWarmupRequired(features: readonly MlWarmupFeature[]): boolean {
  return features.some(
    (feature) => feature === "text" || feature === "media" || feature === "quantization",
  );
}
