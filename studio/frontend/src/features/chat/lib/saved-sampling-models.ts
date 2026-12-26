// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { modelIdsMatch } from "../../hub/lib/model-identity.ts";
import type { SavedSampling } from "./sampling-memory";

const savedByModel = new Map<string, SavedSampling | null>();

export function noteSavedSampling(modelId: string, saved: SavedSampling | null): void {
  savedByModel.set(modelId, saved);
}

/** What the user saved with "Remember for this model", as far as this page has read it. */
export function knownSavedSampling(modelId: string): SavedSampling | null | undefined {
  if (savedByModel.has(modelId)) return savedByModel.get(modelId);
  return [...savedByModel].find(([id]) => modelIdsMatch(id, modelId))?.[1];
}
