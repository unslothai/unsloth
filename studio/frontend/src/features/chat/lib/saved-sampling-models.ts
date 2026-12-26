// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { modelIdsMatch } from "../../hub/lib/model-identity.ts";
import type { SavedSampling } from "./sampling-memory";

const savedByModel = new Map<string, SavedSampling | null | undefined>();

export function noteSavedSampling(modelId: string, saved: SavedSampling | null | undefined): void {
  savedByModel.set(modelId, saved);
}

/** Undefined after a failed read: what the user saved is then unknown. */
export function knownSavedSampling(modelId: string): SavedSampling | null | undefined {
  if (savedByModel.has(modelId)) return savedByModel.get(modelId);
  const alias = [...savedByModel].find(([id]) => modelIdsMatch(id, modelId));
  return alias ? alias[1] : null;
}
