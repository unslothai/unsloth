// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTranslationHeldSlot } from "../../../lib/translation-models.ts";
import { ggufVariantsMatch, modelIdsMatch } from "./model-identity.ts";

export interface ResidentAdoptionState {
  checkpoint: string | null;
  checkpointIsExternal: boolean;
  activeGgufVariant: string | null;
  /** Null once evicted, undefined when not yet known. */
  residentCheckpoint: string | null | undefined;
  modelLoading: boolean;
  idleUnloadArmed: boolean;
}

export interface ResidentStatusFacts {
  checkpointId: string | null;
  ggufVariant: string | null;
  speechOnly?: boolean;
}

export interface ResidentAdoptionActions {
  setCheckpoint: (checkpointId: string, ggufVariant: string | null) => void;
  clearCheckpoint?: () => void;
  markEvicted?: () => void;
  applyStatus: (previous: {
    checkpoint: string | null;
    ggufVariant: string | null;
  }) => void;
}

export function adoptResidentModelStatus(
  status: ResidentStatusFacts,
  state: ResidentAdoptionState,
  actions: ResidentAdoptionActions,
): boolean {
  const { checkpointId } = status;
  if (state.checkpointIsExternal) {
    return false;
  }
  if (state.modelLoading) {
    return false;
  }
  if (isTranslationHeldSlot(checkpointId, state.checkpoint)) {
    if (state.checkpoint && state.residentCheckpoint) {
      actions.clearCheckpoint?.();
      return true;
    }
    actions.markEvicted?.();
    return false;
  }
  if (!checkpointId) {
    if (state.idleUnloadArmed && !status.speechOnly) {
      return false;
    }
    if (state.checkpoint) {
      actions.clearCheckpoint?.();
      return true;
    }
    return false;
  }
  const previous = {
    checkpoint: state.checkpoint,
    ggufVariant: state.activeGgufVariant,
  };
  const alreadyPinned =
    modelIdsMatch(previous.checkpoint, checkpointId) &&
    ggufVariantsMatch(previous.ggufVariant, status.ggufVariant);
  if (!alreadyPinned) {
    actions.setCheckpoint(checkpointId, status.ggufVariant);
  }
  // Rehydrated checkpoints lack launch settings.
  actions.applyStatus(previous);
  return true;
}
