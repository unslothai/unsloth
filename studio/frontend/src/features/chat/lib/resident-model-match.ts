// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- no React from the hub barrel
import {
  ggufVariantsMatch,
  isHfCacheSnapshotPath,
  isStandaloneGgufPath,
  modelIdsMatch,
  residentModelIdMatches,
  withoutNamedQuant,
} from "@/features/hub/lib/model-identity";

export type ModelPickNames = {
  id: string;
  loadPath?: string | null;
  ggufVariant?: string | null;
};

export type ResidentModelStatus = {
  active_model?: string | null;
  native_load_id?: string | null;
  model_identifier?: string | null;
  gguf_variant?: string | null;
};

function variantMatchesPick(
  variant: string | null | undefined,
  pick: ModelPickNames,
): boolean {
  if (!pick.ggufVariant && isStandaloneGgufPath(pick.loadPath ?? pick.id)) {
    return true;
  }
  return ggufVariantsMatch(variant, pick.ggufVariant);
}

export function checkpointMatchesPick(
  checkpoint: string | null | undefined,
  variant: string | null | undefined,
  pick: ModelPickNames,
): boolean {
  return (
    modelIdsMatch(checkpoint, pick.id) && variantMatchesPick(variant, pick)
  );
}

export function residentModelMatchesPick(
  status: ResidentModelStatus,
  pick: ModelPickNames,
): boolean {
  if (!status.active_model) {
    return false;
  }
  if (!variantMatchesPick(status.gguf_variant, pick)) {
    return false;
  }
  if (status.model_identifier) {
    return modelIdsMatch(
      withoutNamedQuant(status.model_identifier, status.gguf_variant),
      pick.loadPath ?? pick.id,
    );
  }
  const loadName = pick.loadPath ?? pick.id;
  if (status.native_load_id && loadName === status.native_load_id) return true;
  if (modelIdsMatch(status.active_model, loadName)) {
    return true;
  }
  if (isHfCacheSnapshotPath(loadName)) {
    return false;
  }
  return residentModelIdMatches(status.active_model, pick.id, pick.loadPath);
}

/** Whether any loaded model is the pick, under its id or its load path. */
export function pickIsLoaded(
  status: ResidentModelStatus | undefined,
  loaded: readonly { id: string; quant?: string | null; checkpoint?: string }[],
  pick: ModelPickNames,
): boolean {
  const names = [pick, { ...pick, loadPath: null }];
  return names.some(
    (name) =>
      (status !== undefined && residentModelMatchesPick(status, name)) ||
      loaded.some((m) => {
        const running = m.checkpoint ?? m.id;
        return (
          modelIdsMatch(
            withoutNamedQuant(running, m.quant),
            name.loadPath ?? name.id,
          ) &&
          // The quant of a model that was just found is still being read.
          (m.quant === undefined || variantMatchesPick(m.quant, name))
        );
      }),
  );
}
