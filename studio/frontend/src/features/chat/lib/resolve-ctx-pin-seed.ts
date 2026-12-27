// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface CtxPinSeed {
  customContextLength?: number | null;
  loadedCustomContextLength?: number | null;
}

const CLEAR: CtxPinSeed = {
  customContextLength: null,
  loadedCustomContextLength: null,
};

/** An echo may be auto's n_ctx, not a pin. */
export function resolveCtxPinSeed(options: {
  incoming: number | null | undefined;
  isGguf: boolean;
  isMlx?: boolean;
  isStrata?: boolean;
  seedLoadParams: boolean;
  modelChanged: boolean;
  remembered: number | null;
  gpuMemoryMode?: "auto" | "manual" | null;
  gpuLayers?: number | null;
  loadedPin?: number | null;
}): CtxPinSeed {
  const {
    incoming,
    isGguf,
    isMlx,
    isStrata,
    seedLoadParams,
    modelChanged,
    remembered,
    gpuMemoryMode,
    gpuLayers,
    loadedPin,
  } = options;
  // Mid-load status is the old model's.
  if (!seedLoadParams) return {};
  if (!isGguf && !isStrata) return CLEAR;
  if (incoming === undefined) {
    return modelChanged ? CLEAR : {};
  }
  if (isStrata) {
    const pin = incoming && incoming > 0 ? incoming : null;
    return !modelChanged && (loadedPin ?? null) === pin
      ? {}
      : { customContextLength: pin, loadedCustomContextLength: pin };
  }
  if (incoming === null || !(incoming > 0)) return CLEAR;
  if (isMlx) {
    return { customContextLength: incoming, loadedCustomContextLength: incoming };
  }
  if (gpuMemoryMode === "manual" && gpuLayers != null && gpuLayers < 0) {
    return { customContextLength: incoming, loadedCustomContextLength: incoming };
  }
  if (!modelChanged) {
    return loadedPin != null && loadedPin !== incoming ? CLEAR : {};
  }
  return remembered != null && remembered > 0 && remembered === incoming
    ? {
        customContextLength: remembered,
        loadedCustomContextLength: remembered,
      }
    : CLEAR;
}
