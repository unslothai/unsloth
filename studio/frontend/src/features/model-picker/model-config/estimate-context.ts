// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The load's pin or 0, not shown or resident context. Keep import-free. */
export function resolveEstimateContext(contextPin: number | null): number {
  return contextPin && contextPin > 0 ? contextPin : 0;
}

export function fixedLayerContextPin({
  isGguf,
  gpuMemoryMode,
  gpuLayers,
  customContextLength,
  activeLoadedContext,
}: {
  isGguf: boolean;
  gpuMemoryMode: "auto" | "manual";
  gpuLayers: number | null | undefined;
  customContextLength: number | null | undefined;
  activeLoadedContext: number | null | undefined;
}): number | null {
  const fixedLayers = gpuMemoryMode === "manual" && gpuLayers != null && gpuLayers >= 0;
  return isGguf &&
    fixedLayers &&
    customContextLength == null &&
    activeLoadedContext != null &&
    activeLoadedContext > 0
    ? activeLoadedContext
    : null;
}

export function autoContextQuote({
  atBaseline,
  activeLoadedContext,
  fixedLayerPin,
}: {
  atBaseline: boolean;
  activeLoadedContext: number | null;
  fixedLayerPin: number | null;
}): { loaded: number | null; refits: number | null } {
  const loaded = atBaseline ? activeLoadedContext : fixedLayerPin;
  return { loaded, refits: loaded == null ? activeLoadedContext : null };
}

export function resolveMlxServedWindow(
  loadedContext: number | null,
  fittedContext: number | null,
  nativeWindow: number | null,
): number | null {
  return fittedContext ?? loadedContext ?? nativeWindow;
}

/** Hash so React keys omit the token. */
export function resolveTokenIdentity(
  token: string | null | undefined,
): string {
  if (!token) return "";
  let hash = 5381;
  for (let i = 0; i < token.length; i++) {
    hash = ((hash << 5) + hash + token.charCodeAt(i)) | 0;
  }
  return (hash >>> 0).toString(36);
}

export function resolveEstimateSourceIdentity(
  modelPath: string,
  ggufVariant: string | null | undefined,
  tokenIdentity: string,
  nativePathToken: string | null | undefined,
): string {
  return JSON.stringify([
    modelPath,
    ggufVariant ?? null,
    tokenIdentity,
    nativePathToken ?? null,
  ]);
}

export function shouldRequestMemoryEstimate(opts: {
  isGguf: boolean;
  isAppleUnifiedMemory: boolean;
  classifiedIsDiffusion: boolean | undefined;
  /** vLLM or SGLang picked: the MLX planner would price a load that does not happen. */
  managedEngine: boolean;
}): boolean {
  const { isGguf, isAppleUnifiedMemory, classifiedIsDiffusion, managedEngine } = opts;
  if (isGguf) return classifiedIsDiffusion === false;
  return isAppleUnifiedMemory && !managedEngine && classifiedIsDiffusion !== true;
}
