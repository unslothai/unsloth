// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function hasGgufSource(x: {
  ggufVariant?: string;
  nativePathToken?: string;
  isGguf?: boolean;
}): boolean {
  return (
    x.ggufVariant != null || x.nativePathToken != null || x.isGguf === true
  );
}

export function isLocalModelPath(id: string): boolean {
  return /^(\/|\.{1,2}[\\/]|~[\\/]|[A-Za-z]:[\\/]|\\\\)/.test(id);
}

export function isDownloadableHubRepo(x: {
  id: string;
  source?: string;
  isLora?: boolean;
  ggufVariant?: string;
  nativePathToken?: string;
  isGguf?: boolean;
}): boolean {
  return (
    x.source === "hub" &&
    !hasGgufSource(x) &&
    x.isLora !== true &&
    x.nativePathToken == null &&
    !isLocalModelPath(x.id)
  );
}

/** Callers that cannot prove a Hub pick is missing must leave `source` unset. */
export function wantsDownloadManagerStaging(x: {
  id: string;
  source?: string;
  isLora?: boolean;
  ggufVariant?: string;
  nativePathToken?: string;
  isGguf?: boolean;
  isDownloaded?: boolean;
}): boolean {
  if (x.isDownloaded) return false;
  return isDownloadableHubRepo(x) || (x.source === "hub" && hasGgufSource(x));
}

const samePrecision = (a: string | null | undefined, b: string | null | undefined) =>
  (a ?? "").toUpperCase() === (b ?? "").toUpperCase();

/** Whether the pick can ask for a standalone Engram table at all: a Hub quant, not a path or adapter. */
export function engramSwitchCandidate(
  x: { id: string; ggufVariant?: string; nativePathToken?: string; isLora?: boolean },
  engramPrecision: string | null | undefined,
): boolean {
  return Boolean(
    engramPrecision &&
      x.ggufVariant &&
      x.nativePathToken == null &&
      x.isLora !== true &&
      !isLocalModelPath(x.id),
  );
}

/**
 * A standalone Engram table this load asks for that is not on disk yet. Such a switch goes through the
 * download manager like a fresh pick (Downloads entry, cancel, Xet retry, HTTP fallback), not inside
 * the load. `variant` is the quant's listing row; null (unlisted or unreachable) leaves the load alone.
 */
export function engramTableNeedsDownload(
  x: { id: string; ggufVariant?: string; nativePathToken?: string; isLora?: boolean },
  engramPrecision: string | null | undefined,
  variant: { engram_precision?: string | null; engram_ready?: string[] } | null | undefined,
): boolean {
  if (!engramSwitchCandidate(x, engramPrecision) || !variant?.engram_precision) return false;
  if (samePrecision(engramPrecision, variant.engram_precision)) return false;
  return !(variant.engram_ready ?? []).some((p) => samePrecision(p, engramPrecision));
}
