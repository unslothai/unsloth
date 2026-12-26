// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function carriesOverSeed(
  adopt: boolean,
  persistedGeneration: number | undefined,
  probedGeneration: number | undefined,
): boolean {
  if (!adopt) return false;
  if (!Number.isSafeInteger(probedGeneration) || persistedGeneration === undefined) return true;
  return persistedGeneration === probedGeneration;
}

export function seededMeasuredTransfer(
  carryOverSeed: boolean,
  persistedMeasuredTransfer: boolean | undefined,
): boolean | undefined {
  return carryOverSeed ? persistedMeasuredTransfer : undefined;
}

export function idleProbeVerdict(
  downloadedBytes: number,
  cachePath: string | null | undefined,
  targetPresent?: boolean | null,
  cacheMeasured?: boolean,
): "active" | "gone" {
  if (cacheMeasured === false) return "active";
  if (targetPresent === false) return "gone";
  if (downloadedBytes > 0) return "active";
  // GGUF omits nulls: measured with no cache_path is gone.
  if (cacheMeasured === true) return cachePath == null ? "gone" : "active";
  return cachePath === null ? "gone" : "active";
}
