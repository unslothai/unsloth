// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const GGUF_SPLIT_SUFFIX = /-\d{3,}-of-\d{3,}(?=\.gguf$)/i;

function normalizeGgufFilename(filename: string): string {
  return filename
    .trim()
    .replace(/\\/g, "/")
    .replace(GGUF_SPLIT_SUFFIX, "")
    .toLowerCase();
}

export function ggufFilenamesMatch(
  left: string | null | undefined,
  right: string | null | undefined,
): boolean {
  if (!(left && right)) return false;
  return normalizeGgufFilename(left) === normalizeGgufFilename(right);
}

export function ggufSelectionOverrideMatchesIntent(
  preferredFile: string | null | undefined,
  preferredFileIntent: number,
  selectedPreferredFile: string | null | undefined,
  selectedPreferredFileIntent: number | undefined,
): boolean {
  return (
    !preferredFile ||
    (selectedPreferredFile === preferredFile &&
      selectedPreferredFileIntent === preferredFileIntent)
  );
}

/** Standalone lookup-table files published with the native Qwen4 Strata packs. */
export function isStrataPleTable(path?: string | null): boolean {
  return /(?:^|[/\\])Qwen4-35B-A3B-PLE-(?:Q4|Q8_0)\.gguf$/i.test(path ?? "");
}

export const STRATA_PLE_DESCRIPTION =
  "Companion lookup table for a Qwen4 Strata model. It cannot run on its own.";
