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

/** Both rows of an MTP pair point to the standard build of the same checkpoint. */
export function standardGgufBuilds(
  variants: readonly { filename: string; quant: string }[],
): Map<string, string> {
  const byFilename = new Map(
    variants.map((variant) => [normalizeGgufFilename(variant.filename), variant]),
  );
  const pairs = new Map<string, string>();
  for (const [name, mtp] of byFilename) {
    if (!name.endsWith("-mtp.gguf")) continue;
    const standard = byFilename.get(name.replace(/-mtp\.gguf$/, ".gguf"));
    if (standard) {
      pairs.set(mtp.filename, standard.quant);
      pairs.set(standard.filename, standard.quant);
    }
  }
  return pairs;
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

export const STRATA_PLE_DESCRIPTION =
  "Companion lookup table for a Qwen4 Strata model. It cannot run on its own.";
