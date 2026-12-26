// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Mirrors backend _CANONICAL_SPEC_MODES. */
export const SPECULATIVE_TYPES = [
  "auto",
  "mtp",
  "dspark",
  "dflash",
  "ngram",
  "mtp+ngram",
  "off",
] as const;

export const SPECULATIVE_TYPE_LABELS: Record<
  (typeof SPECULATIVE_TYPES)[number],
  string
> = {
  auto: "Auto",
  mtp: "MTP",
  dspark: "DSpark",
  dflash: "DFlash",
  ngram: "Ngram",
  "mtp+ngram": "MTP+Ngram",
  off: "Off",
};

export const MLX_ONLY_SPEC_TYPES = ["eagle3"] as const;

export const MLX_SPECULATIVE_TYPES = [
  "auto",
  "mtp",
  "dflash",
  "dspark",
  "eagle3",
  "ngram",
  "off",
] as const;

export interface MlxDrafter {
  repo: string;
  kind: string;
  named: boolean;
}

export function mlxDrafterChoices(
  drafters: readonly MlxDrafter[],
  mode: string,
  selected: string | null,
): [string, string][] {
  const choices = drafters
    .filter((drafter) => mode === "auto" || drafter.kind === mode)
    .map((drafter): [string, string] => [
      drafter.repo,
      drafter.named ? drafter.repo : `${drafter.repo} (same architecture)`,
    ]);
  return selected != null && !choices.some(([repo]) => repo === selected)
    ? [[selected, selected], ...choices]
    : choices;
}

export function mlxSpeculativeMode(mode: string): string {
  return mode === "mtp+ngram" ? "mtp" : mode;
}

/** Mirrors openai_auto_switch_settings.py. */
export const DRAFT_N_MAX_SPEC_TYPES: ReadonlySet<string> = new Set([
  "mtp",
  "mtp+ngram",
  "dspark",
  "dflash",
  ...MLX_ONLY_SPEC_TYPES,
]);

export const DRAFTER_MODEL_SPEC_TYPES: ReadonlySet<string> = new Set([
  ...DRAFT_N_MAX_SPEC_TYPES,
  "auto",
]);

export function resolveSpeculativeType(
  chosen: string | null,
  standing: string,
  isMlx: boolean,
): string {
  return chosen ?? (isMlx && standing === "ngram" ? "auto" : standing);
}

export const SEPARATE_DRAFT_MODEL_SPEC_TYPES: ReadonlySet<string> = new Set([
  "dspark",
  "dflash",
]);

/** drafterKinds null: the repo's files are not known, so nothing is ruled out. */
export function lacksDrafter(
  mode: string,
  drafterKinds: readonly string[] | null,
): boolean {
  return (
    drafterKinds != null &&
    SEPARATE_DRAFT_MODEL_SPEC_TYPES.has(mode) &&
    !drafterKinds.includes(mode)
  );
}

export function offeredSpeculativeTypes(
  drafterKinds: readonly string[] | null,
  selected: string,
): (typeof SPECULATIVE_TYPES)[number][] {
  return SPECULATIVE_TYPES.filter(
    (mode) => mode === selected || !lacksDrafter(mode, drafterKinds),
  );
}
