// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * engine id -> repo id -> accepted? Explicit null = looked up, no opinion (row
 * stays); absent = not looked up yet. The distinction lets completed
 * no-opinion pages settle pagination instead of pending forever.
 */
export type HubEngineVerdicts = Partial<
  Record<string, Record<string, boolean | null>>
>;

/** Sentinel for “no engine facet”: every row stays, verdicts or not. */
export const ANY_ENGINE = "any";

/**
 * Whether a Hub row survives the selected engine (#23159). Only an explicit
 * backend `false` hides the row; no opinion (absent/null) keeps it, so engines
 * that cannot tell cheaply never empty the list. Datasets bypass the facet
 * entirely: a model verdict recorded under the same owner/name must never
 * hide a dataset that shares the id.
 */
export function engineAcceptsRepo(
  verdicts: HubEngineVerdicts | null | undefined,
  engine: string | null | undefined,
  repoId: string,
  isDataset = false,
): boolean {
  if (isDataset || !engine || engine === ANY_ENGINE || !verdicts) return true;
  return verdicts[engine]?.[repoId] !== false;
}

/**
 * Whether every current row has been looked up for the selected engine.
 * A completed lookup counts settled even when the answer is an explicit null
 * (no opinion): presence in the map, not a boolean value, is the signal.
 * While lookups are pending, freshly fetched rows show provisionally, so
 * pagination progress must not be measured on the visible (filtered) count:
 * a rejected page shrinking that count would reset the auto-fill budget and
 * let automatic paging walk the whole listing. Datasets and "Any" settle
 * immediately because the facet does not apply to them.
 */
export function engineVerdictsSettled(
  verdicts: HubEngineVerdicts | null | undefined,
  engine: string | null | undefined,
  repoIds: readonly string[],
  isDataset = false,
): boolean {
  if (isDataset || !engine || engine === ANY_ENGINE) return true;
  const decided = verdicts?.[engine];
  return repoIds.every((id) => id in (decided ?? {}));
}

export interface HubEngineOption {
  value: string;
  label: string;
  installed: boolean;
}

/** Facet options from the engines list: Any, Default (llama.cpp), then each engine. */
export function hubEngineOptions(
  engines: readonly { engine: string; name?: string; installed: boolean }[],
): HubEngineOption[] {
  return engines.map((engine) => ({
    value: engine.engine,
    label: engine.name ?? engine.engine,
    installed: engine.installed,
  }));
}
