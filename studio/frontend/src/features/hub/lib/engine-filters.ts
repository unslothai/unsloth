// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** engine id -> repo id -> accepted? (absent = the engine has no opinion). */
export type HubEngineVerdicts = Partial<Record<string, Record<string, boolean>>>;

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
 * Whether every current row already has a verdict for the selected engine.
 * While verdicts are pending, freshly fetched rows show provisionally, so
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
  return repoIds.every((id) => decided?.[id] !== undefined);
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
