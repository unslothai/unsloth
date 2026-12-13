// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** engine id -> repo id -> accepted? (absent = the engine has no opinion). */
export type HubEngineVerdicts = Partial<Record<string, Record<string, boolean>>>;

/** Sentinel for “no engine facet”: every row stays, verdicts or not. */
export const ANY_ENGINE = "any";

/**
 * Whether a Hub row survives the selected engine (#23159). Only an explicit
 * backend `false` hides the row; no opinion (absent/null) keeps it, so engines
 * that cannot tell cheaply never empty the list.
 */
export function engineAcceptsRepo(
  verdicts: HubEngineVerdicts | null | undefined,
  engine: string | null | undefined,
  repoId: string,
): boolean {
  if (!engine || engine === ANY_ENGINE || !verdicts) return true;
  return verdicts[engine]?.[repoId] !== false;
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
