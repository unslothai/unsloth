// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const FAST_CFG_INTERVAL_END = 0.8;

export const FAST_CFG_STORAGE_KEY = "unsloth_images_fast_cfg";

export const FAST_CFG_HINT =
  "Lossy speed-up: skips the unconditional (negative prompt) pass for the last 20% of the steps, about 10% faster " +
  "on FLUX.3 Klein base. Images change slightly; off keeps full CFG.";

export function fastCfgAvailable(
  status: { loaded?: boolean; supports_cfg_interval?: boolean } | null | undefined,
  guidance: number,
  external = false,
): boolean {
  return !external && status?.loaded === true && status.supports_cfg_interval === true && guidance > 1;
}

function intervalOf(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value > 0 && value < 1 ? value : undefined;
}

export function fastCfgRequestFields(
  available: boolean,
  on: boolean,
  end?: number | null,
): { cfg_interval_end?: number } {
  return available && on ? { cfg_interval_end: intervalOf(end) ?? FAST_CFG_INTERVAL_END } : {};
}

export function fastCfgFromRecipe(r: { cfg_interval_end?: unknown }): boolean {
  return intervalOf(r.cfg_interval_end) !== undefined;
}

/** Recorded Fast CFG stop; null means off, or the preset if the switch is turned on by hand. */
export function fastCfgEndFromRecipe(r: { cfg_interval_end?: unknown }): number | null {
  return intervalOf(r.cfg_interval_end) ?? null;
}

export function fastCfgNotApplied(value: unknown, supported: boolean): string[] {
  const end = intervalOf(value);
  return end !== undefined && !supported ? [`Fast CFG ${end} (not available for this model)`] : [];
}

export function fastCfgLabel(end: number | null | undefined): string | null {
  const value = intervalOf(end);
  return value === undefined ? null : `On (CFG for the first ${Math.round(value * 100)}% of steps)`;
}
