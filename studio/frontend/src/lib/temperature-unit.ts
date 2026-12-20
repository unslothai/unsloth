// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSyncExternalStore } from "react";
import { savedSystemLanguages } from "../i18n/system-languages.ts";

// Display only: telemetry, thresholds and chart scales stay in Celsius.
export const TEMPERATURE_UNIT_STORAGE_KEY = "unsloth_temperature_unit";

export type TemperatureUnit = "C" | "F";

const listeners = new Set<() => void>();

function localeRegion(): string | undefined {
  const tags = [
    ...(savedSystemLanguages() ?? []),
    ...(globalThis.navigator?.languages ?? []),
    Intl.DateTimeFormat().resolvedOptions().locale,
  ];
  for (const tag of tags) {
    try {
      const region = new Intl.Locale(tag).region;
      if (region) return region;
    } catch {
      // malformed tag
    }
  }
  return undefined;
}

let cachedDefault: { key: string; unit: TemperatureUnit } | undefined;

/** Offline guess from the OS / browser locale region; no network lookup. */
export function defaultTemperatureUnit(): TemperatureUnit {
  // Read on every render, so only a languages change re-derives it.
  const key = JSON.stringify([
    savedSystemLanguages(),
    globalThis.navigator?.languages,
  ]);
  if (cachedDefault?.key !== key) {
    cachedDefault = { key, unit: localeRegion() === "US" ? "F" : "C" };
  }
  return cachedDefault.unit;
}

export function getTemperatureUnit(): TemperatureUnit {
  let stored: string | null = null;
  try {
    stored = localStorage.getItem(TEMPERATURE_UNIT_STORAGE_KEY);
  } catch {
    // storage unavailable
  }
  return stored === "F" || stored === "C" ? stored : defaultTemperatureUnit();
}

export function setTemperatureUnit(unit: TemperatureUnit): void {
  try {
    // Stored either way: a US user who picks C must not fall back to the F default.
    localStorage.setItem(TEMPERATURE_UNIT_STORAGE_KEY, unit);
  } catch {
    // storage unavailable
  }
  for (const listener of listeners) {
    listener();
  }
}

export function subscribeTemperatureUnit(listener: () => void): () => void {
  listeners.add(listener);
  const onStorage = (event: StorageEvent) => {
    if (event.key === TEMPERATURE_UNIT_STORAGE_KEY || event.key === null) {
      listener();
    }
  };
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
  };
}

export function useTemperatureUnit(): TemperatureUnit {
  return useSyncExternalStore(
    subscribeTemperatureUnit,
    getTemperatureUnit,
    getTemperatureUnit,
  );
}
