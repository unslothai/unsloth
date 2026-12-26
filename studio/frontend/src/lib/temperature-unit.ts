// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSyncExternalStore } from "react";
import { savedSystemLanguages } from "../i18n/system-languages.ts";
import { browserTimeZone } from "./time-format.ts";

export const TEMPERATURE_UNIT_STORAGE_KEY = "unsloth_temperature_unit";

export type TemperatureUnit = "C" | "F";

const listeners = new Set<() => void>();

// IANA zone.tab (US) plus legacy names returned by some runtimes.
const usZones = new Set([
  "America/Adak",
  "America/Anchorage",
  "America/Atka",
  "America/Boise",
  "America/Chicago",
  "America/Denver",
  "America/Detroit",
  "America/Fort_Wayne",
  "America/Indiana/Indianapolis",
  "America/Indiana/Knox",
  "America/Indiana/Marengo",
  "America/Indiana/Petersburg",
  "America/Indiana/Tell_City",
  "America/Indiana/Vevay",
  "America/Indiana/Vincennes",
  "America/Indiana/Winamac",
  "America/Indianapolis",
  "America/Juneau",
  "America/Kentucky/Louisville",
  "America/Kentucky/Monticello",
  "America/Knox_IN",
  "America/Los_Angeles",
  "America/Louisville",
  "America/Menominee",
  "America/Metlakatla",
  "America/New_York",
  "America/Nome",
  "America/North_Dakota/Beulah",
  "America/North_Dakota/Center",
  "America/North_Dakota/New_Salem",
  "America/Phoenix",
  "America/Shiprock",
  "America/Sitka",
  "America/Yakutat",
  "Pacific/Honolulu",
  "US/Alaska",
  "US/Aleutian",
  "US/Arizona",
  "US/Central",
  "US/East-Indiana",
  "US/Eastern",
  "US/Hawaii",
  "US/Indiana-Starke",
  "US/Michigan",
  "US/Mountain",
  "US/Pacific",
]);

function localeRegion(): string | undefined {
  const tags = [
    ...(savedSystemLanguages() ?? []),
    ...(globalThis.navigator?.languages ?? []),
  ];
  for (const tag of tags) {
    try {
      const region = new Intl.Locale(tag).region;
      if (region) {
        return region;
      }
    } catch {
      // Ignore malformed language tags.
    }
  }
  try {
    const locale = Intl.DateTimeFormat().resolvedOptions().locale;
    return new Intl.Locale(locale).region;
  } catch {
    return undefined;
  }
}

let cachedDefault: TemperatureUnit | undefined;

export function defaultTemperatureUnit(): TemperatureUnit {
  if (!cachedDefault) {
    const zone = browserTimeZone();
    const isUS =
      zone.includes("/") && !zone.startsWith("Etc/")
        ? usZones.has(zone)
        : localeRegion() === "US";
    cachedDefault = isUS ? "F" : "C";
  }
  return cachedDefault;
}

export function getTemperatureUnit(): TemperatureUnit {
  let stored: string | null = null;
  try {
    stored = localStorage.getItem(TEMPERATURE_UNIT_STORAGE_KEY);
  } catch {
    return defaultTemperatureUnit();
  }
  return stored === "F" || stored === "C" ? stored : defaultTemperatureUnit();
}

export function setTemperatureUnit(unit: TemperatureUnit): void {
  try {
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
