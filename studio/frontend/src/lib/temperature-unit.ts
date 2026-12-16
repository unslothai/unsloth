// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSyncExternalStore } from "react";

// Display only: telemetry, thresholds and chart scales stay in Celsius.
export const TEMPERATURE_UNIT_STORAGE_KEY = "unsloth_temperature_unit";

export type TemperatureUnit = "C" | "F";

const listeners = new Set<() => void>();

export function getTemperatureUnit(): TemperatureUnit {
  try {
    return localStorage.getItem(TEMPERATURE_UNIT_STORAGE_KEY) === "F"
      ? "F"
      : "C";
  } catch {
    return "C";
  }
}

export function setTemperatureUnit(unit: TemperatureUnit): void {
  try {
    if (unit === "F") {
      localStorage.setItem(TEMPERATURE_UNIT_STORAGE_KEY, "F");
    } else {
      localStorage.removeItem(TEMPERATURE_UNIT_STORAGE_KEY);
    }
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
