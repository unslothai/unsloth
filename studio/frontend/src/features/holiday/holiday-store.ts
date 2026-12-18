// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useSyncExternalStore } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../lib/sync-across-windows.ts";
import { usePersonalizationHydrated } from "../profile/personalization-hydrated.ts";
import {
  type ColorThemeId,
  HOLIDAY_THEME_IDS,
  type HolidayThemeId,
  isColorThemeId,
  isHolidayThemeId,
} from "../settings/lib/color-themes.ts";
import {
  getPalette,
  setPalette,
  usePalette,
} from "../settings/stores/theme-store.ts";
import {
  type HolidayPhase,
  holidayPhase,
  msUntilPhaseChange,
  seasonId,
} from "./season.ts";

export const HOLIDAY_STORAGE_KEY = "unsloth_holiday";

type HolidayState = {
  greetings: boolean;
  snow: boolean;
  embers: boolean | null;
  frost: boolean;
  lights: boolean;
  removedSeason: string | null;
  rowHiddenSeason: string | null;
  restorePalette: ColorThemeId | null;
  setGreetings: (on: boolean) => void;
  setSnow: (on: boolean) => void;
  setEmbers: (on: boolean) => void;
  setFrost: (on: boolean) => void;
  setLights: (on: boolean) => void;
};

export const useHolidayStore = create<HolidayState>()(
  persist(
    (set) => ({
      greetings: true,
      snow: true,
      embers: null,
      frost: true,
      lights: true,
      removedSeason: null,
      rowHiddenSeason: null,
      restorePalette: null,
      setGreetings: (greetings) => set({ greetings }),
      setSnow: (snow) => set({ snow }),
      setEmbers: (embers) => set({ embers }),
      setFrost: (frost) => set({ frost }),
      setLights: (lights) => set({ lights }),
    }),
    {
      name: HOLIDAY_STORAGE_KEY,
      partialize: ({
        greetings,
        snow,
        embers,
        frost,
        lights,
        removedSeason,
        rowHiddenSeason,
        restorePalette,
      }) => ({
        greetings,
        snow,
        embers,
        frost,
        lights,
        removedSeason,
        rowHiddenSeason,
        restorePalette,
      }),
      merge: (persisted, current) => {
        const p = (persisted ?? {}) as Partial<HolidayState>;
        const str = (v: unknown) => (typeof v === "string" ? v : null);
        return {
          ...current,
          greetings: p.greetings !== false,
          snow: p.snow !== false,
          embers: typeof p.embers === "boolean" ? p.embers : null,
          frost: p.frost !== false,
          lights: p.lights !== false,
          removedSeason: str(p.removedSeason),
          rowHiddenSeason: str(p.rowHiddenSeason),
          restorePalette:
            isColorThemeId(p.restorePalette) &&
            !isHolidayThemeId(p.restorePalette)
              ? p.restorePalette
              : null,
        };
      },
    },
  ),
);

syncAcrossWindows(useHolidayStore);

export function pickHolidayTheme(id: HolidayThemeId): void {
  const current = getPalette();
  if (!isHolidayThemeId(current)) {
    useHolidayStore.setState({ restorePalette: current });
  }
  useHolidayStore.setState({ removedSeason: null });
  setPalette(id);
}

export function pickRandomHolidayTheme(): HolidayThemeId {
  const current = getPalette();
  const choices = HOLIDAY_THEME_IDS.filter((id) => id !== current);
  const id = choices[Math.floor(Math.random() * choices.length)];
  pickHolidayTheme(id);
  return id;
}

function restoreNormalTheme(): void {
  if (isHolidayThemeId(getPalette())) {
    setPalette(useHolidayStore.getState().restorePalette ?? "standard");
  }
  useHolidayStore.setState({ restorePalette: null });
}

export function removeHoliday(now: Date = new Date()): void {
  restoreNormalTheme();
  useHolidayStore.setState({ removedSeason: seasonId(now) });
}

export function hideHolidayRow(now: Date = new Date()): void {
  useHolidayStore.setState({ rowHiddenSeason: seasonId(now) });
}

export function showHolidayRow(): void {
  useHolidayStore.setState({ rowHiddenSeason: null, removedSeason: null });
}

let livePhase: HolidayPhase | null = holidayPhase();
const phaseListeners = new Set<() => void>();
let phaseTimer: ReturnType<typeof setTimeout> | undefined;

function recheckPhase(): void {
  clearTimeout(phaseTimer);
  const next = holidayPhase();
  if (next !== livePhase) {
    livePhase = next;
    for (const cb of phaseListeners) {
      cb();
    }
  }
  // setTimeout overflows past ~24.8 days and sleep stalls timers, so re-arm in bounded steps.
  phaseTimer = setTimeout(
    recheckPhase,
    Math.min(msUntilPhaseChange(), 6 * 3600_000),
  );
}

function subscribePhase(cb: () => void): () => void {
  if (phaseListeners.size === 0) {
    window.addEventListener("focus", recheckPhase);
    document.addEventListener("visibilitychange", recheckPhase);
    recheckPhase();
  }
  phaseListeners.add(cb);
  return () => {
    phaseListeners.delete(cb);
    if (phaseListeners.size === 0) {
      clearTimeout(phaseTimer);
      window.removeEventListener("focus", recheckPhase);
      document.removeEventListener("visibilitychange", recheckPhase);
    }
  };
}

export function useCalendarHolidayPhase(): HolidayPhase | null {
  return useSyncExternalStore(
    subscribePhase,
    () => livePhase,
    () => null,
  );
}

export function useHolidayPhase(): HolidayPhase | null {
  const removed = useHolidayStore((s) => s.removedSeason);
  const phase = useCalendarHolidayPhase();
  return phase && removed !== seasonId() ? phase : null;
}

export function useHolidaySeason(): HolidayPhase | null {
  const phase = useHolidayPhase();
  const { palette } = usePalette();
  const hydrated = usePersonalizationHydrated();
  useEffect(() => {
    if (!hydrated) {
      return;
    }
    if (!phase && isHolidayThemeId(palette)) {
      restoreNormalTheme();
    }
  }, [phase, palette, hydrated]);
  return phase;
}

export function useHolidayRowVisible(phase: HolidayPhase | null): boolean {
  const hidden = useHolidayStore((s) => s.rowHiddenSeason);
  return phase !== null && hidden !== seasonId();
}

/** Greetings, like the decorations, only follow an opted-in holiday palette. */
export function useHolidayGreetings(): HolidayPhase | null {
  const phase = useHolidayPhase();
  const { palette } = usePalette();
  const on = useHolidayStore((s) => s.greetings);
  return on && isHolidayThemeId(palette) ? phase : null;
}

export function emberChoice(
  pick: boolean | null,
  palette: string,
  snow: boolean,
): boolean {
  return pick ?? (palette === "fireside" && !snow);
}

export function useHolidayDecor(): {
  phase: HolidayPhase | null;
  dressed: boolean;
  snow: boolean;
  embers: boolean;
  frost: boolean;
  lights: boolean;
} {
  const phase = useHolidayPhase();
  const { palette } = usePalette();
  const snow = useHolidayStore((s) => s.snow);
  const embersPick = useHolidayStore((s) => s.embers);
  const frost = useHolidayStore((s) => s.frost);
  const lights = useHolidayStore((s) => s.lights);
  const dressed = phase !== null && isHolidayThemeId(palette);
  return {
    phase,
    dressed,
    snow: dressed && snow,
    embers: dressed && emberChoice(embersPick, palette, snow),
    frost: dressed && frost,
    lights: dressed && lights && phase === "christmas",
  };
}
