// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useSyncExternalStore } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../lib/sync-across-windows.ts";
import { usePersonalizationHydrated } from "../profile/personalization-hydrated.ts";
import {
  CHRISTMAS_THEME_IDS,
  type ColorThemeId,
  type HolidayThemeId,
  WINTER_THEME_IDS,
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

/** The palette a season starts on, picked once if the user is still on Standard. */
export const DEFAULT_HOLIDAY_THEME: Record<HolidayPhase, HolidayThemeId> = {
  christmas: "evergreen",
  winter: "snowfall",
};

type HolidayState = {
  greetings: boolean;
  /** Falling snow only (the chat page's Hide snow pill and the dialog's switch). */
  snow: boolean;
  /** The composer's frost, snowcap and holly. */
  frost: boolean;
  lights: boolean;
  // Season the theme was removed for; it stays off until next December.
  removedSeason: string | null;
  // Season the sidebar row was hidden for (the X on the row); the theme itself stays.
  rowHiddenSeason: string | null;
  // Season whose default palette was already applied, so it is applied at most once.
  autoPickedSeason: string | null;
  restorePalette: ColorThemeId | null;
  setGreetings: (on: boolean) => void;
  setSnow: (on: boolean) => void;
  setFrost: (on: boolean) => void;
  setLights: (on: boolean) => void;
};

export const useHolidayStore = create<HolidayState>()(
  persist(
    (set) => ({
      greetings: true,
      snow: true,
      frost: true,
      lights: true,
      removedSeason: null,
      rowHiddenSeason: null,
      autoPickedSeason: null,
      restorePalette: null,
      setGreetings: (greetings) => set({ greetings }),
      setSnow: (snow) => set({ snow }),
      setFrost: (frost) => set({ frost }),
      setLights: (lights) => set({ lights }),
    }),
    {
      name: HOLIDAY_STORAGE_KEY,
      partialize: ({
        greetings,
        snow,
        frost,
        lights,
        removedSeason,
        rowHiddenSeason,
        autoPickedSeason,
        restorePalette,
      }) => ({
        greetings,
        snow,
        frost,
        lights,
        removedSeason,
        rowHiddenSeason,
        autoPickedSeason,
        restorePalette,
      }),
      merge: (persisted, current) => {
        const p = (persisted ?? {}) as Partial<HolidayState>;
        const str = (v: unknown) => (typeof v === "string" ? v : null);
        return {
          ...current,
          greetings: p.greetings !== false,
          snow: p.snow !== false,
          frost: p.frost !== false,
          lights: p.lights !== false,
          removedSeason: str(p.removedSeason),
          rowHiddenSeason: str(p.rowHiddenSeason),
          autoPickedSeason: str(p.autoPickedSeason),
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

// Another tab can remove the theme or pick the palette to restore; reread before acting on it.
syncAcrossWindows(useHolidayStore);

export function pickHolidayTheme(id: HolidayThemeId): void {
  const current = getPalette();
  if (!isHolidayThemeId(current)) {
    useHolidayStore.setState({ restorePalette: current });
  }
  setPalette(id);
}

export function pickRandomHolidayTheme(phase: HolidayPhase): HolidayThemeId {
  const current = getPalette();
  const pool: readonly HolidayThemeId[] =
    phase === "christmas" ? CHRISTMAS_THEME_IDS : WINTER_THEME_IDS;
  const choices = pool.filter((id) => id !== current);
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

/** Settings switch: brings the row back, and the theme with it if it was removed. */
export function showHolidayRow(): void {
  useHolidayStore.setState({ rowHiddenSeason: null, removedSeason: null });
}

// One shared clock for every consumer: re-read at each phase boundary and when the window wakes.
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

/** The live phase; null out of season or after "Remove now". */
export function useHolidayPhase(): HolidayPhase | null {
  const removed = useHolidayStore((s) => s.removedSeason);
  const phase = useSyncExternalStore(
    subscribePhase,
    () => livePhase,
    () => null,
  );
  return phase && removed !== seasonId() ? phase : null;
}

/**
 * Mounted once (sidebar). In season it applies the season's default palette once, only over
 * Standard; out of season, or after "Remove now", it puts the pre-holiday palette back.
 */
export function useHolidaySeason(): HolidayPhase | null {
  const phase = useHolidayPhase();
  const { palette } = usePalette();
  // Before the account's saved palette arrives, the local one may be stale: decide nothing yet.
  const hydrated = usePersonalizationHydrated();
  useEffect(() => {
    if (!hydrated) {
      return;
    }
    if (!phase) {
      if (isHolidayThemeId(palette)) {
        restoreNormalTheme();
      }
      return;
    }
    const season = `${seasonId()}-${phase}`;
    const { autoPickedSeason } = useHolidayStore.getState();
    if (autoPickedSeason === season) {
      return;
    }
    useHolidayStore.setState({ autoPickedSeason: season });
    // Respect a palette the user chose; only Standard, or last phase's default, moves.
    if (palette === "standard" || palette === DEFAULT_HOLIDAY_THEME.christmas) {
      pickHolidayTheme(DEFAULT_HOLIDAY_THEME[phase]);
    }
  }, [phase, palette, hydrated]);
  return phase;
}

export function useHolidayRowVisible(phase: HolidayPhase | null): boolean {
  const hidden = useHolidayStore((s) => s.rowHiddenSeason);
  return phase !== null && hidden !== seasonId();
}

export function useHolidayGreetings(): HolidayPhase | null {
  const phase = useHolidayPhase();
  const on = useHolidayStore((s) => s.greetings);
  return on ? phase : null;
}

/**
 * Snow and lights dress a holiday palette only, as Halloween's decorations did. The sign-in page
 * passes `anyPalette`: before sign-in the account's palette is not known yet.
 */
export function useHolidayDecor(anyPalette = false): {
  phase: HolidayPhase | null;
  /** In season, not removed, and on a holiday palette (or `anyPalette`). */
  dressed: boolean;
  snow: boolean;
  frost: boolean;
  lights: boolean;
} {
  const phase = useHolidayPhase();
  const { palette } = usePalette();
  const snow = useHolidayStore((s) => s.snow);
  const frost = useHolidayStore((s) => s.frost);
  const lights = useHolidayStore((s) => s.lights);
  const dressed = phase !== null && (anyPalette || isHolidayThemeId(palette));
  return {
    phase,
    dressed,
    snow: dressed && snow,
    frost: dressed && frost,
    lights: dressed && lights && phase === "christmas",
  };
}
