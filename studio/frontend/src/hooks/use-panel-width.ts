// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useSyncExternalStore } from "react";
import { layoutScale, subscribeLayoutScale } from "../lib/layout-scale.ts";

const MAX_VIEWPORT_FRACTION = 0.4;

const page = () =>
  typeof document === "undefined"
    ? null
    : document.querySelector<HTMLElement>("[data-slot=sidebar-inset]");

export type PanelWidthStore = {
  clamp: (px: number) => number;
  useWidth: () => {
    width: number;
    max: number;
    scale: number;
    stored: number;
    setWidth: (value: number) => void;
    resetWidth: () => void;
  };
};

/** Widths are layout px, rendered times `scale`. */
export function createPanelWidthStore({
  key,
  min,
  max,
  fallback = min,
  share,
  maxViewportFraction = MAX_VIEWPORT_FRACTION,
  grow,
}: {
  key: string;
  min: number;
  max: number;
  fallback?: number;
  share?: number;
  maxViewportFraction?: number;
  grow?: { viewportFraction: number; max: number };
}): PanelWidthStore {
  function maxWidth(): number {
    if (typeof window === "undefined") return max;
    // The floor wins on a narrow window.
    return Math.max(
      min,
      Math.min(max, (window.innerWidth / layoutScale()) * maxViewportFraction),
    );
  }

  function defaultWidth(): number {
    if (share === undefined || typeof window === "undefined") return fallback;
    return clampStored(((page()?.clientWidth || window.innerWidth) / layoutScale()) * share);
  }

  function clampStored(px: number): number {
    if (!Number.isFinite(px)) return defaultWidth();
    return Math.min(max, Math.max(min, Math.round(px)));
  }

  function clamp(px: number): number {
    return Math.min(maxWidth(), clampStored(px));
  }

  function effective(): number {
    if (!grow || storedWidth !== fallback || typeof window === "undefined") return clamp(storedWidth);
    const share = (window.innerWidth / layoutScale()) * grow.viewportFraction;
    return clamp(Math.max(fallback, Math.min(grow.max, share)));
  }

  function load(): number | null {
    if (typeof window === "undefined") return null;
    try {
      const saved = Number.parseFloat(window.localStorage.getItem(key) ?? "");
      return Number.isFinite(saved) ? clampStored(saved) : null;
    } catch {
      return null;
    }
  }

  let savedWidth = load();
  let storedWidth = savedWidth ?? defaultWidth();
  let effectiveWidth = effective();
  let effectiveMax = maxWidth();
  const listeners = new Set<() => void>();
  let unsubscribeScale: (() => void) | undefined;
  let pageObserver: ResizeObserver | undefined;

  let lastStored = storedWidth;

  function recompute() {
    storedWidth = savedWidth ?? defaultWidth();
    const nextWidth = effective();
    const nextMax = maxWidth();
    if (
      nextWidth === effectiveWidth &&
      nextMax === effectiveMax &&
      storedWidth === lastStored
    ) {
      return;
    }
    effectiveWidth = nextWidth;
    effectiveMax = nextMax;
    lastStored = storedWidth;
    listeners.forEach((cb) => cb());
  }

  function onStorage(event: StorageEvent) {
    if (event.key !== key && event.key !== null) return;
    savedWidth = load();
    recompute();
  }

  function subscribe(cb: () => void) {
    // Without subscribers the cache may be stale.
    recompute();
    listeners.add(cb);
    if (typeof window === "undefined") {
      return () => listeners.delete(cb);
    }
    if (listeners.size === 1) {
      window.addEventListener("storage", onStorage);
      window.addEventListener("resize", recompute);
      unsubscribeScale = subscribeLayoutScale(recompute);
      const beside = share === undefined ? null : page();
      if (beside) {
        pageObserver = new ResizeObserver(recompute);
        pageObserver.observe(beside);
      }
    }
    return () => {
      listeners.delete(cb);
      if (listeners.size === 0) {
        unsubscribeScale?.();
        unsubscribeScale = undefined;
        pageObserver?.disconnect();
        pageObserver = undefined;
        window.removeEventListener("storage", onStorage);
        window.removeEventListener("resize", recompute);
      }
    };
  }

  function setWidthGlobal(next: number | null) {
    const saved = next === null ? null : clampStored(next);
    if (saved !== savedWidth) {
      savedWidth = saved;
      try {
        if (saved === null) window.localStorage.removeItem(key);
        else window.localStorage.setItem(key, String(saved));
      } catch {}
    }
    recompute();
  }

  function useWidth() {
    const width = useSyncExternalStore(subscribe, () => effectiveWidth, defaultWidth);
    const panelMax = useSyncExternalStore(subscribe, () => effectiveMax, () => max);
    // Uncapped, so a capped drag can avoid lowering it.
    const preference = useSyncExternalStore(subscribe, () => storedWidth, defaultWidth);
    const scale = useSyncExternalStore(subscribeLayoutScale, layoutScale, () => 1);
    const setWidth = useCallback((value: number) => setWidthGlobal(value), []);
    const resetWidth = useCallback(() => setWidthGlobal(null), []);
    return { width, max: panelMax, scale, stored: preference, setWidth, resetWidth };
  }

  return { clamp, useWidth };
}
