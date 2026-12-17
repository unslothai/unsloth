// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";
import { usePalette } from "../settings/stores/theme-store.ts";
import type { Embers } from "./fireside-embers.ts";
import { useHolidayDecor } from "./holiday-store.ts";

/**
 * Fireside's hearth in the foot of the sidebar: a low fire behind the footer, embers that rise and
 * crackle, and warm light breathing up the sidebar. The canvas engine loads only on Fireside.
 */
export function HolidayFireside() {
  const { dressed } = useHolidayDecor();
  const { palette } = usePalette();
  const on = dressed && palette === "fireside";
  const hostRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!on || !host) {
      return;
    }
    let cancelled = false;
    let engine: Embers | null = null;
    import("./fireside-embers.ts").then(({ createEmbers }) => {
      if (!cancelled) {
        engine = createEmbers(host);
      }
    });
    return () => {
      cancelled = true;
      engine?.destroy();
    };
  }, [on]);

  if (!on) {
    return null;
  }
  return (
    <div
      aria-hidden="true"
      data-testid="holiday-fireside"
      className="holiday-fireside pointer-events-none absolute inset-x-0 bottom-0 z-[2] h-[min(560px,80%)] overflow-hidden"
    >
      <div className="holiday-fireside-glow absolute inset-0" />
      <div ref={hostRef} className="absolute inset-0" />
    </div>
  );
}

/** Fireside's stand-in for the window snow: a few embers drifting up through the page. */
export function HolidayEmberWindow({
  className,
  testId,
}: {
  className: string;
  testId: string;
}) {
  const hostRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const host = hostRef.current;
    if (!host) {
      return;
    }
    let cancelled = false;
    let engine: Embers | null = null;
    import("./fireside-embers.ts").then(({ createEmbers }) => {
      if (!cancelled) {
        engine = createEmbers(host, { ambient: true });
      }
    });
    return () => {
      cancelled = true;
      engine?.destroy();
    };
  }, []);
  return (
    <div
      ref={hostRef}
      aria-hidden="true"
      data-testid={testId}
      className={className}
    />
  );
}
