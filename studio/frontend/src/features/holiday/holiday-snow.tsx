// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef, useState } from "react";
import { softwareCompositing } from "../chat-background/software-compositing.ts";
import { useTheme } from "../settings/stores/theme-store.ts";
import { useHolidayDecor } from "./holiday-store.ts";
import type { Snow } from "./snow-engine.ts";

const SNOW_ATTR = "data-holiday-snow";
// White reads on dark; on light a pale ice blue keeps flakes visible against near-white.
const SNOW_COLOR = { dark: "#ffffff", light: "#7fb9e0" } as const;

// Mirrors index.css: Settings > Reduce motion wins over the OS setting either way.
function reducedMotion(): boolean {
  const html = document.documentElement;
  if (html.classList.contains("force-reduced-motion")) {
    return true;
  }
  if (html.classList.contains("force-motion")) {
    return false;
  }
  return (
    window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true
  );
}

function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(reducedMotion);
  useEffect(() => {
    const update = () => setReduced(reducedMotion());
    const media = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    const observer = new MutationObserver(update);
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class"],
    });
    media?.addEventListener("change", update);
    return () => {
      observer.disconnect();
      media?.removeEventListener("change", update);
    };
  }, []);
  return reduced;
}

/**
 * Falling snow behind the chat and the sign-in page, plus the `data-holiday-snow` flag the
 * composer's CSS snowcap keys off. The engine (~4 KB) loads on first use; nothing runs when off.
 */
export function HolidaySnow({
  showFlakes,
  anyPalette = false,
}: {
  showFlakes: boolean;
  anyPalette?: boolean;
}) {
  const { snow } = useHolidayDecor(anyPalette);
  const { resolved } = useTheme();
  const still = useReducedMotion();
  const hostRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<Snow | null>(null);
  const color = SNOW_COLOR[resolved];
  const optsRef = useRef({ color, still });

  useEffect(() => {
    if (!snow) {
      return;
    }
    const html = document.documentElement;
    html.setAttribute(SNOW_ATTR, "");
    return () => html.removeAttribute(SNOW_ATTR);
  }, [snow]);

  useEffect(() => {
    optsRef.current = { color, still };
    engineRef.current?.update({ color, still });
  }, [color, still]);

  const active = snow && showFlakes;
  useEffect(() => {
    const host = hostRef.current;
    if (!(active && host)) {
      return;
    }
    let cancelled = false;
    import("./snow-engine.ts").then(({ createSnow }) => {
      if (cancelled) {
        return;
      }
      engineRef.current = createSnow(host, {
        ...optsRef.current,
        software: softwareCompositing(),
      });
    });
    return () => {
      cancelled = true;
      engineRef.current?.destroy();
      engineRef.current = null;
    };
  }, [active]);

  if (!active) {
    return null;
  }
  return (
    <div
      ref={hostRef}
      aria-hidden="true"
      data-testid="holiday-snow"
      className="pointer-events-none fixed inset-0 z-[45]"
    />
  );
}
