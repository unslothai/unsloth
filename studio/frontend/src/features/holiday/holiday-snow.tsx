// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { SnowIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef } from "react";
import { softwareCompositing } from "../chat-background/software-compositing.ts";
import { useChatWelcomeShown } from "../chat-background/welcome.ts";
import { isHolidayThemeId } from "../settings/lib/color-themes.ts";
import { usePalette, useTheme } from "../settings/stores/theme-store.ts";
import { HolidayEmberWindow } from "./holiday-fireside.tsx";
import { useHolidayDecor, useHolidayStore } from "./holiday-store.ts";
import type { Snow } from "./snow-engine.ts";

// White reads on dark; on light a pale ice blue keeps flakes visible against near-white.
const SNOW_COLOR = { dark: "#ffffff", light: "#7fb9e0" } as const;

// The snow keeps falling under the OS's Reduce motion too: it is sparse and slow, and it has its
// own off switch (the Hide snow pill and the dialog's Falling snow), which is the way to stop it.

/**
 * Hide snow / Show snow: a small snowflake button whose tooltip says what it does. It stops
 * (and frees) only the falling snow; everything else stays. Dimmed while the snow is hidden.
 */
function SnowPill({ snow }: { snow: boolean }) {
  const t = useT();
  const label = t(snow ? "holiday.hideSnow" : "holiday.showSnow");
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          data-testid="holiday-snow-pill"
          aria-label={label}
          aria-pressed={!snow}
          onClick={() => useHolidayStore.getState().setSnow(!snow)}
          className={cn(
            "holiday-snow-pill pointer-events-auto fixed end-4 bottom-4 z-[46] flex size-8 cursor-pointer items-center justify-center rounded-full text-foreground/80 transition-[background-color,color,opacity] hover:bg-accent hover:text-foreground hover:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring max-md:hidden",
            !snow && "opacity-55",
          )}
        >
          <HugeiconsIcon
            icon={SnowIcon}
            strokeWidth={1.75}
            className="size-4"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="left" sideOffset={8} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

/**
 * A canvas of falling snow filling its host. The engine (~4 KB) loads on first use and is
 * destroyed (GPU context released) on unmount, so hiding the snow frees it.
 */
function SnowCanvas({
  band,
  sparse = false,
  className,
  testId,
}: {
  band: boolean;
  sparse?: boolean;
  className: string;
  testId: string;
}) {
  const { resolved } = useTheme();
  const hostRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<Snow | null>(null);
  const color = SNOW_COLOR[resolved];
  const optsRef = useRef({ color, still: false });

  useEffect(() => {
    optsRef.current = { color, still: false };
    engineRef.current?.update({ color });
  }, [color]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) {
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
        band,
        sparse,
      });
    });
    return () => {
      cancelled = true;
      engineRef.current?.destroy();
      engineRef.current = null;
    };
  }, [band, sparse]);

  return (
    <div
      ref={hostRef}
      aria-hidden="true"
      data-testid={testId}
      className={className}
    />
  );
}

// Lifts the new-chat greeting above the band, so flakes fall behind the title (index.css).
const BAND_ATTR = "data-holiday-snowband";

/**
 * Snow falling onto the composer from just above it, on the new-chat screen only: it hangs
 * off the composer surface and fades in from the top, so it never covers the rest of the page
 * or a conversation's messages. Rendered by the composer's frost layer.
 */
export function HolidaySnowBand() {
  const { snow } = useHolidayDecor();
  useEffect(() => {
    if (!snow) {
      return;
    }
    const html = document.documentElement;
    html.setAttribute(BAND_ATTR, "");
    return () => html.removeAttribute(BAND_ATTR);
  }, [snow]);
  if (!snow) {
    return null;
  }
  return (
    <SnowCanvas
      band={true}
      testId="holiday-snow-band"
      className="holiday-snow-band"
    />
  );
}

/**
 * Full-window snow on the sign-in page, a light slow snowfall on every other page, and the
 * Hide snow pill wherever the new-chat band shows (HolidaySnowBand).
 */
export function HolidaySnow({ page }: { page: "login" | "chat" | null }) {
  const login = page === "login";
  const { dressed, snow, embers } = useHolidayDecor(login);
  const welcome = useChatWelcomeShown();
  const showPill = login || (page === "chat" && welcome);
  const onHolidayPalette = isHolidayThemeId(usePalette().palette);
  return (
    <>
      {snow && login && (
        <SnowCanvas
          band={false}
          sparse={true}
          testId="holiday-snow"
          className="pointer-events-none fixed inset-0 z-[45]"
        />
      )}
      {/* Everywhere else: a light, slow snowfall over the whole window, under dialogs. */}
      {/* Not under the new-chat band, which already snows there. */}
      {snow && !login && !(page === "chat" && welcome) && (
        <SnowCanvas
          band={false}
          sparse={true}
          testId="holiday-snow-ambient"
          className="pointer-events-none fixed inset-0 z-[45]"
        />
      )}
      {/* Embers drift up through the whole window, snow or not (the dialog's Rising embers switch). */}
      {embers && (
        <HolidayEmberWindow
          testId="holiday-embers-window"
          className="pointer-events-none fixed inset-0 z-[45]"
        />
      )}
      {/* The pill stays while the snow is hidden, so it can be brought back. */}
      {/* Only while a holiday theme is in use: switching it off or removing it takes the pill too. */}
      {dressed && onHolidayPalette && showPill && <SnowPill snow={snow} />}
    </>
  );
}
