// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { SnowflakeIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";
import { softwareCompositing } from "../chat-background/software-compositing.ts";
import { useChatWelcomeShown } from "../chat-background/welcome.ts";
import { useTheme } from "../settings/stores/theme-store.ts";
import { useHolidayDecor, useHolidayStore } from "./holiday-store.ts";
import type { Snow } from "./snow-engine.ts";

// White reads on dark; on light a pale ice blue keeps flakes visible against near-white.
const SNOW_COLOR = { dark: "#ffffff", light: "#7fb9e0" } as const;

// The decoration follows the OS setting (and Settings > Reduce motion "Off", which forces motion).
// Studio's own Reduce motion ships "On" by default for UI transitions; honouring it here would
// freeze the snow for nearly everyone, so the snow has its own off switch (the Hide snow pill).
// index.css applies the same rule to the glints and the twinkle.
function reducedMotion(): boolean {
  if (document.documentElement.classList.contains("force-motion")) {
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
            "holiday-snow-pill pointer-events-auto fixed end-4 bottom-4 z-[46] flex size-8 cursor-pointer items-center justify-center rounded-full border border-border bg-background/80 text-foreground shadow-sm backdrop-blur-sm transition-[background-color,opacity] hover:bg-accent hover:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring max-md:hidden",
            !snow && "opacity-55",
          )}
        >
          <HugeiconsIcon
            icon={SnowflakeIcon}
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
  className,
  testId,
}: {
  band: boolean;
  className: string;
  testId: string;
}) {
  const { resolved } = useTheme();
  const still = useReducedMotion();
  const hostRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<Snow | null>(null);
  const color = SNOW_COLOR[resolved];
  const optsRef = useRef({ color, still });

  useEffect(() => {
    optsRef.current = { color, still };
    engineRef.current?.update({ color, still });
  }, [color, still]);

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
      });
    });
    return () => {
      cancelled = true;
      engineRef.current?.destroy();
      engineRef.current = null;
    };
  }, [band]);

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
 * Full-window snow on the sign-in page, and the Hide snow pill wherever snow can fall. On the
 * chat page the snow falls in the composer's band (HolidaySnowBand), on the new-chat screen
 * only, so the pill shows there and not during a conversation.
 */
export function HolidaySnow({ page }: { page: "login" | "chat" | null }) {
  const login = page === "login";
  const { dressed, snow } = useHolidayDecor(login);
  const welcome = useChatWelcomeShown();
  const showPill = login || (page === "chat" && welcome);
  return (
    <>
      {snow && login && (
        <SnowCanvas
          band={false}
          testId="holiday-snow"
          className="pointer-events-none fixed inset-0 z-[45]"
        />
      )}
      {/* The pill stays while the snow is hidden, so it can be brought back. */}
      {dressed && showPill && <SnowPill snow={snow} />}
    </>
  );
}
