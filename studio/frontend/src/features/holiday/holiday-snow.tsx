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
import { stepDecorations } from "./compositor-steps.ts";
import { clockDecorations } from "./frame-clock.ts";
import { HolidayEmberWindow } from "./holiday-fireside.tsx";
import { useHolidayDecor, useHolidayStore } from "./holiday-store.ts";
import type { Snow } from "./snow-engine.ts";
import { followWindowCover } from "./window-cover.ts";

const SNOW_COLOR = { dark: "#ffffff", light: "#7fb9e0" } as const;

function SnowPill({ snow, login }: { snow: boolean; login: boolean }) {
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
            "holiday-snow-pill pointer-events-auto fixed end-4 bottom-4 z-[46] flex size-8 cursor-pointer items-center justify-center rounded-full text-foreground/80 transition-[background-color,color,opacity] hover:bg-accent hover:text-foreground hover:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
            !login && "max-md:hidden",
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

const BAND_ATTR = "data-holiday-snowband";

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

export function HolidaySnow({ page }: { page: "login" | "chat" | null }) {
  const login = page === "login";
  const { dressed, snow, embers, frost, lights } = useHolidayDecor();
  const twinkling = lights || (frost && page === "chat");
  const welcome = useChatWelcomeShown();
  const showPill = login || (page === "chat" && welcome);
  const onHolidayPalette = isHolidayThemeId(usePalette().palette);
  useEffect(() => (dressed ? stepDecorations() : undefined), [dressed]);
  useEffect(() => (twinkling ? clockDecorations() : undefined), [twinkling]);
  useEffect(() => (dressed ? followWindowCover() : undefined), [dressed]);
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
      {snow && !login && !(page === "chat" && welcome) && (
        <SnowCanvas
          band={false}
          sparse={true}
          testId="holiday-snow-ambient"
          className="pointer-events-none fixed inset-0 z-[45]"
        />
      )}
      {embers && !login && (
        <HolidayEmberWindow
          testId="holiday-embers-window"
          className="pointer-events-none fixed inset-0 z-[45]"
        />
      )}
      {dressed && (login || onHolidayPalette) && showPill && (
        <SnowPill snow={snow} login={login} />
      )}
    </>
  );
}
