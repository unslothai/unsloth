// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { publicAssetUrl } from "@/components/mascot-img";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { useT } from "@/i18n";
import {
  ChevronLeftStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import {
  GiftIcon,
  LightbulbIcon,
  MessageCircleHeartIcon,
  MountainSnowIcon,
  PineTreeIcon,
  SnowIcon,
  SnowflakeIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useRef, useState } from "react";
import {
  CHRISTMAS_THEME_IDS,
  COLOR_THEMES,
  type HolidayThemeId,
  WINTER_THEME_IDS,
} from "../settings/lib/color-themes";
import { usePalette, useTheme } from "../settings/stores/theme-store";
import {
  pickHolidayTheme,
  pickRandomHolidayTheme,
  removeHoliday,
  useHolidayStore,
} from "./holiday-store";
import type { HolidayPhase } from "./season";
import type { SnowGlobe } from "./snow-globe";

const GLOBE_SCENE: Record<HolidayPhase, string> = {
  christmas: publicAssetUrl("Sloth emojis/holiday globe scene.webp"),
  // The Drive art is all Christmas; winter keeps the cocoa sloth from the greetings.
  winter: publicAssetUrl("Sloth emojis/large sloth drink.png"),
};

type Icon = typeof GiftIcon;

function Row({
  icon,
  label,
  description,
  onClick,
  trailing,
  checked,
}: {
  icon: Icon;
  label: string;
  description?: string;
  onClick: () => void;
  trailing: ReactNode;
  /** Set for on/off rows: the row is then announced as a switch. */
  checked?: boolean;
}) {
  return (
    <button
      type="button"
      role={checked === undefined ? undefined : "switch"}
      aria-checked={checked}
      onClick={onClick}
      className="flex min-h-[calc(64px*var(--ui-space-scale,1))] w-full cursor-pointer items-center gap-4 rounded-2xl px-4 py-2.5 text-left outline-none transition-colors hover:bg-accent focus-visible:bg-accent"
    >
      <span className="flex size-10 shrink-0 items-center justify-center rounded-full bg-primary/12 text-primary">
        <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-5" />
      </span>
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="font-medium text-foreground text-ui-14p5">
          {label}
        </span>
        {description && (
          <span className="text-muted-foreground text-xs">{description}</span>
        )}
      </span>
      <span className="flex w-11 shrink-0 justify-end">{trailing}</span>
    </button>
  );
}

// A chevron's arms carry its weight, so nudge it 1px towards the point to look centred.
function ArrowBadge() {
  return (
    <span className="flex size-8 shrink-0 items-center justify-center rounded-full bg-primary text-primary-foreground">
      <HugeiconsIcon
        icon={ChevronRightStandardIcon}
        className="size-4 translate-x-px rtl:-translate-x-px rtl:rotate-180"
      />
    </span>
  );
}

// The whole row is the switch (role="switch" on its button), so this is only its picture:
// a real Switch here would nest a button in a button.
function Toggle({ checked }: { checked: boolean }) {
  const state = checked ? "checked" : "unchecked";
  return (
    <span
      aria-hidden="true"
      data-state={state}
      className="relative inline-flex h-[calc(20px*var(--ui-space-scale,1))] w-[calc(34px*var(--ui-space-scale,1))] shrink-0 items-center rounded-full p-[calc(2px*var(--ui-space-scale,1))] transition-[background-color] duration-200 ease-out data-[state=checked]:bg-control-accent data-[state=unchecked]:bg-[color-mix(in_oklab,var(--foreground)_9%,transparent)] dark:data-[state=unchecked]:bg-[color-mix(in_oklab,var(--foreground)_11%,transparent)]"
    >
      <span
        data-state={state}
        className="block size-[calc(16px*var(--ui-space-scale,1))] rounded-full bg-white transition-transform duration-200 ease-out data-[state=checked]:translate-x-[calc(14px*var(--ui-space-scale,1))] data-[state=checked]:bg-control-accent-foreground motion-reduce:transition-none"
      />
    </span>
  );
}

// Swatches use the dark accent with the palette's second colour, as the menu chips do.
function swatch(id: HolidayThemeId): string {
  const { dark } = COLOR_THEMES[id];
  return `linear-gradient(135deg, ${dark.accent} 30%, color-mix(in srgb, ${dark.accent} 55%, ${dark.background}) 100%)`;
}

function ThemeGrid({
  ids,
  title,
}: { ids: readonly HolidayThemeId[]; title: string }) {
  const { palette } = usePalette();
  return (
    <section className="flex flex-col gap-2">
      <h3 className="px-1 font-medium text-muted-foreground text-xs">
        {title}
      </h3>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        {ids.map((id) => {
          const selected = palette === id;
          return (
            <button
              key={id}
              type="button"
              data-palette-value={id}
              aria-pressed={selected}
              onClick={() => pickHolidayTheme(id)}
              className={cn(
                "flex min-w-0 cursor-pointer items-center gap-2 rounded-full border py-1.5 pr-3 pl-1.5 text-left outline-none transition-colors hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring",
                selected
                  ? "border-primary ring-1 ring-primary"
                  : "border-border",
              )}
            >
              <span
                aria-hidden="true"
                className="size-7 shrink-0 rounded-full"
                style={{ background: swatch(id) }}
              />
              <span className="min-w-0 truncate whitespace-nowrap font-medium text-sm">
                {COLOR_THEMES[id].name}
              </span>
            </button>
          );
        })}
      </div>
    </section>
  );
}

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

/** three.js is fetched when the dialog first opens and released when it closes. */
function Globe({
  phase,
  onShake,
}: { phase: HolidayPhase; onShake: (fn: () => void) => void }) {
  const hostRef = useRef<HTMLDivElement>(null);
  const globeRef = useRef<SnowGlobe | null>(null);
  const [failed, setFailed] = useState(false);
  const { palette } = usePalette();
  const { resolved } = useTheme();

  // Built once per open; the scene and colours update in the effects below.
  const initial = useRef({ phase, onShake });
  useEffect(() => {
    const host = hostRef.current;
    if (!host) {
      return;
    }
    let cancelled = false;
    import("./snow-globe")
      .then(({ createSnowGlobe }) => {
        if (cancelled) {
          return;
        }
        const { phase: first, onShake: register } = initial.current;
        const globe = createSnowGlobe(host, {
          scene: GLOBE_SCENE[first],
          still: reducedMotion(),
        });
        if (!globe) {
          setFailed(true);
          return;
        }
        globeRef.current = globe;
        register(() => globe.shake(1));
        applyColors(globe);
      })
      .catch(() => setFailed(true));
    return () => {
      cancelled = true;
      globeRef.current?.destroy();
      globeRef.current = null;
    };
    // The globe lives as long as the dialog; scene and colours update below.
  }, []);

  useEffect(() => {
    globeRef.current?.setScene(GLOBE_SCENE[phase]);
  }, [phase]);

  // The base takes the palette's accent; the ring its second colour.
  // biome-ignore lint/correctness/useExhaustiveDependencies: re-read the CSS variables when the palette or mode flips.
  useEffect(() => {
    if (globeRef.current) {
      applyColors(globeRef.current);
    }
  }, [palette, resolved]);

  if (failed) {
    return (
      <img
        src={GLOBE_SCENE[phase]}
        alt=""
        className="mx-auto h-full object-contain"
      />
    );
  }
  return <div ref={hostRef} className="h-full w-full" />;
}

function applyColors(globe: SnowGlobe) {
  const css = getComputedStyle(document.documentElement);
  const accent = css.getPropertyValue("--th-accent").trim() || "#1f7a2c";
  // At Christmas the ring takes the palette's opposite colour (index.css), so the globe is red and green.
  const second =
    css.getPropertyValue("--holiday-counter").trim() ||
    css.getPropertyValue("--th-chart-2").trim() ||
    "#ffcc00";
  globe.setColors(accent, second);
}

export function HolidayDialog({
  open,
  onOpenChange,
  phase,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  phase: HolidayPhase;
}) {
  const t = useT();
  const [view, setView] = useState<"home" | "themes">("home");
  const greetings = useHolidayStore((s) => s.greetings);
  const snow = useHolidayStore((s) => s.snow);
  const frost = useHolidayStore((s) => s.frost);
  const lights = useHolidayStore((s) => s.lights);
  const shakeRef = useRef<(() => void) | null>(null);
  const christmas = phase === "christmas";

  const surprise = () => {
    pickRandomHolidayTheme(phase);
    shakeRef.current?.();
    if (!reducedMotion()) {
      import("canvas-confetti").then(({ default: confetti }) =>
        confetti({
          particleCount: 80,
          spread: 70,
          startVelocity: 32,
          origin: { y: 0.35 },
          colors: ["#ffffff", "#d6ecff", "#ffd700", "#e23b3b", "#2fa84f"],
          shapes: ["circle"],
          scalar: 0.9,
          zIndex: 60,
          disableForReducedMotion: true,
        }),
      );
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        onOpenChange(next);
        if (!next) {
          setView("home");
        }
      }}
    >
      <DialogContent
        data-testid="holiday-dialog"
        className="gap-0 overflow-x-hidden px-0 pt-0 pb-0 sm:max-w-[min(calc(560px*var(--ui-space-scale,1)),calc(100%-2rem))]"
      >
        <div className="pointer-events-none absolute inset-x-0 top-0 h-56 bg-[radial-gradient(110%_100%_at_50%_0%,color-mix(in_oklab,var(--primary)_22%,transparent),transparent_70%)]" />
        {view === "home" ? (
          <div className="relative flex flex-col">
            <div className="flex flex-col items-center gap-2 px-12 pt-4 pb-6 text-center">
              <div
                className="h-[min(calc(200px*var(--ui-space-scale,1)),22dvh)] w-full"
                title={t("holiday.globeHint")}
              >
                <Globe
                  phase={phase}
                  onShake={(fn) => {
                    shakeRef.current = fn;
                  }}
                />
              </div>
              <DialogTitle className="font-semibold text-2xl tracking-[-0.01em]">
                {t(
                  christmas ? "holiday.christmasTitle" : "holiday.winterTitle",
                )}
              </DialogTitle>
              <DialogDescription className="max-w-sm text-muted-foreground text-sm">
                {t(
                  christmas
                    ? "holiday.christmasDescription"
                    : "holiday.winterDescription",
                )}
              </DialogDescription>
            </div>
            <div className="flex flex-col gap-1 px-6">
              <Row
                icon={christmas ? PineTreeIcon : MountainSnowIcon}
                label={t("holiday.chooseTheme")}
                onClick={() => setView("themes")}
                trailing={<ArrowBadge />}
              />
              <Row
                icon={MessageCircleHeartIcon}
                label={t("holiday.greetings")}
                description={t("holiday.greetingsDescription")}
                onClick={() =>
                  useHolidayStore.getState().setGreetings(!greetings)
                }
                checked={greetings}
                trailing={<Toggle checked={greetings} />}
              />
              <Row
                icon={SnowflakeIcon}
                label={t("holiday.snow")}
                description={t("holiday.snowDescription")}
                onClick={() => useHolidayStore.getState().setSnow(!snow)}
                checked={snow}
                trailing={<Toggle checked={snow} />}
              />
              <Row
                icon={SnowIcon}
                label={t("holiday.frost")}
                description={t("holiday.frostDescription")}
                onClick={() => useHolidayStore.getState().setFrost(!frost)}
                checked={frost}
                trailing={<Toggle checked={frost} />}
              />
              {christmas && (
                <Row
                  icon={LightbulbIcon}
                  label={t("holiday.lights")}
                  description={t("holiday.lightsDescription")}
                  onClick={() => useHolidayStore.getState().setLights(!lights)}
                  checked={lights}
                  trailing={<Toggle checked={lights} />}
                />
              )}
              <Row
                icon={GiftIcon}
                label={t("holiday.surprise")}
                description={t("holiday.surpriseDescription")}
                onClick={surprise}
                trailing={<ArrowBadge />}
              />
            </div>
            <p className="px-12 pt-5 pb-7 text-center text-muted-foreground text-xs italic">
              {t(
                christmas ? "holiday.christmasFooter" : "holiday.winterFooter",
              )}{" "}
              <button
                type="button"
                data-testid="holiday-remove"
                onClick={() => {
                  removeHoliday();
                  onOpenChange(false);
                }}
                className="cursor-pointer text-primary underline-offset-2 hover:underline focus-visible:underline focus-visible:outline-none"
              >
                {t("holiday.removeNow")}
              </button>
            </p>
          </div>
        ) : (
          <div className="relative flex flex-col gap-5 px-6 pt-6 pb-7">
            <div className="flex items-center gap-2 pr-8">
              <button
                type="button"
                aria-label={t("holiday.back")}
                onClick={() => setView("home")}
                className="flex size-8 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:bg-accent focus-visible:outline-none"
              >
                <HugeiconsIcon
                  icon={ChevronLeftStandardIcon}
                  className="size-4 -translate-x-px rtl:translate-x-px rtl:rotate-180"
                />
              </button>
              <DialogTitle className="font-semibold text-lg">
                {t("holiday.themesTitle")}
              </DialogTitle>
              <DialogDescription className="sr-only">
                {t(
                  christmas
                    ? "holiday.christmasDescription"
                    : "holiday.winterDescription",
                )}
              </DialogDescription>
            </div>
            {christmas ? (
              <>
                <ThemeGrid
                  ids={CHRISTMAS_THEME_IDS}
                  title={t("holiday.christmasThemes")}
                />
                <ThemeGrid
                  ids={WINTER_THEME_IDS}
                  title={t("holiday.winterThemes")}
                />
              </>
            ) : (
              <>
                <ThemeGrid
                  ids={WINTER_THEME_IDS}
                  title={t("holiday.winterThemes")}
                />
                <ThemeGrid
                  ids={CHRISTMAS_THEME_IDS}
                  title={t("holiday.christmasThemes")}
                />
              </>
            )}
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
