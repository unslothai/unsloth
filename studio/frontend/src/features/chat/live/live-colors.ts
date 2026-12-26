// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The eight colours of drawings and pages: one set for the page as it is now, one for white, one for
// something dark on a light page.

import { softwareCompositing } from "../../chat-background/software-compositing.ts";
import { COLOR_THEMES, isColorThemeId } from "../../settings/lib/color-themes.ts";
import { readColors } from "../../settings/lib/element-outline-default.ts";
import {
  contrastRatio,
  hexLuminance,
  MIX_STEPS,
  mixColors,
  useAppearanceCustomStore,
} from "../../settings/stores/appearance-custom-store.ts";
import type { LiveColorSet } from "./drawing-style.ts";

export type PageTokens = Record<"ink" | "muted" | "surface" | "accent" | "background", string>;
export type LiveColors = {
  scheme: "light" | "dark";
  page: LiveColorSet;
  white: LiveColorSet;
  dark: LiveColorSet;
  /** Nothing should start to move by itself: the system asks for less motion, or there's no graphics card. */
  still: boolean;
};

const WHITE = "#ffffff";
const LINE_CONTRAST = 3;
const TEXT_CONTRAST = 4.5;
const MEANINGS = {
  light: { good: "#1f9d55", bad: "#d64545", flow: "#2f7fd6" },
  dark: { good: "#4fbf5f", bad: "#f28b82", flow: "#6aa9f0" },
} as const;

/** The colour, mixed toward another one until it stands out from the page. */
function legible(color: string, toward: string, page: string, contrast = LINE_CONTRAST): string {
  const behind = hexLuminance(page);
  for (let step = 0; step < MIX_STEPS; step += 1) {
    const mixed = mixColors(color, toward, step / MIX_STEPS);
    if (contrastRatio(hexLuminance(mixed), behind) >= contrast) return mixed;
  }
  return toward;
}

function withMeanings(
  base: Pick<LiveColorSet, "ink" | "muted" | "surface" | "accent">,
  background: string,
  scheme: LiveColors["scheme"],
): LiveColorSet {
  const line = (color: string) => legible(color, base.ink, background);
  const meaning = (name: "good" | "bad" | "flow") =>
    line(mixColors(MEANINGS[scheme][name], base.accent, 0.12));
  return {
    ...base,
    accent: line(base.accent),
    line: line(mixColors(background, base.ink, 0.45)),
    good: meaning("good"),
    bad: meaning("bad"),
    flow: meaning("flow"),
  };
}

export function colorsOnPage({ background, ...base }: PageTokens, scheme: LiveColors["scheme"]): LiveColorSet {
  return withMeanings(base, background, scheme);
}

/** For the light card, downloads and pages with colours of their own, whatever the theme is. */
export function colorsOnWhite(text: string, accent: string): LiveColorSet {
  const ink = legible(text, "#000000", WHITE, TEXT_CONTRAST);
  return withMeanings(
    { ink, muted: mixColors(WHITE, ink, 0.6), surface: mixColors(WHITE, ink, 0.04), accent },
    WHITE,
    "light",
  );
}

function standardPage(scheme: LiveColors["scheme"]): PageTokens {
  const { accent, background, foreground } = COLOR_THEMES.standard[scheme];
  return {
    background,
    ink: foreground,
    muted: mixColors(background, foreground, 0.6),
    surface: mixColors(background, foreground, 0.04),
    accent,
  };
}

function readPage(scheme: LiveColors["scheme"]): PageTokens {
  const read = readColors(["--background", "--foreground", "--muted-foreground", "--secondary", "--control-accent"]);
  if (!read) return standardPage(scheme);
  const hex = (channels: readonly number[]) =>
    `#${channels.map((value) => Math.round(value).toString(16).padStart(2, "0")).join("")}`;
  const behind = read[0].slice(0, 3);
  // A colour that lets the page through is mixed with it.
  const [page, ink, muted, surface, control] = read.map((color) =>
    hex(color.slice(0, 3).map((value, i) => value * color[3] + behind[i] * (1 - color[3]))),
  );
  return { background: page, ink, muted, surface, accent: control };
}

function readLiveColors(): LiveColors {
  const inPage = typeof document !== "undefined" && document.body !== null;
  const root = inPage ? document.documentElement : null;
  const scheme = root?.classList.contains("dark") ? "dark" : "light";
  const palette = root?.getAttribute("data-palette");
  const own = useAppearanceCustomStore.getState().customization.colors.light;
  const { light } = COLOR_THEMES[isColorThemeId(palette) ? palette : "standard"];
  return {
    scheme,
    page: inPage
      ? colorsOnPage(readPage(scheme), scheme)
      : colorsOnWhite(light.foreground, light.accent),
    white: colorsOnWhite(own.foreground ?? light.foreground, own.accent ?? light.accent),
    dark: colorsOnPage(standardPage("dark"), "dark"),
    still:
      root !== null &&
      (root.classList.contains("webkit-cpu-paint") ||
        root.classList.contains("webkit-no-compositing") ||
        softwareCompositing() ||
        window.matchMedia("(prefers-reduced-motion: reduce)").matches),
  };
}

let current: LiveColors | null = null;
let stop: (() => void) | null = null;
const listeners = new Set<() => void>();

function same<T>(old: T | undefined, next: T): T {
  return JSON.stringify(old) === JSON.stringify(next) ? (old as T) : next;
}

/** Whatever is as before keeps its object, so nothing is drawn again for it. */
function refresh(): boolean {
  const next = readLiveColors();
  const page = same(current?.page, next.page);
  const white = same(current?.white, next.white);
  const dark = same(current?.dark, next.dark);
  const before = current;
  current = same(before ?? undefined, { ...next, page, white, dark });
  return current !== before;
}

function update(): void {
  if (refresh()) for (const listener of [...listeners]) listener();
}

/** The colours as they are now. The same object until one of them changes. */
export function liveColors(): LiveColors {
  // Nobody watches without a listener, so what was read before may be old.
  if (listeners.size === 0 || !current) refresh();
  return current as LiveColors;
}

/** One observer for every drawing and page. */
export function subscribeLiveColors(listener: () => void): () => void {
  listeners.add(listener);
  if (!stop) {
    // Something may have changed since the drawing was rendered, when nobody watched yet.
    refresh();
    const observer = new MutationObserver(update);
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: [
        "class",
        "style",
        "data-palette",
        "data-glass",
        "data-chat-wallpaper-workspace-ready",
        "data-contrast-adjust",
      ],
    });
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    motion.addEventListener("change", update);
    const unsubscribe = useAppearanceCustomStore.subscribe(update);
    stop = () => {
      observer.disconnect();
      motion.removeEventListener("change", update);
      unsubscribe();
    };
  }
  return () => {
    listeners.delete(listener);
    if (listeners.size > 0) return;
    stop?.();
    stop = null;
  };
}
