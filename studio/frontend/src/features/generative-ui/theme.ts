// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Theme } from "@openuidev/react-ui";

/**
 * A categorical ramp that stays distinguishable next to Unsloth's green accent
 * and survives deuteranopia better than a green/red pair. Each theme gets its
 * own lightness so the bars keep contrast on light and dark chat surfaces.
 */
const LIGHT_SERIES = [
  "#2563eb",
  "#d97706",
  "#7c3aed",
  "#0f9b7e",
  "#e11d48",
  "#4d7c0f",
];
const DARK_SERIES = [
  "#60a5fa",
  "#fbbf24",
  "#c084fc",
  "#2dd4bf",
  "#fb7185",
  "#a3e635",
];

function palette(colors: string[]) {
  return {
    defaultChartPalette: colors,
    barChartPalette: colors,
    lineChartPalette: colors,
    areaChartPalette: colors,
    pieChartPalette: colors,
    radarChartPalette: colors,
    radialChartPalette: colors,
    horizontalBarChartPalette: colors,
  };
}

const shared: Theme = {
  fontBody: "var(--font-sans)",
  fontHeading: "var(--font-heading)",
  fontLabel: "var(--font-sans)",
  fontNumbers: "var(--font-sans)",
  textBodyDefault: "400 14px/1.5 var(--font-sans)",
  textBodyDefaultLetterSpacing: "0",
  textBodySm: "400 12.5px/1.45 var(--font-sans)",
  textBodySmLetterSpacing: "0",
  textBodySmHeavy: "560 12.5px/1.45 var(--font-sans)",
  textBodySmHeavyLetterSpacing: "0",
  textBodyLg: "400 15px/1.5 var(--font-sans)",
  textBodyLgLetterSpacing: "0",
  textBodyLgHeavy: "600 16px/1.35 var(--font-heading)",
  textBodyLgHeavyLetterSpacing: "-0.01em",
  textLabelSm: "500 12.5px/1.3 var(--font-sans)",
  textLabelSmLetterSpacing: "0",
  textLabelDefault: "500 13.5px/1.3 var(--font-sans)",
  textLabelDefaultLetterSpacing: "0",
  textHeadingSm: "600 16px/1.3 var(--font-heading)",
  textHeadingSmLetterSpacing: "-0.01em",
  textHeadingMd: "600 20px/1.2 var(--font-heading)",
  textHeadingMdLetterSpacing: "-0.01em",
  textNumbersDefaultHeavy: "600 24px/1.1 var(--font-heading)",
  textNumbersDefaultHeavyLetterSpacing: "-0.02em",
  textNumbersLgHeavy: "600 28px/1.1 var(--font-heading)",
  textNumbersLgHeavyLetterSpacing: "-0.02em",
  textNeutralPrimary: "var(--foreground)",
  textNeutralSecondary: "var(--muted-foreground)",
  textNeutralTertiary:
    "color-mix(in oklab, var(--muted-foreground) 60%, transparent)",
  borderDefault: "var(--border)",
  borderInteractive: "var(--border)",
  interactiveAccentDefault: "var(--primary)",
  interactiveAccentHover:
    "color-mix(in oklab, var(--primary) 88%, black)",
  interactiveAccentPressed:
    "color-mix(in oklab, var(--primary) 80%, black)",
  interactiveAccentDisabled:
    "color-mix(in oklab, var(--primary) 40%, transparent)",
  textAccentPrimary: "var(--primary-foreground)",
  textSuccessPrimary: "var(--primary)",
  borderSuccess: "color-mix(in oklab, var(--primary) 40%, transparent)",
  radiusS: "6px",
  radiusM: "8px",
  radiusL: "10px",
  radiusXl: "12px",
  radius2xl: "14px",
  radius3xl: "16px",
};

export const openUiLightTheme: Theme = {
  ...shared,
  ...palette(LIGHT_SERIES),
  background: "var(--background)",
  foreground: "var(--card)",
  popoverBackground: "var(--popover, var(--card))",
  sunk: "color-mix(in oklab, var(--foreground) 4%, transparent)",
  sunkDeep: "color-mix(in oklab, var(--foreground) 8%, transparent)",
  highlightSubtle: "color-mix(in oklab, var(--foreground) 3%, transparent)",
  highlight: "color-mix(in oklab, var(--foreground) 6%, transparent)",
};

export const openUiDarkTheme: Theme = {
  ...shared,
  ...palette(DARK_SERIES),
  background: "var(--background)",
  foreground: "var(--card)",
  popoverBackground: "var(--popover, var(--card))",
  sunk: "color-mix(in oklab, var(--foreground) 8%, transparent)",
  sunkDeep: "color-mix(in oklab, var(--foreground) 14%, transparent)",
  highlightSubtle: "color-mix(in oklab, var(--foreground) 6%, transparent)",
  highlight: "color-mix(in oklab, var(--foreground) 10%, transparent)",
  textAccentPrimary: "var(--primary-foreground)",
};
