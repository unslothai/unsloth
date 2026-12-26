// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";

import type { LiveColorSet } from "../src/features/chat/live/drawing-style.ts";
import { COLOR_THEMES, COLOR_THEME_IDS, type ColorThemeId } from "../src/features/settings/lib/color-themes.ts";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

installLocalStorageFake();
Object.assign(globalThis, { document: undefined });

const { colorsOnPage, colorsOnWhite, liveColors } = await import("../src/features/chat/live/live-colors.ts");
const { contrastRatio, hexLuminance, mixColors } = await import(
  "../src/features/settings/stores/appearance-custom-store.ts"
);

const indexCss = readSrc("index.css");
const SCHEMES = ["light", "dark"] as const;
type Scheme = (typeof SCHEMES)[number];

/** Some themes use a stronger accent for lines and small parts than the one they are listed with. */
function controlAccent(id: ColorThemeId, scheme: Scheme): string {
  const selector = `:root[data-palette="${id}"]${scheme === "dark" ? ".dark" : ":not(.dark)"} {`;
  let accent = COLOR_THEMES[id][scheme].accent;
  for (let at = indexCss.indexOf(selector); at >= 0; at = indexCss.indexOf(selector, at + 1)) {
    const block = indexCss.slice(at, indexCss.indexOf("}", at));
    accent = /\s--control-accent: (#[0-9a-f]{6});/.exec(block)?.[1] ?? accent;
  }
  return accent;
}

type Case = { name: string; behind: string; colors: LiveColorSet };

/** Both sets of every theme, as they are and with the text at the lowest contrast setting. */
function cases(): Case[] {
  return COLOR_THEME_IDS.flatMap((id) =>
    [0, 0.3].flatMap((faded) => {
      const { foreground, accent } = COLOR_THEMES[id].light;
      return [
        ...SCHEMES.map((scheme) => {
          const { background, foreground, surface = background } = COLOR_THEMES[id][scheme];
          const ink = mixColors(foreground, background, faded);
          const muted = mixColors(background, ink, 0.6);
          const tokens = { background, ink, muted, surface, accent: controlAccent(id, scheme) };
          return { name: `${id} ${scheme} ${faded}`, behind: background, colors: colorsOnPage(tokens, scheme) };
        }),
        {
          name: `${id} white ${faded}`,
          behind: "#ffffff",
          colors: colorsOnWhite(mixColors(foreground, "#ffffff", faded), accent),
        },
      ];
    }),
  );
}

function hue(hex: string): number {
  const [red, green, blue] = [1, 3, 5].map((at) => Number.parseInt(hex.slice(at, at + 2), 16));
  const high = Math.max(red, green, blue);
  const spread = high - Math.min(red, green, blue);
  if (spread === 0) return Number.NaN;
  if (high === red) return (((green - blue) / spread) * 60 + 360) % 360;
  return high === green ? ((blue - red) / spread) * 60 + 120 : ((red - green) / spread) * 60 + 240;
}

test("lines, the accent and the three meanings stand out 3 to 1 in every theme and on white", () => {
  for (const { name, behind, colors } of cases()) {
    for (const color of ["line", "accent", "good", "bad", "flow"] as const) {
      const ratio = contrastRatio(hexLuminance(colors[color]), hexLuminance(behind));
      assert.ok(ratio >= 3, `${name}: ${color} ${colors[color]} is ${ratio.toFixed(2)}:1 on ${behind}`);
    }
  }
});

test("good stays green, bad red and flow blue in every theme", () => {
  for (const { name, colors } of cases()) {
    const [good, bad, flow] = [hue(colors.good), hue(colors.bad), hue(colors.flow)];
    assert.ok(good >= 100 && good <= 165, `${name}: good ${colors.good} is at ${good.toFixed()}°`);
    assert.ok(bad >= 340 || bad <= 25, `${name}: bad ${colors.bad} is at ${bad.toFixed()}°`);
    assert.ok(flow >= 190 && flow <= 235, `${name}: flow ${colors.flow} is at ${flow.toFixed()}°`);
  }
});

test("the accent for controls is read from the stylesheet where a theme has one", () => {
  const own = COLOR_THEME_IDS.filter((id) =>
    SCHEMES.some((scheme) => controlAccent(id, scheme) !== COLOR_THEMES[id][scheme].accent),
  );
  assert.ok(own.length >= 8, own.join());
});

test("the colours keep their object until one of them changes", () => {
  assert.equal(liveColors(), liveColors());
  assert.equal(liveColors().still, false);
});
