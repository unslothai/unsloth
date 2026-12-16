// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TranslationKey } from "@/i18n";
import type { HolidayPhase } from "./season.ts";

export type HolidayWelcome = {
  key: TranslationKey;
  name?: string;
  sloth: string;
  enlarge?: boolean;
};

// Michael's Drive art, cropped and saved as 192 px WebP in public/Sloth emojis/.
const SANTA = "sloth christmas.webp";
const GIFT = "sloth christmas gift.webp";
const TREE = "sloth christmas tree.webp";
const DRINK = "large sloth drink.png";
const HEART = "large sloth heart.png";
// The tree scene is wide, so it fills less of its square and renders a little larger.
const ENLARGED = new Set([TREE]);

// [key, key with {name} or null, sloths to pick from]
type Line = [TranslationKey, TranslationKey | null, string[]];

const LINES: Record<HolidayPhase, Line[]> = {
  christmas: [
    ["holiday.greeting.merry", "holiday.greeting.merryName", [SANTA, TREE]],
    ["holiday.greeting.hoHoHo", null, [SANTA]],
    ["holiday.greeting.unwrap", null, [GIFT]],
    ["holiday.greeting.cozy", null, [TREE, GIFT]],
  ],
  winter: [
    ["holiday.greeting.letItSnow", null, [DRINK]],
    ["holiday.greeting.warmDrink", null, [DRINK]],
    ["holiday.greeting.snowDay", null, [HEART, DRINK]],
    ["holiday.greeting.letItSnow", "holiday.greeting.helloName", [HEART]],
  ],
};

const pick = <T>(items: readonly T[]): T =>
  items[Math.floor(Math.random() * items.length)];

export function pickHolidaySloth(phase: HolidayPhase): {
  sloth: string;
  enlarge: boolean;
} {
  const sloth = phase === "christmas" ? pick([SANTA, GIFT]) : DRINK;
  return { sloth, enlarge: ENLARGED.has(sloth) };
}

export function buildHolidayWelcome(
  phase: HolidayPhase,
  name: string,
): HolidayWelcome {
  const [key, namedKey, sloths] = pick(LINES[phase]);
  const sloth = pick(sloths);
  const enlarge = ENLARGED.has(sloth);
  return name && namedKey
    ? { key: namedKey, name, sloth, enlarge }
    : { key, sloth, enlarge };
}
