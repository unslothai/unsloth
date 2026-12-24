// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TranslationKey } from "@/i18n";
import type { HolidayPhase } from "./season.ts";

export type HolidayWelcome = {
  key: TranslationKey;
  name?: string;
  sloth: string;
  enlarge?: boolean;
  holly?: boolean;
};

const HOLLY_CHANCE = 0.4;

const SANTA = "sloth christmas.webp";
const GIFT = "sloth christmas gift.webp";
const TREE = "sloth christmas tree.webp";
const DRINK = "large sloth drink.png";
const HEART = "large sloth heart.png";
const ENLARGED = new Set([TREE]);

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

const NEW_YEAR: Line = [
  "holiday.greeting.newYear",
  "holiday.greeting.newYearName",
  [GIFT, SANTA],
];

export function isChristmasDay(now: Date): boolean {
  return now.getMonth() === 11 && now.getDate() >= 24 && now.getDate() <= 26;
}

export function isNewYearDay(now: Date): boolean {
  const m = now.getMonth();
  const d = now.getDate();
  return (m === 11 && d === 31) || (m === 0 && d === 1);
}

function fixedLine(phase: HolidayPhase, now: Date): Line | null {
  if (phase !== "christmas") {
    return null;
  }
  if (isChristmasDay(now)) {
    return LINES.christmas[0];
  }
  return isNewYearDay(now) ? NEW_YEAR : null;
}

export function buildHolidayWelcome(
  phase: HolidayPhase,
  name: string,
  now: Date = new Date(),
): HolidayWelcome {
  const [key, namedKey, sloths] = fixedLine(phase, now) ?? pick(LINES[phase]);
  const sloth = pick(sloths);
  const enlarge = ENLARGED.has(sloth);
  const holly = phase === "christmas" && Math.random() < HOLLY_CHANCE;
  return name && namedKey
    ? { key: namedKey, name, sloth, enlarge, holly }
    : { key, sloth, enlarge, holly };
}
