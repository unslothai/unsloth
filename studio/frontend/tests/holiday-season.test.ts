// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  buildHolidayWelcome,
  isChristmasDay,
  isNewYearDay,
} from "../src/features/holiday/holiday-greetings.ts";
import {
  msUntilPhaseChange,
  phaseOn,
  seasonId,
} from "../src/features/holiday/season.ts";
import {
  COLOR_THEMES,
  HOLIDAY_THEME_IDS,
  isHolidayThemeId,
} from "../src/features/settings/lib/color-themes.ts";
import { en } from "../src/i18n/locales/en.ts";

const day = (y: number, m: number, d: number, h = 12) =>
  new Date(y, m - 1, d, h);

test("Christmas runs 1 Dec to 6 Jan, winter 7 Jan to the end of February", () => {
  assert.equal(phaseOn(day(2026, 11, 30, 23)), null);
  assert.equal(phaseOn(day(2026, 12, 1, 0)), "christmas");
  assert.equal(phaseOn(day(2026, 12, 25)), "christmas");
  assert.equal(phaseOn(day(2027, 1, 6, 23)), "christmas");
  assert.equal(phaseOn(day(2027, 1, 7, 0)), "winter");
  assert.equal(phaseOn(day(2028, 2, 29)), "winter");
  assert.equal(phaseOn(day(2027, 3, 1, 0)), null);
  assert.equal(phaseOn(day(2027, 7, 4)), null);
});

test("a season keeps one id from December to February, so Remove now lasts until next December", () => {
  assert.equal(seasonId(day(2026, 12, 16)), "2026");
  assert.equal(seasonId(day(2027, 1, 10)), "2026");
  assert.equal(seasonId(day(2027, 2, 28)), "2026");
  assert.equal(seasonId(day(2027, 12, 1)), "2027");
});

test("the next phase boundary is the nearest of 7 Jan, 1 Mar and 1 Dec", () => {
  const at = (from: Date, to: Date) =>
    assert.equal(msUntilPhaseChange(from), to.getTime() - from.getTime());
  at(day(2026, 12, 16), new Date(2027, 0, 7));
  at(day(2027, 1, 20), new Date(2027, 2, 1));
  at(day(2027, 6, 1), new Date(2027, 11, 1));
  assert.ok(msUntilPhaseChange(new Date(2027, 0, 7)) > 0);
});

test("holiday palettes are one registered, named list", () => {
  assert.equal(new Set(HOLIDAY_THEME_IDS).size, HOLIDAY_THEME_IDS.length);
  for (const id of HOLIDAY_THEME_IDS) {
    assert.ok(isHolidayThemeId(id), id);
    assert.ok(COLOR_THEMES[id].name, `${id} has a name`);
  }
  assert.equal(isHolidayThemeId("standard"), false);
  assert.equal(isHolidayThemeId("trick-or-treat"), false);
});

test("named greetings keep the {name} placeholder", () => {
  assert.match(en.holiday.greeting.merryName, /\{name\}/);
  assert.match(en.holiday.greeting.helloName, /\{name\}/);
});

test("24-26 December always wish Merry Christmas, with the name when there is one", () => {
  for (const day of [24, 25, 26]) {
    for (let i = 0; i < 40; i++) {
      const now = new Date(2026, 11, day, 10);
      assert.equal(
        buildHolidayWelcome("christmas", "", now).key,
        "holiday.greeting.merry",
      );
      const named = buildHolidayWelcome("christmas", "Ada", now);
      assert.equal(named.key, "holiday.greeting.merryName");
      assert.equal(named.name, "Ada");
    }
  }
});

test("the rest of the season still varies the Christmas greeting", () => {
  const keys = new Set<string>();
  for (let i = 0; i < 200; i++) {
    keys.add(buildHolidayWelcome("christmas", "", new Date(2026, 11, 16)).key);
  }
  assert.ok(keys.size > 1, [...keys].join());
  assert.ok(!isChristmasDay(new Date(2026, 11, 23)));
  assert.ok(!isChristmasDay(new Date(2026, 11, 27)));
});

test("31 December and 1 January always wish Happy New Year, with the name when there is one", () => {
  for (const now of [new Date(2026, 11, 31, 9), new Date(2027, 0, 1, 23)]) {
    for (let i = 0; i < 40; i++) {
      assert.equal(
        buildHolidayWelcome("christmas", "", now).key,
        "holiday.greeting.newYear",
      );
      const named = buildHolidayWelcome("christmas", "Ada", now);
      assert.equal(named.key, "holiday.greeting.newYearName");
      assert.equal(named.name, "Ada");
    }
  }
  assert.ok(!isNewYearDay(new Date(2026, 11, 30)));
  assert.ok(!isNewYearDay(new Date(2027, 0, 2)));
});

test("importing a theme with a holiday palette records the palette to return to", async () => {
  const { loadWithStubs } = await import("./helpers/module-stubs.ts");
  const picked: string[] = [];
  const set: string[] = [];
  const snapshot = loadWithStubs<
    typeof import("../src/features/settings/appearance-theme/snapshot.ts")
  >(new URL("../src/features/settings/appearance-theme/snapshot.ts", import.meta.url), {
    "@/features/chat-background": { useMaterialStore: { setState: () => undefined } },
    "@/lib/base64-bytes": {},
    "@/lib/image-fit": {},
    "@/lib/native-files": {},
    "../../holiday/holiday-store.ts": { pickHolidayTheme: (id: string) => picked.push(id) },
    "../lib/color-themes.ts": { isHolidayThemeId: (id: string) => id === "evergreen" },
    "../lib/client-prefs-pending.ts": { forcePending: (_: string, __: string[], run: () => void) => run() },
    "../stores/appearance-custom-store.ts": {
      useAppearanceCustomStore: { getState: () => ({ replaceAll: () => undefined }) },
    },
    "../stores/theme-store.ts": { setPalette: (id: string) => set.push(id) },
    "./theme-file.ts": {},
  });
  const glass = { material: "solid", style: "liquid-3d", strength: { light: 20, dark: 80 }, lens: 0, menus: false, scope: "all" };
  snapshot.applyAppearanceSnapshot({ palette: "evergreen", customization: {}, glass } as never);
  snapshot.applyAppearanceSnapshot({ palette: "matcha", customization: {}, glass } as never);
  assert.deepEqual(picked, ["evergreen"]);
  assert.deepEqual(set, ["matcha"]);
});
