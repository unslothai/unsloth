// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Tokens live in index.css under html[data-palette]. Keep ids in sync with public/theme-boot.js and
// the backend `palette` Literal in routes/settings.py.

export const UNSLOTH_THEME_IDS = ["standard"] as const;

export const FLAVOR_THEME_IDS = [
  "matcha",
  "espresso",
  "butterfly-pea",
  "cherry",
  "earl-grey",
  "neon-cyberpunk",
  "macaron",
  "trick-or-treat",
  "mint",
  "taro",
  "licorice",
  "blueberry",
  "tangerine",
  "honey",
  "plum",
  "wasabi",
  "oat-milk",
  "cinnamon",
  "dragon-fruit",
  "peach",
  "yuzu",
  "cotton-candy",
  "pina-paraiso",
] as const;

// Seasonal: offered from 1 Dec to the end of February (features/holiday), then they fall back to Standard.
export const CHRISTMAS_THEME_IDS = [
  "evergreen",
  "santa-hat",
  "candy-cane",
  "gingerbread",
  "tinsel",
  "wrapped",
] as const;

export const WINTER_THEME_IDS = [
  "snowfall",
  "glacier",
  "northern-lights",
  "frost-night",
  "fireside",
] as const;

export const HOLIDAY_THEME_IDS = [
  ...CHRISTMAS_THEME_IDS,
  ...WINTER_THEME_IDS,
] as const;

export type HolidayThemeId = (typeof HOLIDAY_THEME_IDS)[number];

export const COLOR_THEME_IDS = [
  ...UNSLOTH_THEME_IDS,
  ...FLAVOR_THEME_IDS,
  ...HOLIDAY_THEME_IDS,
] as const;

export type ColorThemeId = (typeof COLOR_THEME_IDS)[number];

export type ThemeModeColors = {
  accent: string;
  background: string;
  foreground: string;
  surface?: string;
};

type ColorThemeMeta = {
  name?: string;
  light: ThemeModeColors;
  dark: ThemeModeColors;
};

export const COLOR_THEMES: Record<ColorThemeId, ColorThemeMeta> = {
  standard: {
    light: { accent: "#17b88b", background: "#fefefd", foreground: "#0f1114" },
    dark: { accent: "#17b88b", background: "#181818", foreground: "#fcfcfc" },
  },
  matcha: {
    name: "Matcha",
    light: {
      accent: "#437a22",
      background: "#f6f8f1",
      foreground: "#1d2618",
      surface: "#eef2e6",
    },
    dark: {
      accent: "#8cc265",
      background: "#151a15",
      foreground: "#e1ead9",
      surface: "#1b221b",
    },
  },
  espresso: {
    name: "Espresso Amore",
    light: {
      accent: "#8a5a33",
      background: "#faf6f2",
      foreground: "#2b201a",
      surface: "#f3ece5",
    },
    dark: {
      accent: "#d69a5e",
      background: "#1c1613",
      foreground: "#eadfd6",
      surface: "#251d19",
    },
  },
  blueberry: {
    name: "Blueberry",
    light: {
      accent: "#4a5bdc",
      background: "#f6f7fc",
      foreground: "#1c2140",
      surface: "#eef0f9",
    },
    dark: {
      accent: "#7c8cff",
      background: "#141726",
      foreground: "#dde2f5",
      surface: "#1b1f33",
    },
  },
  cherry: {
    name: "Cherry",
    light: {
      accent: "#c8102e",
      background: "#fdf6f6",
      foreground: "#300f12",
      surface: "#f9ebeb",
    },
    dark: {
      accent: "#ff4d5e",
      background: "#1b1112",
      foreground: "#f4dfe0",
      surface: "#241718",
    },
  },
  honey: {
    name: "Honey",
    light: {
      accent: "#c98a00",
      background: "#fdf9ef",
      foreground: "#2a2310",
      surface: "#f8f1de",
    },
    dark: {
      accent: "#f2b631",
      background: "#1a1710",
      foreground: "#f0e6cf",
      surface: "#231f15",
    },
  },
  "neon-cyberpunk": {
    name: "Neon Cyberpunk",
    light: {
      accent: "#0a0a0f",
      background: "#f0fbfc",
      foreground: "#0a0a0f",
      surface: "#e2f6f8",
    },
    dark: {
      accent: "#fcee0a",
      background: "#070b14",
      foreground: "#eafcff",
      surface: "#0d1424",
    },
  },
  macaron: {
    name: "Macaron",
    light: {
      accent: "#d61f55",
      background: "#fdf6f8",
      foreground: "#33121d",
      surface: "#f9ecf0",
    },
    dark: {
      accent: "#ff4f7b",
      background: "#1d1216",
      foreground: "#f3e0e6",
      surface: "#26181d",
    },
  },
  "pina-paraiso": {
    name: "Piña Paraíso",
    light: {
      accent: "#f2b800",
      background: "#fffcf0",
      foreground: "#2c2410",
      surface: "#fbf5df",
    },
    dark: {
      accent: "#ffd23f",
      background: "#17150c",
      foreground: "#f6efd6",
      surface: "#201d11",
    },
  },
  mint: {
    name: "Mint",
    light: {
      accent: "#0f9e80",
      background: "#f3f9f7",
      foreground: "#12302a",
      surface: "#e9f4f1",
    },
    dark: {
      accent: "#4fd1b3",
      background: "#111b1a",
      foreground: "#dcefeb",
      surface: "#172322",
    },
  },
  taro: {
    name: "Ube Chiffon",
    light: {
      accent: "#7b5fc4",
      background: "#f9f7fc",
      foreground: "#241d33",
      surface: "#f1edf8",
    },
    dark: {
      accent: "#b69cf0",
      background: "#17141f",
      foreground: "#e6e0f2",
      surface: "#1e1a28",
    },
  },
  licorice: {
    name: "Licorice",
    light: {
      accent: "#d12d34",
      background: "#fafafa",
      foreground: "#111114",
      surface: "#f2f2f3",
    },
    dark: {
      accent: "#e5484d",
      background: "#0e0e10",
      foreground: "#ececf1",
      surface: "#16161a",
    },
  },
  "butterfly-pea": {
    name: "Butterfly Pea",
    light: {
      accent: "#0077c8",
      background: "#f4f9fd",
      foreground: "#0f2233",
      surface: "#e9f2fa",
    },
    dark: {
      accent: "#38b6ff",
      background: "#0f1520",
      foreground: "#dcebf8",
      surface: "#141c2a",
    },
  },
  tangerine: {
    name: "Tangerine Dreams",
    light: {
      accent: "#e36a00",
      background: "#fdf8f3",
      foreground: "#2f1f10",
      surface: "#f9efe5",
    },
    dark: {
      accent: "#ff8c2b",
      background: "#1b1510",
      foreground: "#f3e5d6",
      surface: "#241c15",
    },
  },
  "earl-grey": {
    name: "Earl Grey",
    light: {
      accent: "#4f6b8a",
      background: "#f6f7f9",
      foreground: "#1c2129",
      surface: "#eceff3",
    },
    dark: {
      accent: "#9db4cf",
      background: "#15171b",
      foreground: "#e2e6ec",
      surface: "#1c1f24",
    },
  },
  plum: {
    name: "Plum Praline",
    light: {
      accent: "#8b3fd1",
      background: "#fbf7fd",
      foreground: "#2a1836",
      surface: "#f4ecf8",
    },
    dark: {
      accent: "#c77dff",
      background: "#1a1320",
      foreground: "#eadff2",
      surface: "#22192a",
    },
  },
  wasabi: {
    name: "Lime",
    light: {
      accent: "#4f7d00",
      background: "#f8faf2",
      foreground: "#1a2410",
      surface: "#eef3e3",
    },
    dark: {
      accent: "#b4e33d",
      background: "#121710",
      foreground: "#e3eed8",
      surface: "#181f15",
    },
  },
  "oat-milk": {
    name: "Oat",
    light: {
      accent: "#86683f",
      background: "#fbf8f3",
      foreground: "#2e2921",
      surface: "#f4efe7",
    },
    dark: {
      accent: "#d9b98c",
      background: "#1d1b18",
      foreground: "#ece6dc",
      surface: "#25221e",
    },
  },
  cinnamon: {
    name: "Cinnamon",
    light: {
      accent: "#a8461f",
      background: "#fcf7f4",
      foreground: "#2e1a12",
      surface: "#f6ece6",
    },
    dark: {
      accent: "#e8804f",
      background: "#1b1411",
      foreground: "#f0e1d8",
      surface: "#241b17",
    },
  },
  "dragon-fruit": {
    name: "Dragon Fruit",
    light: {
      accent: "#c2127f",
      background: "#fdf6fa",
      foreground: "#300c24",
      surface: "#f8eaf3",
    },
    dark: {
      accent: "#ff3da8",
      background: "#1c0f18",
      foreground: "#f8e0ef",
      surface: "#261420",
    },
  },
  peach: {
    name: "Peach",
    light: {
      accent: "#e0703d",
      background: "#fdf7f3",
      foreground: "#33211a",
      surface: "#f9eee7",
    },
    dark: {
      accent: "#ffa07a",
      background: "#1c1614",
      foreground: "#f2e4dc",
      surface: "#251d1a",
    },
  },
  yuzu: {
    name: "Yuzu",
    light: {
      accent: "#d4c400",
      background: "#fcfcf2",
      foreground: "#22260f",
      surface: "#f5f6e4",
    },
    dark: {
      accent: "#e8dd3a",
      background: "#16170f",
      foreground: "#eeefd8",
      surface: "#1e2015",
    },
  },
  "cotton-candy": {
    name: "Cotton Candy",
    light: {
      accent: "#c2378f",
      background: "#fdf8fb",
      foreground: "#2a1830",
      surface: "#f7eef6",
    },
    dark: {
      accent: "#ff8fd0",
      background: "#1a1420",
      foreground: "#f5e4f4",
      surface: "#221a29",
    },
  },
  "trick-or-treat": {
    name: "Trick or Treat",
    light: {
      accent: "#f0b400",
      background: "#f8f2ff",
      foreground: "#1f0b33",
      surface: "#efe3ff",
    },
    dark: {
      accent: "#ffc400",
      background: "#1a0b24",
      foreground: "#fff4d6",
      surface: "#251135",
    },
  },
  evergreen: {
    name: "Evergreen",
    light: {
      accent: "#1f7a2c",
      background: "#f3f8f1",
      foreground: "#0f2a12",
      surface: "#e5f1e1",
    },
    dark: {
      accent: "#3ec95a",
      background: "#0d1a10",
      foreground: "#e6f5e8",
      surface: "#13241a",
    },
  },
  "santa-hat": {
    name: "Santa Hat",
    light: {
      accent: "#b8231b",
      background: "#fff6f4",
      foreground: "#3a0b08",
      surface: "#ffe7e3",
    },
    dark: {
      accent: "#ff5247",
      background: "#1c0807",
      foreground: "#fff0ec",
      surface: "#29100e",
    },
  },
  "candy-cane": {
    name: "Candy Cane",
    light: {
      accent: "#c8102e",
      background: "#fff7f8",
      foreground: "#3a0610",
      surface: "#ffe8ec",
    },
    dark: {
      accent: "#ff5268",
      background: "#1d0b0e",
      foreground: "#fff0f2",
      surface: "#2a1116",
    },
  },
  gingerbread: {
    name: "Gingerbread",
    light: {
      accent: "#8f4f1e",
      background: "#fdf6ee",
      foreground: "#2e1808",
      surface: "#f5e7d6",
    },
    dark: {
      accent: "#e3a271",
      background: "#1b120b",
      foreground: "#fbeee2",
      surface: "#281a10",
    },
  },
  tinsel: {
    name: "Tinsel",
    light: {
      accent: "#7f5f00",
      background: "#fffbec",
      foreground: "#2e2400",
      surface: "#fff1c9",
    },
    dark: {
      accent: "#ffcc1a",
      background: "#16130a",
      foreground: "#fff7d6",
      surface: "#221d0e",
    },
  },
  wrapped: {
    name: "Wrapped",
    light: {
      accent: "#ad1d7e",
      background: "#fff4fa",
      foreground: "#33082a",
      surface: "#ffe4f3",
    },
    dark: {
      accent: "#ff62c3",
      background: "#1a0b18",
      foreground: "#ffeef8",
      surface: "#261124",
    },
  },
  snowfall: {
    name: "Snowfall",
    light: {
      accent: "#1d67a3",
      background: "#f4f9fe",
      foreground: "#0d2133",
      surface: "#e4f1fb",
    },
    dark: {
      accent: "#8fd2fb",
      background: "#0c1620",
      foreground: "#eaf6ff",
      surface: "#14212e",
    },
  },
  glacier: {
    name: "Glacier",
    light: {
      accent: "#0b6b85",
      background: "#f1fbfd",
      foreground: "#062a33",
      surface: "#ddf2f7",
    },
    dark: {
      accent: "#67e8f9",
      background: "#08191e",
      foreground: "#e6fcff",
      surface: "#0e252c",
    },
  },
  "northern-lights": {
    name: "Northern Lights",
    light: {
      accent: "#0a7565",
      background: "#f1fbf8",
      foreground: "#06251f",
      surface: "#ddf3ed",
    },
    dark: {
      accent: "#34e3b8",
      background: "#081512",
      foreground: "#e3fff7",
      surface: "#0f211c",
    },
  },
  "frost-night": {
    name: "Frost Night",
    light: {
      accent: "#2a47a6",
      background: "#f3f6ff",
      foreground: "#0b1433",
      surface: "#e4e9ff",
    },
    dark: {
      accent: "#86a2ff",
      background: "#090e1f",
      foreground: "#e8edff",
      surface: "#11192e",
    },
  },
  fireside: {
    name: "Fireside",
    light: {
      accent: "#a8420b",
      background: "#fff7f0",
      foreground: "#2e1406",
      surface: "#ffe9d8",
    },
    dark: {
      accent: "#ff8a3d",
      background: "#1a0f09",
      foreground: "#fff1e6",
      surface: "#26170e",
    },
  },
};

const COLOR_THEME_ID_SET: ReadonlySet<string> = new Set(COLOR_THEME_IDS);

const HOLIDAY_THEME_ID_SET: ReadonlySet<string> = new Set(HOLIDAY_THEME_IDS);

export function isHolidayThemeId(value: unknown): value is HolidayThemeId {
  return typeof value === "string" && HOLIDAY_THEME_ID_SET.has(value);
}

export function isColorThemeId(value: unknown): value is ColorThemeId {
  return typeof value === "string" && COLOR_THEME_ID_SET.has(value);
}
