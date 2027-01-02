// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Apply the stored theme before first paint. External classic script since CSP is script-src 'self'.
try {
  // Guarded reads so blocked localStorage still falls back to the OS preference.
  var theme = "system";
  var palette = null;
  try {
    theme = localStorage.getItem("theme") || "system";
    palette = localStorage.getItem("palette");
  } catch (e) {}
  var dark =
    theme === "dark" ||
    (theme !== "light" && matchMedia("(prefers-color-scheme: dark)").matches);
  var root = document.documentElement;
  root.classList.toggle("dark", dark);
  root.classList.toggle("light", !dark);
  root.style.colorScheme = dark ? "dark" : "light";
  // Use the standard dark background until the stylesheet can resolve the palette.
  if (dark) {
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", "#181818");
  }
  // Keep in sync with COLOR_THEME_IDS ("standard" sets no attribute).
  var palettes = [
    "blueberry", "butterfly-pea", "cherry",
    "cinnamon", "cotton-candy", "dragon-fruit", "earl-grey", "espresso",
    "honey", "licorice", "macaron", "matcha", "mint", "neon-cyberpunk",
    "oat-milk", "peach", "pina-paraiso", "plum", "tangerine", "taro",
    "wasabi", "yuzu", "trick-or-treat",
    "evergreen", "candy-cane", "gingerbread",
    "frost-night", "fireside",
  ];
  if (palettes.indexOf(palette) !== -1) {
    root.setAttribute("data-palette", palette);
  }
} catch (e) {}

// Firefox for Android colors an installed app's system bars from the manifest, not the theme-color meta.
try {
  if (/Android.*Firefox\//.test(navigator.userAgent)) {
    document.querySelector('link[rel="manifest"]').href =
      "/manifest-" + (dark ? "dark" : "light") + ".webmanifest";
  }
} catch (e) {}

// Set client-mac from the browser OS, not the server, before paint so Inter never flashes.
try {
  if (/Macintosh/.test(navigator.userAgent)) {
    document.documentElement.classList.add("client-mac");
  }
} catch (e) {}

// One screen pixel in CSS px, for slider tracks (index.css); re-run when the zoom changes.
try {
  (function px() {
    var r = devicePixelRatio || 1;
    document.documentElement.style.setProperty("--device-px", 1 / r + "px");
    matchMedia("(resolution:" + r + "dppx)").addEventListener("change", px, { once: true });
  })();
} catch (e) {}
