// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { runInNewContext } from "node:vm";

import { COLOR_THEMES } from "../src/features/settings/lib/color-themes.ts";
import { syncBrowserThemeColor } from "../src/features/settings/stores/theme-store.ts";
import { readText } from "./helpers/kit.ts";

test("the installed app lets the browser choose a fallback system bar color", () => {
  const manifest = JSON.parse(readText("../public/manifest.webmanifest"));
  assert.ok(!Object.hasOwn(manifest, "theme_color"));
});

test("boot sets the browser color from the resolved light or dark mode before CSS loads", () => {
  const html = readText("../index.html");
  const meta = html.match(/<meta name="theme-color" content="([^"]+)"\s*\/>/);
  assert.ok(meta?.[1]);
  assert.ok(html.indexOf(meta[0]) < html.indexOf('src="/theme-boot.js"'));
  const bootScript = readText("../public/theme-boot.js");
  const cases = [
    { storedTheme: "dark", systemDark: false, expected: "dark" },
    { storedTheme: "light", systemDark: true, expected: "light" },
    { storedTheme: "system", systemDark: true, expected: "dark" },
    { storedTheme: null, systemDark: false, expected: "light" },
    { storedTheme: null, systemDark: true, expected: "dark" },
  ] as const;

  for (const { storedTheme, systemDark, expected } of cases) {
    let color: string = meta[1];
    runInNewContext(bootScript, {
      localStorage: { getItem: (key: string) => (key === "theme" ? storedTheme : null) },
      matchMedia: () => ({ matches: systemDark }),
      document: {
        documentElement: { classList: { toggle() {} }, style: {} },
        querySelector: (selector: string) =>
          selector === 'meta[name="theme-color"]'
            ? {
                setAttribute: (_name: string, value: string) => {
                  color = value;
                },
              }
            : null,
      },
    });
    assert.equal(color, COLOR_THEMES.standard[expected].background);
  }
});

test("browser color follows the resolved background and retains its startup fallback while CSS is unavailable", (t) => {
  const meta = { content: "#181818" };
  const root = {};
  let background = "";
  const globals = globalThis as Record<string, unknown>;
  const { document, getComputedStyle } = globals;
  t.after(() => Object.assign(globals, { document, getComputedStyle }));
  globals.document = { documentElement: root, querySelector: () => meta };
  globals.getComputedStyle = (element: unknown) => {
    assert.equal(element, root);
    return {
      getPropertyValue: (property: string) => {
        assert.equal(property, "--background");
        return background;
      },
    };
  };

  syncBrowserThemeColor();
  assert.equal(meta.content, "#181818");
  background = " #141726 ";
  syncBrowserThemeColor();
  assert.equal(meta.content, "#141726");
  background = "#f6f7fc";
  syncBrowserThemeColor();
  assert.equal(meta.content, "#f6f7fc");
});
