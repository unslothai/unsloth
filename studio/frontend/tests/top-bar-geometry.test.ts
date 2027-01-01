// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { atDefaultUiScale, readSrc } from "./helpers/kit.ts";

const css = atDefaultUiScale(readSrc("index.css"));
const provider = atDefaultUiScale(readSrc("app/provider.tsx"));

const desktopStyle = (name: string) => {
  const block = provider.match(new RegExp(`const ${name} = \\{[\\s\\S]*?\\} as CSSProperties;`))?.[0];
  assert.ok(block, name);
  return block;
};
const px = (source: string, name: string) => {
  const value = source.match(new RegExp(`${name}"?: "?(\\d+)px`))?.[1];
  assert.ok(value, name);
  return Number(value);
};
const SURFACES = {
  web: css,
  mac: desktopStyle("MAC_NATIVE_CHROME_STYLE"),
  "windows and linux": desktopStyle("CUSTOM_CHROME_STYLE"),
};

// Windows and Linux follow ChatGPT's 36px title bar over a 46px row.
const HEADER = { web: 44, mac: 44, "windows and linux": 46 };

test("every surface has one bar height with the same space above and below its controls", () => {
  for (const [surface, source] of Object.entries(SURFACES) as [keyof typeof SURFACES, string][]) {
    const header = px(source, "--studio-chat-header-height");
    const control = px(source, "--studio-chat-control-height");
    assert.equal(header, HEADER[surface], surface);
    assert.equal(control, 30, surface);
    assert.equal(px(source, "--studio-chat-header-padding-top"), (header - control) / 2, surface);
  }
});

test("the mac bar centres on the traffic lights and the navigation beside them", () => {
  const centre = px(SURFACES.mac, "--studio-chat-header-height") / 2;
  const { windows } = JSON.parse(
    readFileSync(new URL("../../src-tauri/tauri.conf.json", import.meta.url), "utf8"),
  ).app;
  // tao makes the title bar 14 + y tall and AppKit keeps the buttons' centre 16 from its bottom.
  assert.equal(windows[0].trafficLightPosition.y - 2, centre);
  const lowered =
    px(SURFACES.mac, "--studio-titlebar-navigation-margin-top") +
    px(SURFACES.mac, "--studio-titlebar-navigation-offset-y");
  assert.match(readSrc("components/navbar.tsx"), /\btop-px z-\[60\]/);
  assert.equal(1 + lowered + 30 / 2, centre);
});
