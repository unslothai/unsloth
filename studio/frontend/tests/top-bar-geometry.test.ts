// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { atDefaultUiScale, readSrc } from "./helpers/kit.ts";

const css = atDefaultUiScale(readSrc("index.css"));
const provider = atDefaultUiScale(readSrc("app/provider.tsx"));
const page = readSrc("features/chat/chat-page.tsx");
const panel = readSrc("features/browser/browser-panel.tsx");
const settings = readSrc("features/chat/chat-settings-sheet.tsx");
const toggle = readSrc("features/browser/browser-toggle.tsx");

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

test("every surface has one bar height with the same space above and below its controls", () => {
  for (const [surface, source] of Object.entries(SURFACES)) {
    const header = px(source, "--studio-chat-header-height");
    const control = px(source, "--studio-chat-control-height");
    assert.equal(header, 48, surface);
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

test("the panel's tab strip centres on the header's row, its line added below", () => {
  const strip = panel.match(/className="(browser-chrome relative z-40 [^"]*)"/)?.[1].split(" ");
  assert.ok(strip);
  assert.ok(strip.includes("h-[calc(var(--studio-chat-header-height,48px)+1px)]"));
  assert.ok(strip.includes("items-center") && strip.includes("border-b"));
  assert.deepEqual(strip.filter((name) => /^(pt|pb|py)-/.test(name)), []);
});

test("header, tabs, Run settings and the corner toggle end at one distance from the window's edge", () => {
  assert.match(readSrc("index.css"), /--studio-top-bar-end: calc\(10px \+ 2px \* var\(--ui-space-scale, 1\)\);/);
  // The header stops short of the thread's scrollbar, which Windows measures.
  assert.match(page, /pr-\[calc\(max\(0px,var\(--studio-top-bar-end\)-var\(--thread-scrollbar-gutter,10px\)\)\+/);
  assert.match(page, /right-\[calc\(var\(--studio-top-bar-end\)\+/);
  assert.match(panel, /pr-\[calc\(var\(--studio-top-bar-end\)\+/);
  assert.match(settings, /pr-\[var\(--studio-top-bar-end\)\]/);
});

test("one panel toggle stays mounted in the corner while every bar only leaves it room", () => {
  assert.equal(page.split("<BrowserToggleButton").length - 1, 1);
  assert.equal(page.split("{panelToggle}").length - 1, 1);
  assert.ok(page.indexOf("{panelToggle}") > page.indexOf("<ChatSettingsPanel"));
  // The header gives its room up as the panel's edge passes, so the buttons beside it never step aside.
  assert.match(page, /w-\[max\(0px,calc\(34px\*var\(--ui-space-scale,1\)-var\(--studio-side-panel-width,0px\)\)\)\]/);
  assert.match(panel, /besideChat \? \(\s*toggleOverStrip \? <span aria-hidden=\{true\}/);
  assert.match(toggle, /const closes = open && besideChat;/);
  assert.match(toggle, /if \(closes\) closeOrFloatBrowser\(\);/);
  // Easing off the closed surface's scale would bounce the strip's buttons.
  assert.match(page, /transitionProperty: browserDocked \? "opacity" : undefined/);
});

test("Run settings carry the header's other buttons, so opening them moves nothing", () => {
  assert.match(page, /\{actionsInSettings \? null : headerActions\}/);
  assert.match(page, /\{actionsInSettings \? null : researchToggle\}/);
  assert.match(page, /actionsBefore=\{actionsInSettings \? headerActions : null\}/);
  const row = settings.slice(settings.indexOf("{actionsBefore}"), settings.indexOf("{actionsAfter}"));
  assert.match(row, /aria-label=\{t\("runSettings\.close"\)\}/);
  assert.match(settings, /<div className="flex items-center gap-1 \*:shrink-0">\s*\{actionsBefore\}/);
});

test("Run settings beside an open panel start below the title bar and the header", () => {
  assert.match(
    page,
    /data-run-settings-dock=""\s*className="[^"]*top-\[calc\(var\(--studio-content-top-inset,0px\)\+var\(--studio-chat-header-height,48px\)\+4px\)\]/,
  );
});
