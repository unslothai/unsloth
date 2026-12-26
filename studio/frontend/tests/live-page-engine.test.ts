// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";

import { pageEngine } from "../src/features/chat/live/page-engine.ts";
import { readSrc } from "./helpers/kit.ts";

const X11 = "Linux x86_64";
const CHROME = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.0.0 Safari/537.36";
const WEBKITGTK = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/60.5 Safari/605.1.15";
const SAFARI = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko)";
const IPHONE = "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko)";

for (const [name, platform, userAgent, engine, inBrowser, inApp] of [
  ["Chrome", "Win32", CHROME, "chromium", true, true],
  ["Edge, and the Windows app", "Win32", `${CHROME} Edg/152.0.0.0`, "chromium", true, true],
  ["Chromium on Linux", X11, CHROME.replace("Windows NT 10.0; Win64; x64", "X11; Linux x86_64").replace("Chrome/", "Chromium/"), "chromium", true, true],
  ["Chromium without a window", X11, CHROME.replace("Chrome/", "HeadlessChrome/"), "chromium", true, true],
  ["Chrome on Android", "Linux armv81", CHROME.replace("Windows NT 10.0; Win64; x64", "Linux; Android 16; K"), "chromium", true, true],
  // Only the app can end a page that froze the window.
  ["WebKitGTK", X11, WEBKITGTK, "webkitgtk", false, true],
  ["Firefox", X11, "Mozilla/5.0 (X11; Linux x86_64; rv:162.0) Gecko/20100101 Firefox/162.0", "firefox", false, false],
  ["Safari", "MacIntel", `${SAFARI} Version/26.0 Safari/605.1.15`, "webkit", false, false],
  ["the macOS app", "MacIntel", SAFARI, "webkit", false, false],
  ["Chrome on an iPhone", "iPhone", `${IPHONE} CriOS/152.0.0.0 Mobile/15E148 Safari/604.1`, "webkit", false, false],
  ["Firefox on an iPhone", "iPhone", `${IPHONE} FxiOS/162.0 Mobile/15E148 Safari/605.1.15`, "webkit", false, false],
  ["anything else", "", "Node.js/24", "unknown", false, false],
] as const) {
  test(`${name}: ${engine}, pages ${inBrowser ? "on" : inApp ? "only in the app" : "off"}`, () => {
    assert.deepEqual(pageEngine(platform, userAgent, false), { engine, pages: inBrowser });
    assert.deepEqual(pageEngine(platform, userAgent, true), { engine, pages: inApp });
  });
}

test("the flag is that answer, worked out once when the app loads", () => {
  assert.match(
    readSrc("components/assistant-ui/thread-feature-flags.ts"),
    /export const LIVE_PAGES_ENABLED =\s*typeof navigator !== "undefined" &&\s*pageEngine\(navigator\.platform, navigator\.userAgent, isTauri\)\.pages;/,
  );
});
