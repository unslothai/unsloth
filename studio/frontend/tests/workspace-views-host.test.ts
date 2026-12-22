// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("the surface registry knows nothing of chat: a host feeds each view's availability", () => {
  assert.doesNotMatch(readSrc("features/browser/surfaces.ts"), /from ["'][^"']*(features\/chat|\.\.\/chat)/);
  const registered = readSrc("features/chat/workspace-surfaces.tsx");
  assert.equal(registered.match(/useTarget: \(given\) =>/g)?.length, registered.match(/useSurfaceHost\(given\)/g)?.length);
});

test("the step list has one name wherever it shows, in every language", async () => {
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  for (const file of readdirSync(dir)) {
    const [locale] = Object.values(await import(new URL(file, dir).href)) as (typeof import("../src/i18n/locales/en.ts").en)[];
    assert.ok(locale.browser.surfaces.plan, file);
    assert.equal(locale.chatFiles.summary.plan, locale.browser.surfaces.plan, file);
  }
});
