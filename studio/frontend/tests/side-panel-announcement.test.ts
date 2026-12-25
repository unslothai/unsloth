// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { ACCOUNT_KEYED_PREFIXES } from "../src/lib/account-transition.ts";
import { readSrcAsync } from "./helpers/kit.ts";

test("only the X hides the side panel card, per account, and its last page opens the panel", async () => {
  const source = await readSrcAsync("components/assistant-ui/side-panel-announcement.tsx");
  const prefix = "unsloth_side_panel_intro_dismissed:";
  assert.ok(source.includes(`"${prefix}"`) && ACCOUNT_KEYED_PREFIXES.some((key) => key === prefix));
  assert.equal(source.match(/\bdismiss\b(?!ed)/g)?.length, 2);
  assert.match(source, /onCloseAutoFocus=\{\(event\) => \{[\s\S]*?openPanel\(\);/);
});

test("the card's artwork is a picture, not live blurs, which hold GPU memory in the Linux app", async () => {
  const source = await readSrcAsync("components/assistant-ui/side-panel-announcement.tsx");
  const artwork = source.slice(source.indexOf("const ARTWORK"), source.indexOf("const Bar"));
  assert.ok(artwork.includes("backgroundImage"));
  assert.doesNotMatch(artwork, /blur/);
  assert.match(artwork, /forced-colors:hidden/);
  for (const name of ["card", "intro", "intro-narrow"]) {
    for (const theme of ["dark", "light"]) {
      assert.ok(source.includes(`"@/assets/side-panel-${name}-${theme}.webp?inline"`), name);
    }
  }
});
