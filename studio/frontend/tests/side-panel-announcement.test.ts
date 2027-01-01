// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { ACCOUNT_KEYED_PREFIXES } from "../src/lib/account-transition.ts";
import { readSrcAsync } from "./helpers/kit.ts";

test("only the X hides the side panel card, per account, and its last page opens the panel", async () => {
  const source = await readSrcAsync("components/assistant-ui/side-panel-announcement.tsx");
  const state = await readSrcAsync("components/assistant-ui/side-panel-intro.ts");
  const prefix = "unsloth_side_panel_intro_dismissed:";
  assert.ok(state.includes(`"${prefix}"`) && ACCOUNT_KEYED_PREFIXES.some((key) => key === prefix));
  assert.equal(source.match(/\bdismissSidePanelIntro\b/g)?.length, 2);
  assert.match(source, /onDismiss=\{dismissSidePanelIntro\}/);
  assert.match(source, /onCloseAutoFocus=\{\(event\) => \{[\s\S]*?openPanel\(\);/);
});

test("the Create card and its popup wait until the side panel card is closed", async () => {
  const card = await readSrcAsync("components/assistant-ui/side-panel-announcement.tsx");
  assert.match(card, /if \(introduced\) \{\s*return onboarding \? null : <CreateAnnouncement/);
  const news = await readSrcAsync("features/create/create-news.tsx");
  assert.match(news, /const ready = useSidePanelIntroDone\(\);/);
  assert.match(news, /if \(!active \|\| onboarding \|\| !ready \|\|/);
  assert.match(news, /title: "Meet Unsloth Creative Studio"/);
  assert.match(await readSrcAsync("features/create/create-announcement.tsx"), /onDismiss=\{skipNews\}/);
});

test("the card's artwork is a picture, not live blurs, which hold GPU memory in the Linux app", async () => {
  const source = await readSrcAsync("components/intro-dialog.tsx");
  const artwork = source.slice(source.indexOf("const Backdrop"), source.indexOf("export const Bar"));
  assert.ok(artwork.includes("backgroundImage"));
  assert.doesNotMatch(artwork, /blur/);
  assert.match(artwork, /forced-colors:hidden/);
  for (const name of ["card-dark", "card-light", "intro-dark", "intro-light"]) {
    assert.ok(source.includes(`"@/assets/side-panel-${name}.webp?inline"`), name);
  }
});
