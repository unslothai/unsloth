// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { ACCOUNT_KEYED_PREFIXES } from "../src/lib/account-transition.ts";
import { readSrcAsync } from "./helpers/kit.ts";

const PREFIX = "unsloth_plus_menu_intro_dismissed:";
const SOURCE = "components/assistant-ui/plus-menu-announcement.tsx";

test("the + menu card's dismissal is stored per account and survives signing out", async () => {
  const source = await readSrcAsync(SOURCE);
  assert.ok(source.includes(`"${PREFIX}"`));
  assert.ok(source.includes("browserAccountKey()"));
  assert.ok((ACCOUNT_KEYED_PREFIXES as readonly string[]).includes(PREFIX));
});

test("Reset preferences does not bring a closed card back", async () => {
  const source = await readSrcAsync("features/settings/tabs/general-tab.tsx");
  assert.ok(!source.includes("unsloth_plus_menu_intro_dismissed"));
});

test("only the X dismisses: opening the menu leaves the card", async () => {
  const source = await readSrcAsync(SOURCE);
  const uses = source.match(/\bdismiss\b(?!ed)/g) ?? [];
  assert.equal(uses.length, 2);
  assert.ok(source.includes("onClick={dismiss}"));
});

test("the welcome screen shows the + menu card, and its button opens the panel", async () => {
  const thread = await readSrcAsync("components/assistant-ui/thread.tsx");
  assert.ok(thread.includes("<PlusMenuAnnouncement"));
  assert.ok(!thread.includes("ModelPickerAnnouncement"));
  assert.match(thread, /window\.addEventListener\(OPEN_PLUS_MENU_EVENT, open\)/);
  const source = await readSrcAsync(SOURCE);
  assert.match(source, /onCloseAutoFocus=\{\(event\) => \{[\s\S]*?openPlusMenu\(\);/);
});
