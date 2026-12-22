// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { ACCOUNT_KEYED_PREFIXES } from "../src/lib/account-transition.ts";
import { readSrcAsync } from "./helpers/kit.ts";

const PREFIX = "unsloth_side_panel_intro_dismissed:";
const source = await readSrcAsync(
  "components/assistant-ui/side-panel-announcement.tsx",
);

test("the side panel card's dismissal is per account, and only the X dismisses", async () => {
  assert.ok(
    source.includes(`"${PREFIX}"`) && source.includes("browserAccountKey()"),
  );
  assert.ok((ACCOUNT_KEYED_PREFIXES as readonly string[]).includes(PREFIX));
  assert.equal(source.match(/\bdismiss\b(?!ed)/g)?.length, 2);
  assert.ok(
    !(await readSrcAsync("features/settings/tabs/general-tab.tsx")).includes(
      PREFIX,
    ),
  );
});

test("the welcome screen shows it where the panel can open, and its last page opens the panel", async () => {
  assert.match(
    await readSrcAsync("components/assistant-ui/thread.tsx"),
    /<SidePanelAnnouncement/,
  );
  assert.match(source, /!panelAvailable\) \{\s*return null/);
  assert.match(
    source,
    /onCloseAutoFocus=\{\(event\) => \{[\s\S]*?openPanel\(\);/,
  );
});
