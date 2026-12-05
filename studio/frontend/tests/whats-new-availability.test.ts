// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { useWhatsNew } from "../src/components/update/whats-new-store.ts";

const read = (path: string) =>
  readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

// The dialog mounts only inside the credential gate; desktop update offers also show on the login screen.
test("release history cannot open while its dialog is not mounted", () => {
  useWhatsNew.setState({ open: false, available: false, offer: undefined });
  useWhatsNew.getState().show({ version: "0.1.922-beta" });
  assert.equal(useWhatsNew.getState().open, false);

  useWhatsNew.getState().setAvailable(true);
  useWhatsNew.getState().show({ version: "0.1.922-beta" });
  assert.equal(useWhatsNew.getState().open, true);
});

test("an unmounting dialog closes release history, so it does not reopen after sign-in", () => {
  useWhatsNew.setState({ open: false, available: true, offer: undefined });
  useWhatsNew.getState().show({ version: "0.1.922-beta" });
  useWhatsNew.getState().setAvailable(false);
  const state = useWhatsNew.getState();
  assert.equal(state.open, false);
  assert.equal(state.offer, undefined);
});

test("update surfaces offer What's new only while the dialog can open", () => {
  assert.match(
    read("components/update/whats-new-dialog.tsx"),
    /setAvailable\(true\);\s+return \(\) => setAvailable\(false\);/,
  );
  assert.match(
    read("components/tauri/update-banner.tsx"),
    /\{!showFailure && notesTargetVersion && notesAvailable \? \(/,
  );
  assert.match(
    read("components/update/update-pill.tsx"),
    /\{notesAvailable && \(\s+<Button/,
  );
  assert.match(
    read("components/web/update-banner.tsx"),
    /\{notesAvailable && \(\s+<Button/,
  );
});

// The fullscreen titlebar is translated off screen; a pill hosted there would hide every other offer surface.
test("the titlebar hosts no update pill in fullscreen", () => {
  assert.match(
    read("components/tauri/window-titlebar.tsx"),
    /\{!fullscreen && \(\s+<div[^>]*>\s+<UpdatePill slot="titlebar"/,
  );
});

// localStorage can exist and still throw on a read or write (quota, policy).
test("a storage failure while settling the update notice is contained", () => {
  assert.match(
    read("components/update/updated-notice.tsx"),
    /try \{\s+outcome = settle\(store, version\);\s+\} catch \{/,
  );
});
