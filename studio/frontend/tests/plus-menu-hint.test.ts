// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  PLUS_MENU_HINT_PREFIX,
  type PlusMenuHintGate,
  plusMenuHintVisible,
  readPlusMenuHint,
} from "../src/features/chat/plus-menu-hint-state.ts";
import { ACCOUNT_KEYED_PREFIXES } from "../src/lib/account-transition.ts";
import { readSrcAsync } from "./helpers/kit.ts";

const ready: PlusMenuHintGate = {
  state: "pending",
  modelReady: true,
  pickerOpen: false,
  plusOpen: false,
  onboarding: false,
  chatActive: true,
  messageCount: 0,
};

test("shows once a model is picked and the picker has closed", () => {
  assert.equal(plusMenuHintVisible(ready), true);
});

test("never stacks on the picker, the + menu or onboarding", () => {
  assert.equal(plusMenuHintVisible({ ...ready, pickerOpen: true }), false);
  assert.equal(plusMenuHintVisible({ ...ready, plusOpen: true }), false);
  assert.equal(plusMenuHintVisible({ ...ready, onboarding: true }), false);
});

test("waits for a usable model and an empty chat", () => {
  assert.equal(plusMenuHintVisible({ ...ready, modelReady: false }), false);
  assert.equal(plusMenuHintVisible({ ...ready, messageCount: 1 }), false);
  assert.equal(plusMenuHintVisible({ ...ready, chatActive: false }), false);
});

test("only an armed, unfinished hint shows", () => {
  assert.equal(plusMenuHintVisible({ ...ready, state: null }), false);
  assert.equal(plusMenuHintVisible({ ...ready, state: "done" }), false);
});

test("unreadable storage reads as done, never as a hint that cannot be dismissed", () => {
  const broken = {
    getItem: () => {
      throw new Error("blocked");
    },
  };
  assert.equal(readPlusMenuHint(broken, "k"), "done");
  assert.equal(readPlusMenuHint({ getItem: () => "junk" }, "k"), null);
});

test("the hint state is kept per account across sign-ins", () => {
  assert.ok(
    (ACCOUNT_KEYED_PREFIXES as readonly string[]).includes(
      PLUS_MENU_HINT_PREFIX,
    ),
  );
});

test("onboarding arms it only on the path without the tour", async () => {
  const source = await readSrcAsync(
    "features/onboarding/components/onboarding-dialog.tsx",
  );
  const tourBranch = source.slice(
    source.indexOf("if (tour) {"),
    source.indexOf("} else {", source.indexOf("if (tour) {")),
  );
  assert.ok(!tourBranch.includes("armPlusMenuHint"));
  assert.equal(source.match(/armPlusMenuHint\(\)/g)?.length, 2);
});

test("opening the + menu finishes the hint", async () => {
  const source = await readSrcAsync("components/assistant-ui/thread.tsx");
  const setter = source.slice(
    source.indexOf("const setPlusMenuOpen"),
    source.indexOf("const hintState"),
  );
  assert.ok(setter.includes("finishPlusMenuHint()"));
});

test("the hint lists only what the + menu holds, not the composer's own pills", async () => {
  const source = await readSrcAsync(
    "components/assistant-ui/plus-menu-hint.tsx",
  );
  const list = source.slice(
    source.indexOf("const FEATURES"),
    source.indexOf("] as const;"),
  );
  const labels = [...list.matchAll(/label: "([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(labels, [
    "Add files",
    "Chat with files",
    "Skills",
    "Deep research",
    "Browser use",
    "Computer use",
  ]);
  assert.match(list, /icon: \w+Icon/);
});
