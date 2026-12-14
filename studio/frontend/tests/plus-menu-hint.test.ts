// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  PLUS_MENU_HINT_PREFIX,
  type PlusMenuHintGate,
  type PlusMenuHintState,
  createPlusMenuHintLifecycle,
  plusMenuHintVisible,
  readPlusMenuHint,
  readPlusMenuHintFrom,
} from "../src/features/chat/plus-menu-hint-state.ts";
import { ACCOUNT_KEYED_PREFIXES } from "../src/lib/account-transition.ts";
import { enText } from "./helpers/en-text.ts";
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
  const at = source.indexOf('if (next === "tour") {');
  assert.notEqual(at, -1);
  const tourBranch = source.slice(at, source.indexOf("} else {", at));
  assert.ok(!tourBranch.includes("armPlusMenuHint"));
  assert.equal(source.match(/armPlusMenuHint\(\)/g)?.length, 2);
});

test("the last onboarding page's buttons finish into the model picker, Images or the tour", async () => {
  const dialog = await readSrcAsync(
    "features/onboarding/components/onboarding-dialog.tsx",
  );
  assert.match(dialog, /onPickModel=\{\(\) => finish\("model"\)\}/);
  // Create an image goes straight to Images, with neither the tour nor the picker.
  assert.match(dialog, /onCreateImage=\{\(\) => finish\("image"\)\}/);
  assert.match(
    dialog,
    /if \(next === "image"\) \{\s*void navigate\(\{ to: "\/images" \}\);\s*return;\s*\}/,
  );
  assert.match(
    dialog,
    /\} else \{\s*armPlusMenuHint\(\);\s*whenReady\(\(\) => triggerShortcut\("openModelPicker"\)\);/,
  );
  const steps = await readSrcAsync(
    "features/onboarding/components/onboarding-steps.tsx",
  );
  assert.match(steps, /onClick=\{onPickModel\}/);
  assert.match(steps, /onClick=\{onCreateImage\}/);
  // Show me around is a button that starts the tour, not a switch read at Start chatting.
  assert.match(dialog, /onTour=\{\(\) => finish\("tour"\)\}/);
  assert.match(steps, /onClick=\{onTour\}/);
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
  const labels = [...list.matchAll(/labelKey: "([^"]+)"/g)].map((m) =>
    enText(m[1]),
  );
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

function fakeStore(initial: PlusMenuHintState = null) {
  let value = initial;
  const writes: string[] = [];
  return {
    writes,
    read: () => value,
    write: (next: "pending" | "done") => {
      value = next;
      writes.push(next);
    },
  };
}

test("once drawn, the hint is stored as done but stays up until it leaves the screen", () => {
  const store = fakeStore();
  const hint = createPlusMenuHintLifecycle(store);
  hint.arm();
  assert.equal(hint.state(), "pending");
  hint.shown();
  assert.equal(store.read(), "done");
  assert.equal(hint.state(), "pending");
  hint.finish();
  assert.equal(hint.state(), "done");
});

test("a reload after the hint was drawn never shows it again", () => {
  const store = fakeStore();
  createPlusMenuHintLifecycle(store).arm();
  createPlusMenuHintLifecycle(store).shown();
  assert.equal(createPlusMenuHintLifecycle(store).state(), "done");
});

test("hidden for any reason, the hint does not come back in the same tab", () => {
  const hint = createPlusMenuHintLifecycle(fakeStore("pending"));
  hint.shown();
  hint.finish();
  hint.shown();
  assert.equal(hint.state(), "done");
});

test("onboarding never re-arms a hint that was shown or dismissed", () => {
  const store = fakeStore("done");
  const hint = createPlusMenuHintLifecycle(store);
  hint.arm();
  assert.equal(hint.state(), "done");
  assert.deepEqual(store.writes, []);
});

test("an account switch drops this tab's latch without touching the next account", () => {
  const store = fakeStore("pending");
  const hint = createPlusMenuHintLifecycle(store);
  hint.shown();
  hint.reset();
  assert.equal(hint.state(), "done");
  assert.deepEqual(store.writes, ["done"]);
});

test("the composer marks the hint shown and ends it when it hides", async () => {
  const source = await readSrcAsync("components/assistant-ui/thread.tsx");
  assert.ok(source.includes("usePlusMenuHintOnce(hintShown)"));
});

test("blocked storage reads as done even when it fails before the read", () => {
  const blocked = () => {
    throw new DOMException("denied", "SecurityError");
  };
  assert.equal(
    readPlusMenuHintFrom(blocked, () => "k"),
    "done",
  );
  assert.equal(
    readPlusMenuHintFrom(() => ({ getItem: () => "pending" }), blocked),
    "done",
  );
  assert.equal(
    readPlusMenuHintFrom(
      () => ({ getItem: () => "pending" }),
      () => "k",
    ),
    "pending",
  );
});

test("the hint anchors to the + button by ref, leaving its dropdown-menu-trigger slot intact", async () => {
  const thread = await readSrcAsync("components/assistant-ui/thread.tsx");
  assert.ok(
    thread.includes(
      "<PlusMenuHint open={hintShown} side={side} anchorRef={plusRef} />",
    ),
  );
  assert.ok(!thread.includes("</PlusMenuHint>"));
  const hint = await readSrcAsync("components/assistant-ui/plus-menu-hint.tsx");
  assert.ok(hint.includes("<PopoverAnchor virtualRef="));
  assert.ok(!hint.includes("<PopoverAnchor asChild"));
});
