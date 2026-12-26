// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { MessageBox } from "../src/features/chat/live/message-box.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function box(text = "", dictation?: object) {
  return {
    text,
    getState() {
      return { text: this.text, dictation };
    },
    setText(text: string) {
      this.text = text;
    },
  };
}

function load({ pane = false, sideChat = false } = {}) {
  const own = box("mine");
  const editing = box("an older message");
  const { useAddToMessageBox, ...rest } = loadWithStubs<{
    useAddToMessageBox: () => (text: string) => void;
    shareMessageBox: (box: MessageBox) => () => void;
    mayAsk: (frame: object | null) => boolean;
  }>(new URL("../src/features/chat/live/message-box.ts", import.meta.url), {
    react: { useCallback: (callback: unknown) => callback },
    "@assistant-ui/react": {
      useAui: () => ({ composer: () => editing, thread: () => ({ composer: () => own }) }),
    },
    "../runtime-provider": { useInComparePane: () => pane || sideChat, useInDetachedChat: () => sideChat },
  });
  return { ...rest, own, editing, add: useAddToMessageBox() };
}

test("text goes to the box of its own chat, after a blank line", () => {
  const { own, editing, add } = load();
  add("hello");
  assert.equal(own.text, "mine\n\nhello");
  own.text = " \n";
  add("hello");
  assert.deepEqual([own.text, editing.text], ["hello", "an older message"]);
});

test("the same text again right after changes nothing", () => {
  const { own, add } = load();
  add("hello");
  add("hello");
  assert.equal(own.text, "mine\n\nhello");
  own.text = "say hello";
  add("hello");
  assert.equal(own.text, "say hello\n\nhello");
});

test("a page may ask once a second, and only just after a click or key press in it", () => {
  const [frame, other] = [{}, {}];
  let time = 0;
  const window = { document: { activeElement: frame as object | null }, userActivation: { isActive: true } as object | undefined };
  const { mayAsk } = load();
  const real = { document: globalThis.document, navigator: globalThis.navigator, now: performance.now };
  const set = (name: string, value: unknown) => Object.defineProperty(globalThis, name, { value, configurable: true });
  set("document", window.document);
  set("navigator", { get userActivation() { return window.userActivation; } });
  performance.now = () => time;
  try {
    assert.deepEqual([mayAsk(frame), mayAsk(frame)], [true, false]);
    time = 999;
    assert.equal(mayAsk(frame), false);
    time = 1000;
    assert.equal(mayAsk(frame), true);
    window.document.activeElement = other;
    assert.equal(mayAsk(other), true, "each page has a second of its own");
    time = 5000;
    assert.deepEqual([mayAsk(frame), mayAsk(null)], [false, false], "the keyboard is elsewhere");
    window.userActivation = { isActive: false };
    assert.equal(mayAsk(other), false, "nobody clicked");
    window.userActivation = undefined;
    assert.equal(mayAsk(other), false, "this browser can't say");
  } finally {
    set("document", real.document);
    set("navigator", real.navigator);
    performance.now = real.now;
  }
});
