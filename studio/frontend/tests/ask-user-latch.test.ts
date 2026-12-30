// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { beforeEach } from "node:test";

import {
  ASK_USER_LISTING_KEY,
  askUserListing,
  startsChat,
} from "../src/features/chat/utils/ask-user-latch.ts";

let saved: Record<string, string> = {};

function useStorage(setItem = (key: string, value: string) => void (saved[key] = value)) {
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: { getItem: (key: string) => saved[key] ?? null, setItem },
  });
}

beforeEach(() => {
  saved = {};
  useStorage();
});

test("only a chat without a reply yet starts the listing", () => {
  assert.equal(startsChat([]), true);
  assert.equal(startsChat([{ role: "user" }]), true);
  assert.equal(startsChat([{ role: "user" }, { role: "assistant" }, { role: "user" }]), false);
});

test("turning questions on mid-chat keeps the chat's tool list", () => {
  assert.deepEqual(askUserListing("a", false, true), { listed: false, off: false });
  assert.deepEqual(askUserListing("a", true, false), { listed: false, off: false });
  // A new chat takes the setting.
  assert.deepEqual(askUserListing("b", true, true), { listed: true, off: false });
});

test("turning questions off mid-chat keeps ask_user listed and shows none", () => {
  askUserListing("a", true, true);
  assert.deepEqual(askUserListing("a", false, false), { listed: true, off: true });
  assert.deepEqual(askUserListing("a", true, false), { listed: true, off: false });
});

test("the listing is saved, so a reload keeps it", () => {
  askUserListing("a", true, true);
  assert.deepEqual(JSON.parse(saved[ASK_USER_LISTING_KEY]), [["a", true]]);
});

test("a token count leaves the listing to the next send", () => {
  assert.deepEqual(askUserListing("a", true, false, false), { listed: true, off: false });
  assert.deepEqual(saved, {});
  assert.deepEqual(askUserListing("a", false, false), { listed: false, off: false });
});

test("sending the first message again takes the setting as it is now", () => {
  askUserListing("a", false, true);
  assert.deepEqual(askUserListing("a", true, true), { listed: true, off: false });
  assert.deepEqual(askUserListing("a", false, false), { listed: true, off: true });
});

test("a chat without an id follows the setting", () => {
  assert.deepEqual(askUserListing(null, true, false), { listed: true, off: false });
  assert.deepEqual(askUserListing(undefined, false, false), { listed: false, off: false });
  assert.deepEqual(saved, {});
});

test("past the cap the chat unused for longest is forgotten", () => {
  askUserListing("used", true, true);
  askUserListing("unused", true, true);
  for (let i = 0; i < 254; i += 1) askUserListing(`chat-${i}`, false, true);
  askUserListing("used", true, false);
  askUserListing("one more", false, true);
  assert.equal(JSON.parse(saved[ASK_USER_LISTING_KEY]).length, 256);
  assert.deepEqual(askUserListing("used", false, false, false), { listed: true, off: true });
  assert.deepEqual(askUserListing("unused", false, false, false), { listed: false, off: false });
});

test("damaged or full storage follows the setting", () => {
  saved[ASK_USER_LISTING_KEY] = "{not json";
  assert.deepEqual(askUserListing("a", true, false), { listed: true, off: false });
  saved[ASK_USER_LISTING_KEY] = '{"a":true}';
  assert.deepEqual(askUserListing("a", false, false), { listed: false, off: false });
  saved = {};
  useStorage(() => {
    throw new Error("quota");
  });
  assert.deepEqual(askUserListing("a", true, true), { listed: true, off: false });
});
