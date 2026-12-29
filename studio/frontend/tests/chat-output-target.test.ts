// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { findChatOutputTarget } from "../src/components/assistant-ui/chat-output-target.ts";

test("an edit jumps to its card or its own collapsed group when the reply also links to the file", () => {
  globalThis.CSS ??= { escape: (value: string) => value } as typeof CSS;
  const link = { getClientRects: () => [{}], closest: () => null };
  const otherGroup = { ...link, dataset: { chatPartStart: "0", chatPartEnd: "2" } };
  let groupFoldedIntoThinking = false;
  const thinking = { ...link, dataset: { chatPartStart: "3", chatPartEnd: "6" } };
  const editGroup = {
    ...link,
    dataset: { chatPartStart: "4", chatPartEnd: "6" },
    getClientRects: () => (groupFoldedIntoThinking ? [] : [{}]),
  };
  let groupOpen = true;
  const card = {
    ...link,
    // While the group closes its card still has a box.
    closest: () => (groupOpen ? null : editGroup),
    querySelector: () => null,
    querySelectorAll: () => [],
  };
  let cardMounted = true;
  const message = {
    querySelector: (selector: string) =>
      selector === '[data-chat-tool-call="update"]' && cardMounted ? card : null,
    querySelectorAll: (selector: string) => {
      if (selector === '[data-chat-sandbox-path="site.html"]') return [link];
      if (selector !== "[data-chat-part-start]") return [];
      return groupFoldedIntoThinking ? [otherGroup, thinking, editGroup] : [otherGroup, editGroup];
    },
  } as unknown as HTMLElement;
  const file = { partIndex: 5, toolCallId: "update" };
  const edit = { ...file, edited: true };

  assert.equal(findChatOutputTarget(message, file, "site.html"), link);
  assert.equal(findChatOutputTarget(message, edit, "site.html"), card);
  groupOpen = false;
  assert.equal(findChatOutputTarget(message, edit, "site.html"), editGroup);
  cardMounted = false;
  assert.equal(findChatOutputTarget(message, edit, "site.html"), editGroup);
  groupFoldedIntoThinking = true;
  assert.equal(findChatOutputTarget(message, edit, "site.html"), thinking);
});
