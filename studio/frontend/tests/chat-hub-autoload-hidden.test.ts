// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  chatRouteKey,
  inHubAutoLoadChat,
} from "../src/features/chat/utils/hub-auto-load-chat.ts";

test("names the chat by its route, the thread winning over the project it is in", () => {
  assert.equal(chatRouteKey({ thread: "a" }), "thread:a");
  assert.equal(chatRouteKey({ thread: "a", project: "p" }), "thread:a");
  assert.equal(chatRouteKey({ new: "n1" }), "new:n1");
  assert.equal(chatRouteKey({ project: "p" }), "project:p");
  assert.equal(chatRouteKey({ compare: "c" }), "compare:c");
  assert.equal(chatRouteKey({}), "chat");
});

test("loads when the user is back in the saved chat that picked it", () => {
  const pick = { route: "thread:a", threadId: "a" };
  assert.equal(inHubAutoLoadChat(pick, "thread:a"), true);
});

test("a project chat reopened without its project still matches", () => {
  const pick = {
    route: chatRouteKey({ thread: "a", project: "p" }),
    threadId: "a",
  };
  assert.equal(inHubAutoLoadChat(pick, chatRouteKey({ thread: "a" })), true);
});

test("never loads in another chat", () => {
  assert.equal(
    inHubAutoLoadChat({ route: "thread:a", threadId: "a" }, "thread:b"),
    false,
  );
  // A blank chat's pick, then a saved chat opened instead.
  assert.equal(
    inHubAutoLoadChat({ route: "chat", threadId: null }, "thread:b"),
    false,
  );
  assert.equal(
    inHubAutoLoadChat({ route: "chat", threadId: "tmp" }, "thread:b"),
    false,
  );
  assert.equal(
    inHubAutoLoadChat({ route: "new:n1", threadId: null }, "new:n2"),
    false,
  );
});

test("a blank chat's pick loads when that blank chat is shown again", () => {
  assert.equal(
    inHubAutoLoadChat({ route: "chat", threadId: "tmp" }, "chat"),
    true,
  );
});

test("a draft's pick follows the draft to the thread its first save routes it to", () => {
  // The draft's thread is saved under the id it had when the quant was picked.
  assert.equal(
    inHubAutoLoadChat({ route: "chat", threadId: "x" }, "thread:x"),
    true,
  );
  assert.equal(
    inHubAutoLoadChat({ route: "new:n1", threadId: "x" }, "thread:x"),
    true,
  );
  assert.equal(
    inHubAutoLoadChat({ route: "project:p", threadId: "x" }, "thread:x"),
    true,
  );
});
