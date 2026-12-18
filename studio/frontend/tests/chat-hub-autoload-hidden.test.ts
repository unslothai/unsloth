// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  followDraftSave,
  hubAutoLoadChatKey,
} from "../src/features/chat/utils/hub-auto-load-chat.ts";

const drafts = { implicitKey: "single:implicit:d1", projectNonce: "n1" };
const key = (search: Parameters<typeof hubAutoLoadChatKey>[0], d = drafts) =>
  hubAutoLoadChatKey(search, d);

test("names saved chats by thread, whatever project they are opened from", () => {
  assert.equal(key({ thread: "a" }), "thread:a");
  assert.equal(key({ thread: "a", project: "p" }), "thread:a");
});

test("gives every draft its own key", () => {
  assert.equal(key({}), "single:implicit:d1");
  assert.equal(key({ new: "x" }), "new:x");
  assert.equal(key({ project: "p" }), "project:p:n1");
  // The next draft in the same project or on bare /chat gets a fresh nonce.
  assert.notEqual(
    key({ project: "p" }, { ...drafts, projectNonce: "n2" }),
    key({ project: "p" }),
  );
  assert.notEqual(
    key({}, { ...drafts, implicitKey: "single:implicit:d2" }),
    key({}),
  );
});

test("a pick follows its draft to the thread its first save routes it to", () => {
  for (const draft of [key({}), key({ new: "x" }), key({ project: "p" })]) {
    const saved = followDraftSave(
      draft,
      { key: draft, threadId: "t" },
      "thread:t",
    );
    assert.equal(saved, "thread:t");
    // The draft's key is retired: a later draft no longer matches the pick.
    assert.notEqual(saved, draft);
  }
});

test("a draft thread created only at the first send is followed too", () => {
  // The pick was made before the draft had a thread; the save is still seen when the route changes.
  const draft = key({ project: "p" });
  assert.equal(
    followDraftSave(draft, { key: draft, threadId: "t" }, "thread:t"),
    "thread:t",
  );
});

test("opening another chat from a draft does not move the pick", () => {
  const draft = key({});
  assert.equal(
    followDraftSave(draft, { key: draft, threadId: "t" }, "thread:b"),
    draft,
  );
  assert.equal(
    followDraftSave(draft, { key: draft, threadId: null }, "thread:b"),
    draft,
  );
});

test("only the pick made in that draft moves", () => {
  assert.equal(
    followDraftSave("thread:a", { key: key({}), threadId: "t" }, "thread:t"),
    "thread:a",
  );
  assert.equal(
    followDraftSave(null, { key: key({}), threadId: "t" }, "thread:t"),
    null,
  );
});
