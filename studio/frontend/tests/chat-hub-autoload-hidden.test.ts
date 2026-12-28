// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  followDraftSave,
  heldPickAfterDelete,
  hubAutoLoadChatKey,
  hubAutoLoadStillWanted,
  stepShownDraft,
} from "../src/features/chat/utils/hub-auto-load-chat.ts";

const drafts = { implicitKey: "single:implicit:d1", projectNonce: "n1" };
const key = (search: Parameters<typeof hubAutoLoadChatKey>[0], d = drafts) =>
  hubAutoLoadChatKey(search, d);

test("names saved chats by thread, whatever project they are opened from", () => {
  assert.equal(key({ thread: "a" }), "thread:a");
  assert.equal(key({ thread: "a", project: "p" }), "thread:a");
});

test("a split download belongs to the selected chat, not the main route", () => {
  for (const route of [{ thread: "a" }, { new: "n" }, { project: "p" }, {}]) {
    const picked = hubAutoLoadChatKey(route, { ...drafts, focusedSplitId: "b" });
    assert.equal(picked, key({ thread: "b" }));
    assert.notEqual(picked, key(route));
  }
});

test("gives every draft its own key", () => {
  assert.equal(key({}), "single:implicit:d1");
  assert.equal(key({ new: "x" }), "new:x");
  assert.equal(key({ project: "p" }), "project:p:n1");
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
    assert.notEqual(saved, draft);
  }
});

test("a draft thread created only at the first send is followed too", () => {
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

test("a held pick yields to any later selection, the API page's included", () => {
  const pick = { originCheckpoint: "unsloth/Qwen3-0.6B-GGUF", originGgufVariant: "Q4_K_M", intent: 3 };
  const now = { checkpoint: "unsloth/qwen3-0.6b-gguf", ggufVariant: "Q4_K_M", intent: 3 };
  assert.equal(hubAutoLoadStillWanted(pick, now), true);
  // A pick still in preflight has not replaced the resident model yet.
  assert.equal(hubAutoLoadStillWanted(pick, { ...now, intent: 4 }), false);
  assert.equal(hubAutoLoadStillWanted(pick, { ...now, ggufVariant: "Q8_0" }), false);
  assert.equal(hubAutoLoadStillWanted(pick, { ...now, checkpoint: "other/model" }), false);
});

test("deleting the held pick's repo drops it, other deletions keep it", () => {
  const held = { selection: { id: "unsloth/Qwen3-0.6B-GGUF" } };
  assert.equal(heldPickAfterDelete(held, "unsloth/qwen3-0.6b-gguf"), null);
  assert.equal(heldPickAfterDelete(held, "unsloth/other-GGUF"), held);
  assert.equal(heldPickAfterDelete(null, "unsloth/Qwen3-0.6B-GGUF"), null);
});

test("a thread seen only while Chat is hidden does not claim a draft's pick", () => {
  const draft = key({ new: "x" });
  // Picked in an unsent draft, then Chat is left.
  let state = stepShownDraft(draft, null, { key: draft, threadId: null, active: true });
  // Library opens chat b: the hidden page sees thread b under the draft's frozen route.
  state = stepShownDraft(state.pickKey, state.shown, { key: draft, threadId: "b", active: false });
  state = stepShownDraft(state.pickKey, state.shown, { key: "thread:b", threadId: null, active: true });
  assert.equal(state.pickKey, draft);
});

test("a draft saved on screen still carries its pick across a hidden stretch", () => {
  const draft = key({ new: "x" });
  let state = stepShownDraft(draft, null, { key: draft, threadId: "t", active: true });
  state = stepShownDraft(state.pickKey, state.shown, { key: draft, threadId: null, active: false });
  state = stepShownDraft(state.pickKey, state.shown, { key: draft, threadId: "t", active: true });
  state = stepShownDraft(state.pickKey, state.shown, { key: "thread:t", threadId: null, active: true });
  assert.equal(state.pickKey, "thread:t");
});

test("Chat holds a pick finished while hidden and replays it after a status sync, gated on the store", () => {
  const page = readFileSync(new URL("../src/features/chat/chat-page.tsx", import.meta.url), "utf8");
  const complete = page.slice(page.indexOf("onComplete: (variant) => {"), page.indexOf("onError: (variant) => {"));
  assert.match(complete, /if \(!active\) \{\s*heldHubAutoLoadRef\.current = pending;\s*return;\s*\}\s*if \(hubPickChatRef\.current === hubChatKey\) void replayHubAutoLoad\(pending\);/);
  assert.match(page, /if \(!meta\?\.adoptOnly\) \{\s*heldHubAutoLoadRef\.current = null;\s*hubPickChatRef\.current = hubChatKey;/);
  assert.match(page, /heldHubAutoLoadRef\.current = null;\s*if \(hubPickChatRef\.current === hubChatKey\) void replayHubAutoLoad\(held\);/);
  const run = page.slice(page.indexOf("const runHubAutoLoad = useCallback("), page.indexOf("const heldHubAutoLoadRef"));
  assert.match(run, /if \(\s*!hubAutoLoadStillWanted\(pending, \{\s*checkpoint: store\.params\.checkpoint,[\s\S]*?\)\s*\)\s*\{\s*return;\s*\}\s*void stageOrLoad\(/);
  const replay = page.slice(page.indexOf("const replayHubAutoLoad = useCallback("), page.indexOf("useRepoDownload({"));
  assert.match(
    replay,
    /await refresh\([^;]*;\s*if \(replayingHubAutoLoadRef\.current !== pending \|\| userPickCountRef\.current !== picks\) return;/,
  );
  assert.match(replay, /if \(!shown\.active\) \{\s*heldHubAutoLoadRef\.current \?\?= pending;\s*return;\s*\}/);
  assert.match(
    replay,
    /if \(hubPickChatRef\.current !== shown\.key \|\| useChatRuntimeStore\.getState\(\)\.modelLoading\) return;\s*runHubAutoLoad\(pending\);/,
  );
  assert.match(page, /useEffect\(\(\) => \{\s*hubShownRef\.current = \{ active, key: hubChatKey \};\s*\}, \[active, hubChatKey\]\);/);
  assert.match(page, /replayingHubAutoLoadRef\.current = heldPickAfterDelete\(replayingHubAutoLoadRef\.current, repoId\);/);
});
