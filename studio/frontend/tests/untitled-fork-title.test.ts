// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const { claimUntitledForkTitle, claimUntitledRunTitle, noteRunStartTitle } = await import(
  "../src/features/chat/utils/untitled-fork-title.ts"
);

test("assistant-ui titles only a thread it created, never one opened as regular", () => {
  const shipped = readFileSync(
    new URL(
      "../node_modules/@assistant-ui/core/dist/react/runtimes/RemoteThreadListHookInstanceManager.js",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(
    shipped,
    /if \(state\.status === "new"\) \{[\s\S]{0,400}generateTitle\(\)/,
    "assistant-ui changed when it auto-titles; recheck whether the fork trigger is still needed",
  );
});

test("an untitled fork is claimed once", () => {
  const fork = { id: "fork-a", title: "New Chat", forkedFromThreadId: "src" };
  assert.equal(claimUntitledForkTitle(fork), true);
  assert.equal(claimUntitledForkTitle(fork), false);
});

test("titled forks and chats that are not forks are left alone", () => {
  assert.equal(
    claimUntitledForkTitle({
      id: "fork-b",
      title: "Notes (1)",
      forkedFromThreadId: "src",
    }),
    false,
  );
  assert.equal(
    claimUntitledForkTitle({
      id: "plain",
      title: "New Chat",
      forkedFromThreadId: null,
    }),
    false,
  );
  assert.equal(claimUntitledForkTitle(undefined), false);
});

test("the autosave asks for a title when a run ends in an untitled fork", () => {
  const source = readSrc("features/chat/runtime-provider.tsx");
  const runEnd = source.slice(source.indexOf('useAuiEvent("thread.runEnd"'));
  assert.match(runEnd.slice(0, 300), /nameUntitledThread\(threadId\)/);
  const helper = source.slice(source.indexOf("const nameUntitledThread"));
  assert.match(helper, /status !== "regular"/);
  assert.match(helper, /claimUntitledForkTitle\(record\)/);
  assert.match(helper, /item\.generateTitle\(\)/);
});

test("a chat created before its first send is titled when that run ends (#22396)", () => {
  noteRunStartTitle("rag", { status: "regular", remoteId: "r1" });
  assert.equal(
    claimUntitledRunTitle("rag", { status: "regular", remoteId: "r1" }),
    true,
  );
  assert.equal(
    claimUntitledRunTitle("rag", { status: "regular", remoteId: "r1" }),
    false,
  );

  noteRunStartTitle("regen", { status: "regular", remoteId: "r2", title: "New Chat" });
  assert.equal(
    claimUntitledRunTitle("regen", { status: "regular", remoteId: "r2", title: "New Chat" }),
    true,
  );
});

test("fresh, titled and renamed-mid-run chats are left to their own titles", () => {
  noteRunStartTitle("fresh", { status: "regular" });
  assert.equal(
    claimUntitledRunTitle("fresh", { status: "regular", remoteId: "r3" }),
    false,
  );

  noteRunStartTitle("titled", { status: "regular", remoteId: "r4", title: "Falcon notes" });
  assert.equal(
    claimUntitledRunTitle("titled", { status: "regular", remoteId: "r4", title: "Falcon notes" }),
    false,
  );

  noteRunStartTitle("renamed", { status: "regular", remoteId: "r5" });
  assert.equal(
    claimUntitledRunTitle("renamed", { status: "regular", remoteId: "r5", title: "Mine" }),
    false,
  );
});

test("every run start is recorded and checked when the run ends", () => {
  const source = readSrc("features/chat/runtime-provider.tsx");
  const runStart = source.slice(source.indexOf('useAuiEvent("thread.runStart"'));
  assert.match(runStart.slice(0, 400), /noteRunStartTitle\(threadId, /);
  const helper = source.slice(source.indexOf("const nameUntitledThread"));
  assert.match(helper.slice(0, 900), /startedUntitled = claimUntitledRunTitle\(threadId, state\)/);
  assert.match(
    helper.slice(0, 1200),
    /getStoredChatThread\(remoteId\)[\s\S]*?if \(!startedUntitled && !claimUntitledForkTitle\(record\)\) return;\s*await item\.generateTitle\(\)/,
  );
});

test("a chat titled by assistant-ui and by the run-end check makes one title request", () => {
  const source = readSrc("features/chat/runtime-provider.tsx");
  const method = source.slice(source.indexOf("async generateTitle(remoteId: string"));
  assert.match(
    method.slice(0, 400),
    /const pending =\s*titleByRemoteId\.get\(remoteId\) \?\? resolveTitle\(remoteId, messages\);\s*titleByRemoteId\.set\(remoteId, pending\);/,
  );
});
