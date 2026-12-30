// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

import { anySandboxHasFiles, probeDeleteFiles } from "../src/features/chat/utils/chat-sandbox-files.ts";

test("no session with files means the delete-files choice has nothing to delete", async () => {
  const probe = async () => false;
  assert.equal(await anySandboxHasFiles([], probe), false);
  assert.equal(await anySandboxHasFiles(["thread-1"], probe), false);
});

test("one session holding a file is enough, and probing stops there", async () => {
  const seen: string[] = [];
  const probe = async (sessionId: string) => {
    seen.push(sessionId);
    return sessionId === "thread-2";
  };
  assert.equal(await anySandboxHasFiles(["thread-1", "thread-2", "thread-3"], probe), true);
  assert.deepEqual(seen, ["thread-1", "thread-2"]);
});

test("a failed probe keeps the choice instead of hiding it", async () => {
  const probe = async () => {
    throw new Error("offline");
  };
  assert.equal(await anySandboxHasFiles(["thread-1"], probe), true);
});

test("both dialogs probe every pane deletion removes and hide the switch only once a chat is known file-less", async () => {
  const read = (path: string) => readFile(new URL(path, import.meta.url), "utf8");
  const sidebar = await read("../src/components/app-sidebar.tsx");
  assert.match(sidebar, /collectItemThreadIds\([\s\S]{0,120}\.then\(chatHasSandboxFiles\)/);
  assert.match(sidebar, /kind === "chat" \|\|[\s\S]{0,80}deleteHasFiles !== false/);
  const landing = await read("../src/features/chat/chat-page.tsx");
  assert.match(landing, /collectItemThreadIds\([\s\S]{0,120}\.then\(chatHasSandboxFiles\)/);
  assert.match(landing, /deleteHasFiles !== false \? \(/);
});

test("a late file probe for chat A cannot change chat B's confirmation", async () => {
  const latest = { current: 0 };
  const changes: (boolean | null)[] = [];
  const update = (value: boolean | null) => changes.push(value);
  let finish!: (value: boolean) => void;
  const first = new Promise<boolean>((resolve) => { finish = resolve; });
  const pending = probeDeleteFiles(latest, first, update);
  await probeDeleteFiles(latest, Promise.resolve(false), update);
  finish(true);
  await pending;
  assert.deepEqual(changes, [null, null, false]);
});
