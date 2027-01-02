// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { createAppliedHistory } = await import(
  "../src/features/chat/utils/applied-history.ts"
);

function harness(revision: number) {
  const server = { revision, source: "db", fails: false, supported: true, asked: 0 };
  const view = plain.map((message) => ({ message }));
  const history = createAppliedHistory(async (ids) => {
    server.asked += 1;
    if (server.fails) throw new Error("offline");
    if (!server.supported) return null;
    return {
      revision: 99,
      source: server.source,
      threads: Object.fromEntries(ids.map((id) => [id, server.revision])),
    };
  }, () => view);
  return { server, history, view };
}

const plain = [{ metadata: {} }, { metadata: undefined }];

test("a repeated counter after a restore or a local rollback is stale", async () => {
  const { server, history, view } = harness(5);
  history.record("t1", { messages: plain, revision: 5, source: "db" });
  server.source = "restored";
  assert.equal(await history.isCurrent("t1"), false);
  server.source = "db";
  view[1] = { message: { metadata: {} } };
  assert.equal(await history.isCurrent("t1"), false);
});

test("a chat still at the revision shown is current", async () => {
  const { history } = harness(5);
  history.record("t1", { messages: plain, revision: 5, source: "db" });
  assert.equal(await history.isCurrent("t1"), true);
  assert.equal(await history.isCurrent("t1"), true);
});

test("any later write makes the chat stale until it is read again", async () => {
  const { server, history } = harness(5);
  history.record("t1", { messages: plain, revision: 5, source: "db" });
  server.revision = 6;
  assert.equal(await history.isCurrent("t1"), false);
  history.record("t1", { messages: plain, revision: 6, source: "db" });
  assert.equal(await history.isCurrent("t1"), true);
});

test("a chat never read, or another chat, is read without asking", async () => {
  const { server, history } = harness(5);
  assert.equal(await history.isCurrent("t1"), false);
  history.record("t1", { messages: plain, revision: 5, source: "db" });
  assert.equal(await history.isCurrent("t2"), false);
  assert.equal(server.asked, 0);
});

test("a failed or unsupported revision request falls back to reading", async () => {
  const { server, history } = harness(5);
  history.record("t1", { messages: plain, revision: 5, source: "db" });
  server.fails = true;
  assert.equal(await history.isCurrent("t1"), false);
  server.fails = false;
  server.supported = false;
  assert.equal(await history.isCurrent("t1"), false);
});

test("a read without a revision forgets the earlier one", async () => {
  const { history } = harness(5);
  history.record("t1", { messages: plain, revision: 5, source: "db" });
  history.record("t1", { messages: plain });
  assert.equal(await history.isCurrent("t1"), false);
});

test("an unfinished reply is always read again, so it can resume", async () => {
  const { history, view } = harness(5);
  view.push({ message: { metadata: {} } });
  const reply = (metadata: Record<string, unknown>) => [
    ...plain,
    { metadata: { generationRunId: "run-1", ...metadata } },
  ];
  history.record("t1", {
    messages: reply({ generationStatus: "running" }),
    source: "db",
    revision: 5,
  });
  assert.equal(await history.isCurrent("t1"), false);
  history.record("t1", {
    messages: reply({ generationStatus: "completed", generationSettled: true }),
    source: "db",
    revision: 5,
  });
  assert.equal(await history.isCurrent("t1"), true);
});

test("the chat view asks before it reads, and records only what it shows", () => {
  const runtime = readSrc("features/chat/runtime-provider.tsx");
  assert.match(runtime, /appliedHistory\.record\(remoteId, loaded, repo\.messages\)/);
  const recover = runtime.slice(
    runtime.indexOf("const recoverCurrentThread = "),
    runtime.indexOf("const unsubscribeWake"),
  );
  assert.match(
    recover,
    /\.isCurrent\(remoteId\)\s*\.then\(\(current\) => \(current \? null : readStoredChatMessages\(remoteId, \{ view: agentView\(remoteId\) \}\)\)\)/,
  );
  assert.match(
    recover,
    /if \(parentsAtRead && !aui\.thread\(\)\.getState\(\)\.isLoading\) \{\s*appliedHistory\.record\(remoteId, read\);/,
  );
});
