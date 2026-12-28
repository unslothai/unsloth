// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

import { onMockedClock } from "./helpers/mock-timer-drain.ts";

register("./helpers/browser-executor-resolver.mjs", import.meta.url);
const { parseBrowserAction, runBrowserAction } = await import("../src/features/browser/agent/executor.ts");
const { agentChat, answerQuestion } = await import("../src/features/browser/agent/agent-store.ts");
const { useBrowserStore } = await import("../src/features/browser/store.ts");

const globals = globalThis as Record<string, unknown>;

type Posted = { result: { ok: boolean; url?: string; text?: string; error?: string } };

async function navigate(
  id: string,
  url: string,
  onStatus: (tabId: string, call: number) => number,
  snapshot: { text: string; links: string[] } = { text: "Qwen models", links: [] },
) {
  const posted: Posted[] = [];
  globals.__authFetch = async (_url: string, init: { body: string }) => {
    posted.push(JSON.parse(init.body));
    return new Response(null, { status: 200 });
  };
  let calls = 0;
  const stopLoading = useBrowserStore.subscribe((state) => {
    for (const tab of state.tabs) if (tab.loading && calls === 0) useBrowserStore.getState().updateTab(tab.id, { loading: false });
  });
  globals.__frameAgent = async (tabId: string, op: Record<string, unknown>) => {
    if (op.op === "status") return { installed: true, result: { ok: true, requests: onStatus(tabId, ++calls), quietMs: 1000 } };
    return { installed: true, result: { ok: true, ...snapshot } };
  };
  await runBrowserAction(
    { id, sessionId: "s", op: "navigate", url, direction: "down", policy: { allowedDomains: [], blockedDomains: [] } },
    { runKey: "r", userText: `open ${url}` },
  );
  stopLoading();
  assert.equal(posted.length, 1);
  return { result: posted[0].result, calls };
}

test("a Google Search fallback is not the shared answer", async () => {
  const url = "https://www.google.com/search?q=test";
  const links = [url, "https://support.google.com/websearch"];
  const text = [
    "Если у вас возникли проблемы с доступом к Google Поиску,",
    '[r1] link "нажмите здесь" -> /search?q=test',
    "или отправьте",
    '[r2] link "отзыв" -> https://support.google.com/websearch',
  ].join("\n");
  const { result } = await navigate("fallback", url, () => 0, { text, links });
  assert.equal(result.ok, false);
  assert.match(result.error ?? "", /Google Search.*attach/);
  assert.equal(result.text, undefined);

  const other = await navigate("article", "https://example.com/", () => 0, { text, links });
  assert.equal(other.result.text, text);
  const content = `Search results\n${text}`;
  const answer = await navigate("answer", url, () => 0, { text: content, links });
  assert.equal(answer.result.text, content);
});

test("a router that rewrites the address while a new page fills in is read at its new address", async () => {
  // The list's request is open; the router moves the address, then the list arrives.
  const { result, calls } = await navigate("a1", "https://example.com/models", (tabId, call) => {
    if (call === 2) useBrowserStore.getState().updateTab(tabId, { displayUrl: "https://example.com/models?search=qwen" });
    return call < 3 ? 1 : 0;
  });
  assert.equal(result.error, undefined);
  assert.equal(result.ok, true);
  assert.equal(result.url, "https://example.com/models?search=qwen");
  assert.equal(result.text, "Qwen models");
  assert.ok(calls >= 3, "the wait stopped at the address change instead of waiting for the list");
});

test("a page that navigates away while it fills in is not read as the new page", async (t) => {
  const { result: { result } } = await onMockedClock(t, () =>
    navigate("a2", "https://example.com/docs", (tabId, call) => {
      if (call === 2) useBrowserStore.getState().navigate(tabId, { url: "https://other.example.org/" }, { replace: false });
      return 1;
    }),
  );
  assert.equal(result.ok, false);
  assert.equal(result.text, undefined);
});

async function navigateReading(id: string, url: string, onRead: (tabId: string, read: number) => void) {
  const posted: Posted[] = [];
  globals.__authFetch = async (_url: string, init: { body: string }) => {
    posted.push(JSON.parse(init.body));
    return new Response(null, { status: 200 });
  };
  let reads = 0;
  // A tab that starts loading reports its load a beat later, as the frame does.
  const stopLoading = useBrowserStore.subscribe((state) => {
    for (const tab of state.tabs) {
      if (tab.loading) setTimeout(() => useBrowserStore.getState().updateTab(tab.id, { loading: false }), 20);
    }
  });
  globals.__frameAgent = async (tabId: string, op: Record<string, unknown>) => {
    if (op.op === "status") return { installed: true, result: { ok: true, requests: 0, quietMs: 1000 } };
    onRead(tabId, ++reads);
    return { installed: true, result: { ok: true, text: "Flights", links: [] } };
  };
  await runBrowserAction(
    { id, sessionId: "s", op: "navigate", url, direction: "down", policy: { allowedDomains: [], blockedDomains: [] } },
    { runKey: "r", userText: `open ${url}` },
  );
  stopLoading();
  assert.equal(posted.length, 1);
  return { result: posted[0].result, reads };
}

test("a router that rewrites the address during the read is read again at its new address", async () => {
  const { result, reads } = await navigateReading("a3", "https://example.com/travel/flights?q=x", (tabId, read) => {
    if (read === 1) useBrowserStore.getState().updateTab(tabId, { displayUrl: "https://example.com/travel/flights?tfs=abc" });
  });
  assert.equal(result.error, undefined);
  assert.equal(result.ok, true);
  assert.equal(result.url, "https://example.com/travel/flights?tfs=abc");
  assert.equal(reads, 2);
});

test("a router that never stops rewriting the address still reports the page changed", async () => {
  const { result, reads } = await navigateReading("a4", "https://example.com/feed", (tabId, read) => {
    useBrowserStore.getState().updateTab(tabId, { displayUrl: `https://example.com/feed?t=${read}` });
  });
  assert.equal(result.ok, false);
  assert.match(result.error ?? "", /changed while it was being read/);
  assert.equal(reads, 3);
});

test("a page that navigates away during the read is not read again", async () => {
  const { result, reads } = await navigateReading("a5", "https://example.com/docs", (tabId, read) => {
    if (read === 1) useBrowserStore.getState().navigate(tabId, { url: "https://other.example.org/" }, { replace: false });
  });
  assert.equal(result.ok, false);
  assert.equal(result.text, undefined);
  assert.equal(reads, 1);
});

test("the installation's blocked sites survive a chat that blocks 100 sites", () => {
  const chat = Array.from({ length: 100 }, (_, i) => `chat${i}.example`);
  const owner = Array.from({ length: 200 }, (_, i) => `owner${i}.example`);
  const action = parseBrowserAction({ id: "a1", op: "click", allowed_domains: [], blocked_domains: [...chat, ...owner] });
  assert.deepEqual(action?.policy.blockedDomains, [...chat, ...owner]);
});

test("Stop pressed while a field takes focus types nothing", async () => {
  const posted: Posted[] = [];
  globals.__authFetch = async (_url: string, init: { body: string }) => {
    posted.push(JSON.parse(init.body));
    return new Response(null, { status: 200 });
  };
  const field = { role: "textbox", name: "Message", tag: "div", href: "", formMethod: "", formAction: "", formHasPassword: false, submits: false };
  const stop = new AbortController();
  const ops: unknown[] = [];
  globals.__frameAgent = async (_tabId: string, op: Record<string, unknown>) => {
    ops.push(op.op);
    if (op.op === "status") return { installed: true, result: { ok: true, requests: 0, quietMs: 1000 } };
    if (op.op === "describe") return { installed: true, result: { ok: true, info: field } };
    if (op.op === "focus") stop.abort();
    return { installed: true, result: { ok: true, text: "page", links: [] } };
  };
  const policy = { allowedDomains: [], blockedDomains: [] };
  const run = { runKey: "r", userText: "open example.com and send hi" };
  await runBrowserAction({ id: "a6", sessionId: "s", op: "navigate", url: "https://example.com/chat", direction: "down", policy }, run);
  const typing = runBrowserAction(
    { id: "a7", sessionId: "s", op: "type", ref: "r5", text: "hi", submit: true, direction: "down", policy },
    { ...run, signal: stop.signal },
  );
  let question = agentChat("new").question;
  for (let i = 0; !question && i < 200; i++) {
    await new Promise((resolve) => setTimeout(resolve, 10));
    question = agentChat("new").question;
  }
  assert.equal(question?.ask, "submit");
  answerQuestion(question?.id ?? "", true);
  await typing;
  assert.ok(ops.includes("focus"));
  assert.ok(!ops.includes("type"), ops.join(", "));
  assert.equal(posted.at(-1)?.result.ok, false);
});
