// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-executor-resolver.mjs", import.meta.url);
const { runBrowserAction } = await import("../src/features/browser/agent/executor.ts");
const { useBrowserStore } = await import("../src/features/browser/store.ts");

const realNavigate = useBrowserStore.getState().navigate;
useBrowserStore.setState({
  navigate: (...args: Parameters<typeof realNavigate>) => {
    const result = realNavigate(...args);
    setTimeout(() => useBrowserStore.getState().updateTab(args[0], { loading: false }), 0);
    return result;
  },
});

const globals = globalThis as Record<string, unknown>;
const policy = { allowedDomains: [], blockedDomains: [] };
const query = {
  role: "textbox", name: "Query", tag: "input", type: "text", href: "", autocomplete: "",
  formMethod: "get", formAction: "", formHasPassword: false, submits: false,
};

async function typeAndSubmit(url: string, stopWhileTyping: boolean): Promise<Array<Record<string, unknown>>> {
  globals.__authFetch = async () => new Response(null, { status: 200 });
  const stop = new AbortController();
  const sent: Array<Record<string, unknown>> = [];
  globals.__frameAgent = async (_tabId: string, op: Record<string, unknown>) => {
    if (op.op === "status") return { installed: true, result: { ok: true, quietMs: 1000, requests: 0, doc: "r1" } };
    if (op.op === "describe") return { installed: true, result: { ok: true, info: query, hit: "r5", sig: "s" } };
    if (op.op === "type" || op.op === "press") {
      sent.push(op);
      if (op.op === "type" && stopWhileTyping) stop.abort();
      return { installed: true, result: { ok: true } };
    }
    return { installed: true, result: { ok: true, text: "page", links: [] } };
  };
  const run = { runKey: "r", userText: `open ${url} and search for cats` };
  await runBrowserAction({ id: `${url}open`, sessionId: "s", op: "navigate", url, direction: "down", policy }, run);
  await runBrowserAction(
    { id: `${url}type`, sessionId: "s", op: "type", ref: "r5", text: "cats", submit: true, direction: "down", policy },
    { ...run, signal: stop.signal },
  );
  return sent;
}

test("type with submit sends Enter to the typed field in a call of its own", async () => {
  const sent = await typeAndSubmit("https://example.com/search-a", false);
  assert.deepEqual(sent.map((op) => [op.op, op.ref, op.key, op.submit]), [["type", "r5", undefined, undefined], ["press", "r5", "Enter", undefined]]);
});

test("Stop while the text is typed sends no Enter", async () => {
  const sent = await typeAndSubmit("https://example.com/search-b", true);
  assert.deepEqual(sent.map((op) => op.op), ["type"]);
});
