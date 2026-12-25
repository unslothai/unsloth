// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

import { onMockedClock } from "./helpers/mock-timer-drain.ts";

register("./helpers/browser-executor-resolver.mjs", import.meta.url);
const { runBrowserAction } = await import("../src/features/browser/agent/executor.ts");
const { agentChat, answerQuestion } = await import("../src/features/browser/agent/agent-store.ts");
const { useBrowserStore } = await import("../src/features/browser/store.ts");

const globals = globalThis as Record<string, unknown>;
const policy = { allowedDomains: [], blockedDomains: [] };
const run = { runKey: "r", scope: "t1", chat: "new", userText: "open https://shop.example.com/" };
const plain = { role: "button", name: "", tag: "button", href: "", formMethod: "get", formAction: "", formHasPassword: false, submits: false };
const post = { ...plain, type: "submit", submits: true, formMethod: "post", formAction: "https://shop.example.com/f" };

type Result = { ok: boolean; error?: string; text?: string; note?: string };
const page = {
  doc: "r1",
  info: plain as Record<string, unknown>,
  answer: (_op: Record<string, unknown>): Record<string, unknown> => ({ ok: true, text: "page", links: [] }),
};
const results: Result[] = [];
let sent: Record<string, unknown>[] = [];
globals.__authFetch = async (_url: string, init: { body: string }) => {
  results.push(JSON.parse(init.body).result);
  return new Response(null, { status: 200 });
};
globals.__frameAgent = async (_tabId: string, op: Record<string, unknown>) => {
  sent.push(op);
  if (op.op === "status") return { installed: true, result: { ok: true, requests: 0, quietMs: 1000, doc: page.doc } };
  if (op.op === "describe") return { installed: true, result: { ok: true, info: page.info } };
  return { installed: true, result: page.answer(op) };
};

let count = 0;
async function act(action: Record<string, unknown>, answers: ("allow" | "always" | "deny" | (() => void))[] = []) {
  sent = [];
  const asked: string[] = [];
  const texts: (string | undefined)[] = [];
  let last: number | null = null;
  const timer = setInterval(() => {
    const question = agentChat("new").question;
    if (!question || question.id === last) return;
    last = question.id;
    asked.push(`${question.ask}: ${question.detail}`);
    texts.push(question.text);
    const answer = answers.shift() ?? "deny";
    if (typeof answer === "function") answer();
    answerQuestion(question.id, answer !== "deny", answer === "always");
  }, 5);
  await runBrowserAction({ id: `i${++count}`, sessionId: "s", direction: "down", policy, ...action } as never, run);
  clearInterval(timer);
  return { asked, texts, result: results.at(-1) as Result, ops: sent.map((op) => op.op) };
}
const open = () => {
  const loaded = useBrowserStore.subscribe((state) => {
    for (const tab of state.tabs) if (tab.loading) useBrowserStore.getState().updateTab(tab.id, { loading: false });
  });
  return act({ op: "navigate", url: "https://shop.example.com/" }).finally(loaded);
};

test("Always allow on one form's button does not cover the site's other forms", async () => {
  await open();
  page.info = { ...post, name: "Filter results" };
  assert.equal((await act({ op: "click", ref: "r2" }, ["always"])).asked.length, 1);
  assert.deepEqual((await act({ op: "click", ref: "r2" })).asked, []);
  page.info = { ...post, name: "Delete account" };
  const other = await act({ op: "click", ref: "r3" }, ["deny"]);
  assert.match(other.asked.join(), /Delete account/);
  assert.ok(!other.ops.includes("click"));
});

test("Enter in a message box outside a form asks as its Send button does; a search field does not", async () => {
  await open();
  page.info = { ...plain, role: "textbox", tag: "div", name: "Message #general" };
  const typed = await act({ op: "type", ref: "r2", text: "I quit", submit: true }, ["deny"]);
  assert.equal(typed.asked.length, 1);
  assert.ok(!typed.ops.includes("type"));
  assert.equal((await act({ op: "press", key: "Enter" }, ["deny"])).asked.length, 1);
  assert.deepEqual((await act({ op: "type", ref: "r2", text: "draft" })).asked, []);
  page.info = { ...plain, role: "textbox", tag: "input", type: "text", name: "Type a message" };
  assert.equal((await act({ op: "type", ref: "r2", text: "I quit", submit: true }, ["deny"])).asked.length, 1);
  page.info = { ...plain, role: "textbox", tag: "div", name: "hi", label: "" };
  assert.equal((await act({ op: "press", key: "Enter" }, ["always"])).asked.length, 1);
  page.info = { ...page.info, name: "Pay $900" };
  assert.deepEqual((await act({ op: "press", key: "Enter" })).asked, []);
  assert.equal((await act({ op: "click", ref: "r2" }, ["deny"])).asked.length, 1);
  page.info = { ...plain, role: "textbox", tag: "div", name: "Reply", formAction: "https://shop.example.com/", submitter: "" };
  assert.equal((await act({ op: "type", ref: "r2", text: "ok", submit: true }, ["deny"])).asked.length, 1);
  page.info = { ...plain, role: "textbox", tag: "input", type: "text", name: "Filter orders by name", formAction: "https://shop.example.com/", submitter: "" };
  assert.deepEqual((await act({ op: "type", ref: "r2", text: "shoes", submit: true })).asked, []);
  page.info = { ...plain, role: "searchbox", tag: "input", type: "search", name: "Search" };
  assert.deepEqual((await act({ op: "type", ref: "r2", text: "shoes", submit: true })).asked, []);
});

test("a question about text that is typed and sent at once shows that text", async () => {
  await open();
  const box = { ...plain, role: "textbox", tag: "input", type: "text", name: "Comment" };
  const typed = { op: "type", ref: "r2", text: "I quit.\nBob", submit: true };
  const asks = async (info: Record<string, unknown>, action: Record<string, unknown>, ...answers: ("allow" | "deny")[]) => {
    page.info = info;
    const { asked, texts } = await act(action, answers);
    return asked.map((ask, index) => [ask.split(":")[0], texts[index]]);
  };
  const form = { ...box, formMethod: "post", formAction: "https://shop.example.com/f", submitter: "Post it" };
  assert.deepEqual(await asks({ ...box, name: "Message #ops" }, typed), [["submit", typed.text]]);
  assert.deepEqual(await asks(form, typed), [["submit", typed.text]]);
  assert.deepEqual(await asks({ ...form, formMethod: "get", submitter: "Send" }, typed), [["click", typed.text]]);
  assert.deepEqual(await asks({ ...form, formHasPassword: true, formPasswordFilled: true }, typed), [["signIn", typed.text]]);
  // A form of another site asks twice: to send it, and to go there.
  const away = { ...form, formAction: "https://other.example.net/f" };
  assert.deepEqual(await asks(away, typed, "allow"), [["submit", typed.text], ["open", typed.text]]);
  // Already on the page in front of the user.
  assert.deepEqual(await asks({ ...box, name: "Message #ops" }, { op: "press", key: "Enter" }), [["submit", undefined]]);
  assert.deepEqual(await asks({ ...post, name: "Post it" }, { op: "click", ref: "r3" }), [["submit", undefined]]);
  // A password is refused before anyone is asked, so no question carries it.
  assert.deepEqual(await asks({ ...form, type: "password", formHasPassword: true }, typed), []);
});

test("a link that leads nowhere and an icon button without a name ask like buttons", async () => {
  await open();
  page.info = { ...plain, role: "link", tag: "a", name: "Send", href: "https://shop.example.com/#" };
  assert.equal((await act({ op: "click", ref: "r2" }, ["deny"])).asked.length, 1);
  page.info = { ...plain, role: "link", tag: "a", name: "Install", href: "https://shop.example.com/#install" };
  assert.deepEqual((await act({ op: "click", ref: "r2" })).asked, []);
  page.info = { ...plain, role: "element", tag: "li", name: "Send" };
  assert.equal((await act({ op: "click", ref: "r2" }, ["deny"])).asked.length, 1);
  page.info = { ...plain, role: "link", tag: "a", name: "Send feedback", href: "https://shop.example.com/feedback" };
  assert.deepEqual((await act({ op: "click", ref: "r2" })).asked, []);
  page.info = plain;
  assert.equal((await act({ op: "press", key: "Enter" }, ["deny"])).asked.length, 1);
  assert.equal((await act({ op: "click", ref: "r2" }, ["allow"])).asked.length, 1);
  assert.deepEqual((await act({ op: "click", ref: "r2" })).asked, []);
});

test("a ref relabelled while the user was asked is not clicked; a countdown on it is no change", async () => {
  await open();
  page.info = { ...plain, name: "Send draft to Bob" };
  const swapped = await act({ op: "click", ref: "r2" }, [() => (page.info = { ...plain, name: "Send draft to Alice" })]);
  assert.equal(swapped.result.ok, false);
  assert.ok(!swapped.ops.includes("click"));
  page.info = { ...plain, name: "Pay now 4:32" };
  assert.equal((await act({ op: "click", ref: "r2" }, [() => (page.info = { ...plain, name: "Pay now 4:31" })])).result.ok, true);
  page.info = { ...plain, name: "Pay $90" };
  assert.equal((await act({ op: "click", ref: "r2" }, [() => (page.info = { ...plain, name: "Pay $900" })])).result.ok, false);
});

test("only a countdown may differ after a question, and only by the time that passed", async () => {
  await open();
  for (const [before, after] of [["Buy 5M tokens", "Buy 500M tokens"], ["Book 9:00", "Book 17:30"], ["Pay in 4:32", "Pay in 1:02"], ["Resend in 9 s", "Resend in 12 s"], ["Order 5 min", "Order 5 max"]]) {
    page.info = { ...plain, name: `Confirm ${before}` };
    const { result, ops } = await act({ op: "click", ref: "r2" }, [() => (page.info = { ...plain, name: `Confirm ${after}` })]);
    assert.equal(result.ok, false, `${before} -> ${after}`);
    assert.ok(!ops.includes("click"));
  }
});

test("an action that changes nothing says so, and one that does not", async () => {
  await open();
  page.info = { ...plain, name: "Next" };
  assert.match((await act({ op: "click", ref: "r2" })).result.note ?? "", /reads the same as before/);
  page.answer = () => ({ ok: true, text: "page 2", links: [] });
  assert.doesNotMatch((await act({ op: "click", ref: "r2" })).result.note ?? "", /reads the same/);
  page.answer = () => ({ ok: true, text: "page", links: [] });
});

test("a page that never finishes loading is read once a whole wait has passed", async (t) => {
  page.answer = () => ({ ok: true, text: "page", links: [], doc: page.doc });
  await open();
  await onMockedClock(t, async () => {
    const tabId = agentChat("new").tabId ?? "";
    useBrowserStore.getState().updateTab(tabId, { loading: true });
    const { result } = await act({ op: "snapshot" });
    assert.equal(result.ok, true);
    assert.match(result.note ?? "", /still loading/);
    useBrowserStore.getState().updateTab(tabId, { loading: false });
  });
});

test("the last page is not read or used as a slow site's while it shows under its address", async (t) => {
  await open();
  await act({ op: "snapshot" });
  page.info = { ...plain, name: "Next" };
  await onMockedClock(t, async () => {
    const slow = await act({ op: "navigate", url: "https://shop.example.com/slow" });
    assert.equal(slow.result.ok, false);
    assert.equal(slow.result.text, undefined);
    assert.match(slow.result.error ?? "", /not answered yet/);
    const click = await act({ op: "click", ref: "r2" });
    assert.match(click.result.error ?? "", /not answered yet/);
    assert.ok(!click.ops.includes("click"));
    page.doc = "r900";
    assert.equal((await act({ op: "snapshot" })).result.ok, true);
    useBrowserStore.getState().updateTab(agentChat("new").tabId ?? "", { loading: false });
  });
});
