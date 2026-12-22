// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type HtmlView,
  autoOpenClaimKey,
  createAutoOpenRegistry,
  createSandboxHtmlOpener,
} from "../src/components/assistant-ui/sandbox-html-open.ts";

type Opened = { sandbox: { sessionId: string; file: string }; code: Blob; name: string; key: string; view: HtmlView };

function harness(load: (sessionId: string, file: string) => Promise<Blob>) {
  const loads: string[] = [];
  const opened: Opened[] = [];
  const opener = createSandboxHtmlOpener({
    load: (sessionId, file) => {
      loads.push(`${sessionId}/${file}`);
      return load(sessionId, file);
    },
    openPage: (page) => opened.push(page),
  });
  return { opener, loads, opened };
}

const page = (html: string) => new Blob([html], { type: "application/octet-stream" });

test("a preview registers the original file before any asynchronous decoding", async () => {
  const blob = page("<h1>original</h1>");
  blob.text = async () => {
    throw new Error("decoding belongs to the file viewer");
  };
  const { opener, opened } = harness(async () => blob);
  const result = await opener.open({ sessionId: "t1", file: "index.html", view: "preview" });
  assert.deepEqual(result, { ok: true });
  assert.equal(opened[0].code, blob);
});

test("opening hands the page to the file chip's tab", async () => {
  const { opener, opened } = harness(async () => page("<h1>hi</h1>"));
  assert.deepEqual(await opener.open({ sessionId: "t1", file: "site/index.html", view: "preview" }), { ok: true });
  assert.equal(opened.length, 1);
  assert.equal(opened[0].key, "sandbox:t1:site/index.html");
  assert.equal(opened[0].name, "index.html");
  assert.deepEqual(opened[0].sandbox, { sessionId: "t1", file: "site/index.html" });
  assert.equal(opened[0].view, "preview");
  assert.equal(await opened[0].code.text(), "<h1>hi</h1>");
});

test("every open reads the file again, so an edited page shows its edit", async () => {
  let version = 0;
  const { opener, loads, opened } = harness(async () => page(`v${++version}`));
  await opener.open({ sessionId: "t1", file: "page.html", view: "preview" });
  await opener.open({ sessionId: "t1", file: "page.html", view: "source" });
  assert.equal(loads.length, 2);
  assert.deepEqual(await Promise.all(opened.map((tab) => tab.code.text())), ["v1", "v2"]);
  assert.deepEqual(opened.map((tab) => tab.view), ["preview", "source"]);
});

test("opens that overlap share one fetch", async () => {
  const pending = new Map<string, (blob: Blob) => void>();
  const { opener, loads, opened } = harness(
    (sessionId, file) => new Promise<Blob>((resolve) => pending.set(`${sessionId}/${file}`, resolve)),
  );
  const release = (key: string, html: string) => pending.get(key)?.(page(html));
  const first = opener.open({ sessionId: "t1", file: "page.html", view: "preview" });
  const second = opener.open({ sessionId: "t1", file: "page.html", view: "preview" });
  const text = opener.readText({ sessionId: "t1", file: "page.html" });
  // Another file, or the same name in another chat, is its own fetch.
  const other = opener.open({ sessionId: "t2", file: "page.html", view: "preview" });
  assert.deepEqual(loads, ["t1/page.html", "t2/page.html"]);
  release("t1/page.html", "once");
  release("t2/page.html", "other");
  assert.deepEqual(await Promise.all([first, second, other]), [{ ok: true }, { ok: true }, { ok: true }]);
  assert.deepEqual(await text, { ok: true, text: "once" });
  assert.equal(opened.length, 3);
  // Settled: the next open is a fresh read.
  const again = opener.open({ sessionId: "t1", file: "page.html", view: "preview" });
  assert.equal(loads.filter((load) => load === "t1/page.html").length, 2);
  release("t1/page.html", "twice");
  assert.deepEqual(await again, { ok: true });
});

test("a file that is gone opens no tab and says why", async () => {
  const gone = harness(async () => {
    throw new Error("HTTP 404");
  });
  assert.deepEqual(await gone.opener.open({ sessionId: "t1", file: "page.html", view: "preview" }), {
    ok: false,
    reason: "missing",
  });
  assert.deepEqual(await gone.opener.readText({ sessionId: "t1", file: "page.html" }), { ok: false, reason: "missing" });
  assert.equal(gone.opened.length, 0);

  const broken = harness(async () => {
    throw new Error("HTTP 500");
  });
  assert.deepEqual(await broken.opener.open({ sessionId: "t1", file: "page.html", view: "preview" }), {
    ok: false,
    reason: "failed",
  });
  assert.equal(broken.opened.length, 0);
  // A failed fetch is not remembered: the next click tries again.
  await broken.opener.open({ sessionId: "t1", file: "page.html", view: "preview" });
  assert.equal(broken.loads.length, 2);
});

test("a page fetched for a chat the reader has left opens no tab there", async () => {
  let shown = "chat-a";
  const pending: ((blob: Blob) => void)[] = [];
  const { opener, opened } = harness(() => new Promise<Blob>((resolve) => pending.push(resolve)));
  const asked = shown;
  const left = opener.open({ sessionId: "t1", file: "page.html", view: "preview", stillWanted: () => shown === asked });
  shown = "chat-b";
  pending[0](page("for chat a"));
  assert.deepEqual(await left, { ok: true });
  assert.equal(opened.length, 0);
  // Still on the same chat: it opens as usual.
  const stayed = opener.open({ sessionId: "t1", file: "page.html", view: "preview", stillWanted: () => true });
  pending[1](page("for chat b"));
  assert.deepEqual(await stayed, { ok: true });
  assert.equal(opened.length, 1);
});

test("a page opening by itself is refused over the limit on the bytes read; a click is not", async () => {
  // 5 characters, 10 UTF-8 bytes: the limit is on bytes.
  const { opener, opened } = harness(async () => page("ééééé"));
  assert.deepEqual(await opener.open({ sessionId: "t1", file: "page.html", view: "preview", maxBytes: 9 }), {
    ok: false,
    reason: "too-large",
  });
  assert.equal(opened.length, 0);
  assert.deepEqual(await opener.open({ sessionId: "t1", file: "page.html", view: "preview", maxBytes: 10 }), { ok: true });
  assert.deepEqual(await opener.open({ sessionId: "t1", file: "page.html", view: "preview" }), { ok: true });
  assert.equal(opened.length, 2);
  assert.deepEqual(await opener.readText({ sessionId: "t1", file: "page.html", maxBytes: 9 }), { ok: false, reason: "too-large" });
  assert.deepEqual(await opener.readText({ sessionId: "t1", file: "page.html", maxBytes: 10 }), { ok: true, text: "ééééé" });
});

test("a page is offered once per message, however often the message remounts", () => {
  const registry = createAutoOpenRegistry();
  const key = autoOpenClaimKey("m1", "call_1", "t1", "page.html");
  assert.equal(registry.claim(key), true);
  assert.equal(registry.claim(key), false);
  // The same file written again, by a later call in the same reply or by a later message, is a new page to show.
  assert.equal(registry.claim(autoOpenClaimKey("m1", "call_2", "t1", "page.html")), true);
  assert.equal(registry.claim(autoOpenClaimKey("m2", "call_1", "t1", "page.html")), true);
  assert.equal(registry.claim(autoOpenClaimKey("m1", "call_1", "t2", "page.html")), true);
  assert.equal(registry.claim(autoOpenClaimKey("m1", null, "t1", "page.html")), true);
});
