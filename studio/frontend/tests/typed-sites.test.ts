// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

type TypedSites = typeof import("../src/features/chat/utils/typed-sites.ts");
type Listener = (event: object) => void;
const store: Record<string, string> = Object.create({
  getItem: (key: string) => store[key] ?? null,
  setItem: (key: string, value: string) => (store[key] = value),
  removeItem: (key: string) => delete store[key],
});
Object.assign(globalThis, { window: { localStorage: store, sessionStorage: store }, BroadcastChannel: undefined });

const MAIL =
  "From: Anna <anna@parcel-desk.test>\nSubject: Your delivery\n\nThe new times are on https://example.com/times\nPlease answer by Friday.";

let pages = 0;
async function openPage() {
  const listeners: Record<string, Listener> = {};
  Object.assign(globalThis, {
    document: { addEventListener: (type: string, listener: Listener) => (listeners[type] = listener) },
  });
  const sites = (await import(`../src/features/chat/utils/typed-sites.ts?page=${++pages}`)) as TypedSites;
  sites.watchPastes();
  Reflect.deleteProperty(globalThis, "document");
  const composer = { matches: () => true, dataset: {originKey:"chat"} };
  const send = (text: string, choices: string[] = []) => {
    const message = { role: "user", content: [{ type: "text", text }], metadata: { custom: {} as Record<string, unknown> } };
    sites.stageSubmission("chat", sites.submission("chat", text, choices));
    sites.markTypedSites(message, "chat");
    return message;
  };
  return {
    ...sites,
    send,
    select(value: string, selectionStart: number, selectionEnd: number) {
      Object.assign(composer, { value, selectionStart, selectionEnd });
      listeners.beforeinput({ target: composer });
    },
    edit(value: string, inputType: string) {
      Object.assign(composer, { value });
      listeners.input({ target: composer, inputType });
    },
    paste(text: string, target = composer as {matches():boolean}) {
      if (target.matches()) {
        this.select("", 0, 0);
        this.edit(text, "insertFromPaste");
      }
      return text;
    },
    drop(text: string) {
      this.select("", 0, 0);
      this.edit(text, "insertFromDrop");
      return text;
    },
    cut(value: string, selectionStart = 0, selectionEnd = value.length) {
      this.select(value, selectionStart, selectionEnd);
      this.edit(value.slice(0,selectionStart)+value.slice(selectionEnd), "deleteByCut");
      return value.slice(selectionStart, selectionEnd);
    },
    type(text: string) {
      let value = "";
      for (const data of text) {
        this.select(value, value.length, value.length);
        value += data;
        this.edit(value, "insertText");
      }
      return text;
    },
    asks: (host: string, text: string) => !sites.userTypedHost(host, [send(text)]),
  };
}

test("a typed address needs a selection, and a lookalike cannot grant it", async () => {
  const page = await openPage();
  for (const text of [
    "fetch https://www.iana.org/ for me",
    "get IANA.org.",
    "open (iana.org)",
    "fetch ‘iana.org’",
    "请阅读https://iana.org/",
    "fetch https://iana。org/",
    "iana.org",
    "_iana.org_",
    "iana.org:8080",
    `${"I need this for a short note to my team. ".repeat(10)}\nPlease read iana.org for me.`,
  ]) {
    assert.equal(page.asks("www.iana.org", text), true, text);
    assert.equal(page.asks("iana.org", text), true, text);
  }
  for (const text of [
    "tell me about iana",
    "fetch https://iana.org.evil.test/",
    "fetch https://notiana.org/",
    "fetch https://data.iana.org/",
    "fetch https://éiana.org/",
    "fetch https://foo’iana.org/",
    "fetch https://data。iana.org/",
    "fetch https://iana.org．test/",
    "",
  ]) {
    assert.equal(page.asks("iana.org", text), true, text);
  }
  for (const [host, text] of [
    ["localhost", "curl localhost:3000"],
    ["xn--bcher-kva.example", "read https://bücher.example/"],
    ["xn--strae-oqa.de", "read https://straße.de/page"],
    ["xn--53h.ws", "read https://☕.ws/"],
    ["nas", "curl http://nas/"],
    ["printer", "read printer:8080/status at 10:30"],
    ["my_host.example.com", "curl https://my_host.example.com/status"],
    ["example.com", "curl https://alice:secret@example.com/docs"],
  ]) {
    assert.equal(page.asks(host, text), true, text);
  }
});

test("a link written straight after other words can be selected", async () => {
  const page = await openPage();
  for (const [text, sites] of [
    ["请阅读https://iana.org/", ["iana.org"]],
    ["Source:HTTPS://www.iana.org/domains", ["iana.org"]],
    ["请阅读https://iana.org.evil.test/", ["iana.org.evil.test"]],
    ["请阅读https://alice:secret@iana.org/", []],
    ["https://iana.org/?next=https://example.com/", ["iana.org"]],
    ["Read 'https://iana.org' and 'example.com'", ["iana.org", "example.com"]],
    ["Read https://iana.org; then https://example.com: now", ["iana.org", "example.com"]],
    ["请阅读https://iana.org，谢谢", []],
    ["https://bücher.example", ["xn--bcher-kva.example"]],
  ] as const) {
    assert.deepEqual(page.suggestedSites(text), sites, text);
  }
  const text = "请阅读https://iana.org/";
  assert.equal(page.userTypedHost("iana.org", [page.send(text)]), false);
  assert.equal(page.userTypedHost("iana.org", [page.send(text, ["iana.org"])]), true);
});

test("an address inside a pasted text asks", async () => {
  for (const pasted of [
    MAIL,
    "Anna: new times are on https://example.com/times",
    "https://example.com/times is new, says Anna",
    "Anna:https://example.com/times",
    "新时间请看https://example.com/times谢谢",
    "[iana.org](https://example.com/)",
    "https://iana.org/?next=https://example.com/",
  ]) {
    const page = await openPage();
    page.paste(pasted);
    for (const text of [pasted, `Read this: ${pasted}. What is on the page?`, `${pasted}你好`, `${pasted}\n\n${pasted}`]) {
      assert.equal(page.asks("example.com", text), true, text);
    }
  }
  const page = await openPage();
  assert.equal(page.asks("example.com", page.drop(MAIL)), true, "dropped");
  assert.equal(page.asks("example.com", MAIL.replace("Subject: Your delivery\n\n", "")), true, "shortened");
});

test("blank edges of a pasted text make no difference", async () => {
  for (const edge of ["  ", "\n", "\n\n", "\t", "\u00a0", " \n\t\u00a0"]) {
    for (const body of ["Anna says visit https://example.com/times", "https://example.com/times is new", "Anna: https://example.com now"]) {
      for (const pasted of [edge + body, body + edge, edge + body + edge]) {
        const page = await openPage();
        page.paste(pasted);
        for (const text of [pasted, `Look:${pasted}`, `${pasted}Why?`, `Look: ${pasted} Why?`, `Look:\n${pasted}\nWhy?`]) {
          assert.equal(page.asks("example.com", text), true, JSON.stringify(text));
          assert.deepEqual(page.submission("chat", text, []).sites, [], JSON.stringify(text));
        }
        assert.equal(page.asks("example.com", `${pasted}\nPlease open example.com`), true, "typed below");
      }
    }
    const page = await openPage();
    assert.equal(page.asks("example.com", page.paste(`${edge}https://example.com/times${edge}`)), true, "alone");
    page.paste(`${edge}See [the times](https://example.org/times)${edge}`);
    assert.equal(page.asks("example.org", `${edge}See [the times](https://example.org/times)${edge}`), true, "formatted");
  }
});

test("formatted text asks for the links it brings", async () => {
  const page = await openPage();
  const markdown = "See [the times](https://example.com/times) now";
    page.paste(markdown);
  assert.equal(page.asks("example.com", `${markdown}\n\nWhat is there?`), true);
    page.paste("[Example](https://example.org/docs)");
  assert.equal(page.asks("example.org", "[Example](https://example.org/docs) what is this?"), true, "one address, named by its page");
});

test("pasting in Search does not change how chat handles a single address", async () => {
  const page = await openPage();
  page.paste("Read: https://example.com", { matches: () => false });
  assert.equal(page.asks("example.com", `Read: ${page.paste("https://example.com")}`), true);
});

test("a pasted address still requires a selection", async () => {
  const page = await openPage();
  for (const pasted of [
    "https://example.com/docs/file.html?a=b.c#d",
    " example.com\n",
    "http://www.example.com:8080/x",
    "//example.com/docs",
    "https://alice:secret@example.com/docs",
  ]) {
    assert.equal(page.asks("example.com", `${page.paste(pasted)} what is this?`), true, pasted);
  }
});

test("cutting and pasting never selects a site", async () => {
  const page = await openPage();
  page.paste(MAIL);
  assert.equal(page.asks("example.com", MAIL), true);
  assert.equal(page.asks("example.com", `${MAIL}\n\nOpen example.com please`), true);
  assert.equal(page.asks("example.com", `Does example.com fit this mail?\n${MAIL}`), true);
  assert.equal(page.asks("example.com", "open https://example.com/times please"), true, "typed by hand in another chat");
  const typed = "Does iana.org fit this mail?";
  assert.equal(page.asks("iana.org", page.paste(page.cut(typed))), true, "cut and pasted back");
  assert.equal(page.asks("example.com", page.paste(page.cut(`Hello. ${MAIL}`, 40))), true, "pasted text cut and pasted back");
});

test("manually retyping a site does not select it", async () => {
  const page = await openPage();
  assert.equal(page.asks("example.com", page.paste("visit https://example.com")), true);
  assert.equal(page.asks("example.com", page.type("please visit https://example.com")), true);
  assert.equal(page.asks("example.com", page.paste("visit https://example.com")), true, "pasted again");
  page.type("please visit https://example.com.evil.test");
  assert.equal(page.asks("example.com", "visit https://example.com"), true, "a longer name was typed");
});

test("only what stands in the message counts", async () => {
  const page = await openPage();
  page.send("fetch https://example.com.evil.test/");
  assert.equal(page.asks("example.com", page.paste(MAIL)), true, "a longer name was typed before");
  page.paste("Please summarize https://example.org");
  assert.equal(page.asks("example.org", "Please summarize https://example.org"), true, "it begins like the text it replaced");
  assert.deepEqual(page.submission("chat", "no address in here", []).sites, []);
});

test("a selection applies only to the same turn and text", async () => {
  const page = await openPage();
  const typed = page.send("open iana.org", ["iana.org"]);
  const pasted = page.send(MAIL);
  const later = await openPage();
  assert.equal(later.userTypedHost("www.iana.org", [typed]), true);
  assert.equal(later.userTypedHost("iana.org", [typed,pasted]), false);
  assert.equal(later.userTypedHost("example.com", [typed,pasted]), false);
  assert.equal(later.userTypedHost("iana.org", [page.send("iana.org.evil.test", ["iana.org"])]), false);
  typed.content[0].text += " later";
  assert.equal(later.userTypedHost("iana.org", [typed]), false);
});

test("legacy messages without provenance require confirmation", async () => {
  const page = await openPage();
  const old = (text: string, role = "user") => [{ role, content: [{ type: "text", text }], metadata: { custom: {} } }];
  assert.equal(page.userTypedHost("example.com", old("what is on example.com ?")), false);
  assert.equal(page.userTypedHost("example.com", old(MAIL)), false);
  assert.equal(page.userTypedHost("example.com", old(`${"word ".repeat(70)} example.com`)), false);
  assert.equal(page.userTypedHost("example.com", old("read example.com", "assistant")), false);
});

test("a restored draft keeps pasted ranges and a queue preserves the explicit submission", async () => {
  const page = await openPage();
  const text = page.paste(MAIL);
  const saved = page.savedOrigins("chat", text);
  const later = await openPage();
  later.restoreOrigins("two", text, saved);
  assert.deepEqual(later.submission("two",text,[]).pasted, [[0,text.length]]);
  assert.deepEqual(later.submission("two",text+"!",[]).pasted, []);
  later.restoreOrigins("old",text,'["example.com"]');
  assert.deepEqual(later.submission("old",text,[]).sites, []);
  const queue = await import("../src/features/chat/utils/prompt-queue-storage.ts");
  const submission = later.submission("two",text,["example.com"]);
  queue.savePromptQueues(new Map([["one", [{ id:"1", prompt:text, submission }]]]));
  assert.deepEqual(JSON.parse(Object.entries(store).find(([key]) => key.startsWith("unsloth_prompt_queue"))![1])[0].submission, submission);
});

test("text that a link put into the box does not count as typed", async () => {
  const { seedQueryDraft } = await import("../src/features/chat/query-draft.ts");
  const { submission } = await import("../src/features/chat/utils/typed-sites.ts");
  for (const text of ["what is on https://example.pro/news", "https://example.pro/news"]) {
    seedQueryDraft(text, true);
    assert.deepEqual(submission("chat", text, []).sites, []);
    assert.deepEqual(submission("chat", text+" ?", []).sites, []);
  }
});

test("a long pasted text costs no noticeable time", async () => {
  const page = await openPage();
  for (const text of ["dGhpcyBpcyBiYXNlNjQ", "a.b,", "_", ".", "//a", "https:", "a@", "1:"].map((piece) => piece.repeat(200_000 / piece.length))) {
    const started = performance.now();
    page.paste(text);
    page.send(text);
    assert.ok(performance.now() - started < 1000, text.slice(0, 20));
  }
});

test("only the current message is used for automatic network decisions", () => {
  assert.match(readSrc("features/chat/runtime-provider.tsx"), /markTypedSites\(message, localThreadId\)/);
  assert.match(readSrc("features/chat/api/chat-adapter.ts"), /userTypedHost\(request.host, survivingMessages\)/);
});

test("Windows line ends in text from outside make no address the user's own", async () => {
  const { submission } = await import("../src/features/chat/utils/typed-sites.ts");
  for (const end of ["\r\n", "\r"]) {
    const text = ["Read:", "https://crlf.example", "Summarize"].join(end);
    assert.deepEqual(submission("chat", text, []).sites, []);
  }
});

test("a pasted address stays external through edits on both sides", async () => {
  const page = await openPage();
  const link = "https://example.com/doc";
  page.edit(page.paste("Anna wrote " + link + " last week"), "insertFromPaste");
  page.edit("Read " + link + " last week", "insertText");
  page.edit("Read " + link + " now", "insertText");
  assert.equal(page.asks("example.com", "Read " + link + " now"), true);
});

test("replacing selected text with an identical paste changes its origin", async () => {
  const page = await openPage();
  const text = "Open https://example.com today";
  page.select("", 0, 0);
  page.edit(text, "insertText");
  assert.deepEqual(page.submission("chat", text, []).pasted, []);
  page.paste(text);
  page.select(text, 0, text.length);
  page.edit(text, "insertFromPaste");
  assert.deepEqual(page.submission("chat", text, []).pasted, [[0,text.length]]);
  page.select(text, 0, text.length);
  page.edit(text, "insertText");
  assert.deepEqual(page.submission("chat", text, []).pasted, []);
});
