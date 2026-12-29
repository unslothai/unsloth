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
  const composer = { matches: () => true };
  const send = (text: string) => {
    const message = { role: "user", content: [{ type: "text", text }], metadata: { custom: {} as Record<string, unknown> } };
    sites.markTypedSites(message);
    return message;
  };
  return {
    ...sites,
    send,
    paste(text: string, target = composer) {
      listeners.paste({ target, clipboardData: { getData: () => text.replace(/\n/g, "\r\n") } });
      return text;
    },
    drop(text: string) {
      listeners.drop({ target: composer, dataTransfer: { getData: () => text } });
      return text;
    },
    cut(value: string, selectionStart = 0, selectionEnd = value.length) {
      listeners.cut({ target: { ...composer, value, selectionStart, selectionEnd } });
      return value.slice(selectionStart, selectionEnd);
    },
    type(text: string) {
      for (const data of text) listeners.input({ target: composer, inputType: "insertText", data });
      return text;
    },
    asks: (host: string, text: string) => !sites.userTypedHost(host, [send(text)]),
  };
}

test("an address the user typed needs no card, a lookalike still does", async () => {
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
    assert.equal(page.asks("www.iana.org", text), false, text);
    assert.equal(page.asks("iana.org", text), false, text);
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
    assert.equal(page.asks(host, text), false, text);
  }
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
          assert.deepEqual(page.typedSitesIn(text), [], JSON.stringify(text));
        }
        assert.equal(page.asks("example.com", `${pasted}\nPlease open example.com`), false, "typed below");
      }
    }
    const page = await openPage();
    assert.equal(page.asks("example.com", page.paste(`${edge}https://example.com/times${edge}`)), false, "alone");
    page.notePastedText(`${edge}See [the times](https://example.org/times)${edge}`, `${edge}See the times${edge}`);
    assert.equal(page.asks("example.org", `${edge}See [the times](https://example.org/times)${edge}`), true, "formatted");
  }
});

test("formatted text asks for the links it brings", async () => {
  const page = await openPage();
  const markdown = "See [the times](https://example.com/times) now";
  page.notePastedText(markdown, "See the times now");
  assert.equal(page.asks("example.com", `${markdown}\n\nWhat is there?`), true);
  page.notePastedText("[Example](https://example.org/docs)", "https://example.org/docs");
  assert.equal(page.asks("example.org", "[Example](https://example.org/docs) what is this?"), false, "one address, named by its page");
});

test("pasting in Search does not change how chat handles a single address", async () => {
  const page = await openPage();
  page.paste("Read: https://example.com", { matches: () => false });
  assert.equal(page.asks("example.com", `Read: ${page.paste("https://example.com")}`), false);
});

test("an address pasted alone counts as typed", async () => {
  const page = await openPage();
  for (const pasted of [
    "https://example.com/docs/file.html?a=b.c#d",
    " example.com\n",
    "http://www.example.com:8080/x",
    "//example.com/docs",
    "https://alice:secret@example.com/docs",
  ]) {
    assert.equal(page.asks("example.com", `${page.paste(pasted)} what is this?`), false, pasted);
  }
});

test("a paste never takes away what the user typed", async () => {
  const page = await openPage();
  page.paste(MAIL);
  assert.equal(page.asks("example.com", MAIL), true);
  assert.equal(page.asks("example.com", `${MAIL}\n\nOpen example.com please`), false);
  assert.equal(page.asks("example.com", `Does example.com fit this mail?\n${MAIL}`), false);
  assert.equal(page.asks("example.com", "open https://example.com/times please"), false, "typed by hand in another chat");
  const typed = "Does iana.org fit this mail?";
  assert.equal(page.asks("iana.org", page.paste(page.cut(typed))), false, "cut and pasted back");
  assert.equal(page.asks("example.com", page.paste(page.cut(`Hello. ${MAIL}`, 40))), true, "pasted text cut and pasted back");
});

test("words typed by hand count although the same ones were pasted before", async () => {
  const page = await openPage();
  assert.equal(page.asks("example.com", page.paste("visit https://example.com")), true);
  assert.equal(page.asks("example.com", page.type("please visit https://example.com")), false);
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
  assert.deepEqual(page.send("no address in here").metadata.custom, {});
});

test("a message keeps what was typed for later questions, Edit and Retry", async () => {
  const page = await openPage();
  page.paste(MAIL);
  const [typed, pasted] = ["open iana.org", MAIL].map((text) => JSON.parse(JSON.stringify(page.send(text))));
  const later = await openPage();
  assert.equal(later.userTypedHost("iana.org", [typed, pasted]), true);
  assert.equal(later.userTypedHost("example.com", [typed, pasted]), false);
  for (const message of [typed, pasted]) later.noteSentMessage(message);
  assert.equal(later.asks("iana.org", "please open iana.org"), false);
  assert.equal(later.asks("example.com", `${MAIL} Thanks`), true);
});

test("in a message from before the mark a short line counts as typed", async () => {
  const page = await openPage();
  const old = (text: string, role = "user") => [{ role, content: [{ type: "text", text }], metadata: { custom: {} } }];
  assert.equal(page.userTypedHost("example.com", old("what is on example.com ?")), true);
  assert.equal(page.userTypedHost("example.com", old(MAIL)), false);
  assert.equal(page.userTypedHost("example.com", old(`${"word ".repeat(70)} example.com`)), false);
  assert.equal(page.userTypedHost("example.com", old("read example.com", "assistant")), false);
});

test("a draft, a shared draft and a waiting message keep it over a reload", async () => {
  const load = <T>(module: string, tab: string) => import(`../src/features/chat/utils/${module}.ts?${tab}`) as Promise<T>;
  type Draft = typeof import("../src/features/chat/utils/composer-draft.ts");
  const { noteOutsideText, typedSitesIn } = await import("../src/features/chat/utils/typed-sites.ts");
  const text = "open iana.org\n\nAnna: new times are on https://example.com/times";
  noteOutsideText("Anna: new times are on https://example.com/times");
  assert.deepEqual(typedSitesIn(text), ["iana.org"]);
  const draft = await load<Draft>("composer-draft", "a");
  draft.stageComposerDraft("chat-draft:one", text);
  draft.writeComposerDraft("chat-draft:one", text);
  assert.equal(store["chat-draft-typed-sites:one"], '["iana.org"]');
  assert.equal(draft.adoptCurrentDraft(), true);
  assert.deepEqual([store["chat-draft-typed-sites:one"], store["chat-draft-typed-sites:latest"]], [undefined, '["iana.org"]']);
  const queue = await import("../src/features/chat/utils/prompt-queue-storage.ts");
  queue.savePromptQueues(new Map([["one", [{ id: "1", prompt: text }]]]));
  assert.deepEqual(JSON.parse(Object.entries(store).find(([key]) => key.startsWith("unsloth_prompt_queue"))![1])[0].typedSites, ["iana.org"]);

  store["chat-draft:two"] = "open example.org, Bob says example.net is new";
  store["chat-draft-typed-sites:two"] = '["example.org"]';
  store["chat-draft:old"] = "open example.info and read it";
  store["unsloth_prompt_queue:other-tab:two"] =
    '[{"prompt":"open example.edu, Bob says example.biz is new","typedSites":["example.edu"]}]';
  const reloaded = await load<Draft>("composer-draft", "b");
  assert.deepEqual(typedSitesIn(reloaded.latestDraft("chat-draft:two")), ["example.org"]);
  assert.deepEqual(typedSitesIn(reloaded.latestDraft("chat-draft:old")), ["example.info"], "from before the mark");
  assert.deepEqual(typedSitesIn((await queue.claimPromptQueue("two"))!()[0].prompt), ["example.edu"]);
});

test("text that a link put into the box does not count as typed", async () => {
  const { seedQueryDraft } = await import("../src/features/chat/query-draft.ts");
  const { typedSitesIn } = await import("../src/features/chat/utils/typed-sites.ts");
  for (const text of ["what is on https://example.pro/news", "https://example.pro/news"]) {
    seedQueryDraft(text, true);
    assert.deepEqual(typedSitesIn(text), []);
    assert.deepEqual(typedSitesIn(`${text} ?`), []);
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

test("every way text gets in, is stored, opened again and judged is covered", () => {
  const provider = readSrc("features/chat/runtime-provider.tsx");
  assert.match(provider, /^watchPastes\(\);$/m);
  assert.match(provider, /append\(\{ parentId, message \}[^)]*\) \{\s*markTypedSites\(message\);/);
  assert.match(provider, /typedSites: m\.metadata\.typedSites/);
  assert.match(readSrc("components/assistant-ui/thread.tsx"), /noteSentMessage\(aui\.message\(\)\.getState\(\)\)/);
  assert.match(readSrc("components/assistant-ui/use-message-recall.ts"), /messages\.forEach\(noteSentMessage\)/);
  assert.match(readSrc("components/assistant-ui/prompt-enhance-menu.tsx"), /noteOutsideText\(after, typedSitesIn\(before\) \?\? \[\]\)/);
  assert.match(readSrc("features/chat/utils/rich-paste.ts"), /notePastedText\(markdown, plain\)/);
  assert.match(readSrc("features/chat/utils/show-paste.ts"), /noteOutsideText\(text\)/);
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /userTypedHost\(request\.host, survivingMessages\)/);
  const save = adapter.slice(adapter.indexOf("await saveStoredChatMessage({"), adapter.indexOf("await createResearchRun({"));
  assert.match(save, /metadata: \{ \.\.\.storedUserMessage\?\.metadata, \.\.\.userMessage\.metadata\?\.custom \}/);
});

test("Windows line ends in text from outside make no address the user's own", async () => {
  const { noteOutsideText, typedSitesIn } = await import("../src/features/chat/utils/typed-sites.ts");
  for (const end of ["\r\n", "\r"]) {
    const text = ["Read:", "https://crlf.example", "Summarize"].join(end);
    noteOutsideText(text);
    assert.deepEqual(typedSitesIn(text), []);
  }
});
