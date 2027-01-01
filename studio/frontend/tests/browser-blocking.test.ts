// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { test } from "node:test";
import { runInNewContext } from "node:vm";

const localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined };
Object.assign(globalThis, { localStorage, window: { localStorage, location: { protocol: "http:" }, addEventListener: () => {} } });
register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { fetchBrowserPage } = await import("../src/features/browser/api.ts");

// What the page frame does to a page's own ways to load something (routes/browser_blocking.py), run as shipped.
const source = readFileSync(new URL("../../backend/routes/browser_blocking.py", import.meta.url), "utf8")
  .split('BROWSER_BLOCKED_ELEMENTS_JS = r"""')[1]
  .split('"""')[0];

function page() {
  const sent: string[] = [];
  class Element {
    localName: string;
    attributes: Record<string, unknown> = {};
    markup = "";
    constructor(localName = "div") {
      this.localName = localName;
    }
    setAttribute(name: string, value: unknown) {
      this.attributes[name.toLowerCase()] = value;
    }
    get innerHTML() {
      return this.markup;
    }
    set innerHTML(value: string) {
      this.markup = value;
    }
    insertAdjacentHTML(_place: string, value: string) {
      this.markup += value;
    }
  }
  const loading = (name: string, from: typeof Element = Element) =>
    class extends from {
      get [name]() {
        return this.attributes[name] ?? "";
      }
      set [name](value: unknown) {
        this.attributes[name] = String(value);
      }
    };
  class Document {
    written: string[] = [];
    write(...parts: string[]) {
      this.written.push(...parts);
    }
    writeln(...parts: string[]) {
      this.written.push(...parts);
    }
  }
  class Navigator {
    sendBeacon(url: string) {
      sent.push(url);
      return true;
    }
  }
  class WebSocket {
    url: string;
    constructor(url: string) {
      this.url = url;
    }
  }
  const types = {
    HTMLScriptElement: loading("src"), HTMLImageElement: loading("srcset", loading("src")), HTMLIFrameElement: loading("src"), HTMLLinkElement: loading("href"),
    HTMLSourceElement: loading("srcset", loading("src")), HTMLMediaElement: loading("src"), HTMLEmbedElement: loading("src"),
  };
  const refuses = (url: string) => url.includes("//ads.example/");
  const nowhere = (tag: string) => (tag === "iframe" ? "about:blank" : "blob:null/blocked");
  const window = { WebSocket };
  runInNewContext(source, {
    blocking: { refuses, refusesAny: refuses, nowhere, clean: (html: string) => html.replaceAll("//ads.example/", "//gone/") },
    window, Element, Document, Navigator, ...types, WeakMap, Object, String, Proxy, Reflect,
  });
  return { Element, Document, Navigator, window, sent, ...types };
}

const AD = "https://ads.example/a.js";

test("an element a script makes does not load from a listed host, and reads back what was asked", () => {
  const p = page();
  const script = new p.HTMLScriptElement("script") as unknown as { src: string; attributes: Record<string, unknown> };
  script.src = AD;
  assert.equal(script.attributes.src, "blob:null/blocked");
  assert.equal(script.src, AD);
  script.src = "https://cdn.example/app.js";
  assert.equal(script.attributes.src, "https://cdn.example/app.js");
  assert.equal(script.src, "https://cdn.example/app.js");
  const image = new p.HTMLImageElement("img") as unknown as { src: string; srcset: string; attributes: Record<string, unknown>; setAttribute(name: string, value: string): void };
  image.src = "/own.png";
  image.srcset = `${AD} 2x`;
  assert.deepEqual(image.attributes, { src: "/own.png", srcset: "blob:null/blocked" });
  assert.deepEqual([image.src, image.srcset], ["/own.png", `${AD} 2x`]);
  image.setAttribute("srcset", "/b.png 2x");
  assert.equal(image.srcset, "/b.png 2x");
  const frame = new p.HTMLIFrameElement("iframe");
  frame.setAttribute("SRC", AD);
  assert.equal(frame.attributes.src, "about:blank");
  const link = new p.Element("a");
  link.setAttribute("href", AD);
  assert.equal(link.attributes.href, AD);
});

test("markup, beacons and sockets go the same way", () => {
  const p = page();
  const box = new p.Element();
  box.innerHTML = `<img src="${AD}">`;
  box.insertAdjacentHTML("beforeend", `<img src="${AD}">`);
  assert.equal(box.innerHTML, '<img src="https://gone/a.js"><img src="https://gone/a.js">');
  const document = new p.Document();
  document.write("<p>", `<script src="${AD}">`);
  assert.deepEqual(document.written, ["<p>", '<script src="https://gone/a.js">']);
  const navigator = new p.Navigator();
  assert.equal(navigator.sendBeacon(AD), true);
  navigator.sendBeacon("https://own.example/log");
  assert.deepEqual(p.sent, ["https://own.example/log"]);
  assert.equal(new p.window.WebSocket("wss://ads.example/live").url, "wss://blocked.invalid/");
  assert.equal(new p.window.WebSocket("wss://own.example/live").url, "wss://own.example/live");
});

test("a page's frame gets the lists the switches ask for, which are fetched once", async () => {
  const asked: Array<[string, Record<string, unknown> | null]> = [];
  let version = "v1";
  (globalThis as { __authFetch?: unknown }).__authFetch = (url: string, init?: { body: string }) => {
    asked.push([url, init ? JSON.parse(init.body) : null]);
    if (url.endsWith("/blocklists")) return Promise.resolve(Response.json({ version, ads: `ads ${version}`, harmful: `harmful ${version}` }));
    const page = { url: "https://a.example/", base: "https://a.example/", html: "", refresh: null, block: { version, rules: [["b.example", false, true, false]] } };
    return Promise.resolve(Response.json(page, { headers: { "X-Unsloth-Browser-Kind": "html" } }));
  };
  const open = async (blocking?: { blockAds: boolean; blockHarmful: boolean }) => {
    const page = await fetchBrowserPage({ url: "https://a.example/", blocking }, new AbortController().signal);
    return page.kind === "html" ? page.block : undefined;
  };
  const lists = () => asked.filter(([url]) => url.endsWith("/blocklists")).length;
  const rules = [["b.example", false, true, false]];
  assert.deepEqual(await open({ blockAds: true, blockHarmful: true }), { lists: { ads: "ads v1", harmful: "harmful v1" }, rules });
  assert.deepEqual(await open({ blockAds: false, blockHarmful: true }), { lists: { ads: undefined, harmful: "harmful v1" }, rules });
  assert.equal(lists(), 1);
  assert.equal(asked.at(-1)?.[1]?.block_ads, false);
  assert.equal(asked.at(-1)?.[1]?.block_harmful, true);
  // New lists on the server.
  version = "v2";
  assert.deepEqual(await open({ blockAds: true, blockHarmful: false }), { lists: { ads: "ads v2", harmful: undefined }, rules });
  assert.equal(lists(), 2);
  // A load the reader left while the lists were on their way does not show.
  version = "v3";
  const left = new AbortController();
  const answer = (globalThis as unknown as { __authFetch: (url: string, init?: { body: string }) => Promise<Response> }).__authFetch;
  (globalThis as { __authFetch?: unknown }).__authFetch = (url: string, init?: { body: string }) => {
    if (url.endsWith("/blocklists")) left.abort();
    return answer(url, init);
  };
  await assert.rejects(fetchBrowserPage({ url: "https://a.example/", blocking: { blockAds: true, blockHarmful: true } }, left.signal), { name: "AbortError" });
  // A file or an icon asks for neither.
  assert.equal(await open(), null);
  assert.equal(asked.at(-1)?.[1]?.block_ads, false);
});
