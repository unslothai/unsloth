// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// An open chat page keeps the backend free of PyTorch; the hardware check a first model load needs starts with typing.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import type * as Typing from "../src/features/chat/hardware-on-typing.ts";
import { installLocalStorageFake, readSrc, registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./helpers/vite-env-loader.mjs", import.meta.url);
registerBundlerResolver();
const { store } = installLocalStorageFake();
store.set("unsloth_auth_token", "token");

const GPU = { device_type: "linux", chat_only: false, chat_only_reason: null, version: "1" };
let urls: string[] = [];
let online = true;
globalThis.fetch = (async (url: string) => {
  urls.push(url);
  if (!online) throw new TypeError("Failed to fetch");
  return Response.json(GPU);
}) as unknown as typeof fetch;

const platform = await import("../src/config/env.ts");
const verdict = await import("../src/config/hardware-verdict.ts");
let checkpoint = "";
const { checkHardwareOnTyping } = loadWithStubs<typeof Typing>(
  new URL("../src/features/chat/hardware-on-typing.ts", import.meta.url),
  {
    "@/config/env": platform,
    "@/config/hardware-verdict": verdict,
    "./external-providers": { isExternalModelId: (id: string) => id.startsWith("external::") },
    "./stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => ({ params: { checkpoint } }) } },
  },
);

class FakeElement {
  composer: boolean;
  constructor(composer: boolean) {
    this.composer = composer;
  }
  closest(selector: string) {
    return selector === ".aui-composer-input" && this.composer ? this : null;
  }
}
const listeners = new Map<string, (e: unknown) => void>();
Object.assign(globalThis, {
  Element: FakeElement,
  document: {
    addEventListener: (type: string, fn: (e: unknown) => void) => listeners.set(type, fn),
    removeEventListener: (type: string) => listeners.delete(type),
  },
});

const COMPOSER = new FakeElement(true);
const type = async (target: FakeElement = COMPOSER, event = "input") => {
  listeners.get(event)?.({ target });
  await new Promise((resolve) => setTimeout(resolve, 5));
};
const deferred = (on = true) => platform.usePlatformStore.setState({ detectionDeferred: on, fetched: true });
const ASK = "/api/health?detect_hardware=true";

test("the first typed character starts the check once, and an idle page or other fields never do", async () => {
  deferred();
  const stop = checkHardwareOnTyping();
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.deepEqual(urls, [], "an open page asks for nothing");
  await type(new FakeElement(false));
  assert.deepEqual(urls, [], "a search box is not the message box");
  await type();
  assert.deepEqual(urls, [ASK]);
  assert.equal(platform.usePlatformStore.getState().detectionDeferred, false);
  await type();
  await type();
  assert.deepEqual(urls, [ASK]);
  deferred();
  await type();
  assert.deepEqual(urls, [ASK, ASK], "a restarted backend defers again");
  stop();
  assert.equal(listeners.size, 0);
});

test("a click into the message box starts it too, for a prompt that is pasted and sent at once", async () => {
  urls = [];
  deferred();
  const stop = checkHardwareOnTyping();
  await type(new FakeElement(false), "pointerdown");
  assert.deepEqual(urls, []);
  await type(COMPOSER, "pointerdown");
  await type();
  assert.deepEqual(urls, [ASK]);
  stop();
  assert.equal(listeners.size, 0);
});

test("a model that runs elsewhere needs no hardware check", async () => {
  urls = [];
  deferred();
  checkpoint = "external::openai::gpt";
  const stop = checkHardwareOnTyping();
  await type();
  assert.deepEqual(urls, []);
  checkpoint = "";
  await type();
  assert.deepEqual(urls, [ASK], "back on a local model");
  stop();
});

test("a failed check is not repeated with every key", async () => {
  urls = [];
  online = false;
  deferred();
  const stop = checkHardwareOnTyping();
  for (let i = 0; i < 5; i++) await type();
  assert.deepEqual(urls, [ASK]);
  online = true;
  platform.forgetMeasuredVerdict();
  deferred();
  await type();
  assert.deepEqual(urls, [ASK, ASK], "a replaced backend is asked, with no key in between");
  stop();
});

test("somebody who opened Train these days has the check done with the page, others do not", async () => {
  const DAY = 24 * 60 * 60 * 1000;
  const open = async () => {
    urls = [];
    platform.forgetMeasuredVerdict();
    platform.usePlatformStore.setState({ detectionDeferred: false });
    const stop = checkHardwareOnTyping();
    // The answer that the check is deferred arrives after the page is up.
    deferred();
    await new Promise((resolve) => setTimeout(resolve, 10));
    stop();
    return urls;
  };
  verdict.noteHardwarePageOpened(Date.now() - 2 * DAY);
  assert.deepEqual(await open(), [ASK]);
  verdict.noteHardwarePageOpened(Date.now() - 4 * DAY);
  assert.deepEqual(await open(), []);
  store.set("unsloth_hardware_page_opened_at", "not a date");
  assert.deepEqual(await open(), []);

  verdict.noteHardwarePageOpened();
  online = false;
  assert.deepEqual(await open(), [ASK], "a failed check is not asked again and again");
  online = true;
  store.delete("unsloth_hardware_page_opened_at");
  assert.match(
    readSrc("app/routes/__root.tsx"),
    /if \(!preload && routeNeedsHardware\(location\.pathname\)\) noteHardwarePageOpened\(\);/,
  );
});

test("the chat page listens while it is open", () => {
  assert.match(readSrc("features/chat/chat-page.tsx"), /useEffect\(\(\) => checkHardwareOnTyping\(\), \[\]\);/);
});
