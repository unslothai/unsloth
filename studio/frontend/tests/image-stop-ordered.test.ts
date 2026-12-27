// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { afterEach, test } from "node:test";

import { readSrc } from "./helpers/kit.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);

const kept = new Map<string, string>();
globalThis.sessionStorage = {
  getItem: (key: string) => kept.get(key) ?? null,
  setItem: (key: string, value: string) => void kept.set(key, value),
  removeItem: (key: string) => void kept.delete(key),
} as Storage;

const { GenerateResponseLostError, getGenerateProgress } = await import("../src/features/images/api.ts");
const run = await import("../src/features/images/connection-run.ts");

const originalFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = originalFetch;
  kept.clear();
});

function answer(replies: object[]): string[] {
  const urls: string[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    urls.push(String(input));
    return Response.json(replies[Math.min(urls.length, replies.length) - 1]);
  }) as typeof fetch;
  return urls;
}

test("a reloaded page asks for its own order, and a finished one is forgotten", async () => {
  run.storeConnectionRun("tab 1");
  const urls = answer([{ active: true, target: "connection", run: "tab 1" }]);
  await getGenerateProgress(run.storedConnectionRun());
  assert.deepEqual(urls, ["/api/inference/images/generate-progress?run=tab%201"]);
  run.forgetConnectionRun("another");
  assert.equal(run.storedConnectionRun(), "tab 1");
  run.forgetConnectionRun("tab 1");
  assert.equal(run.storedConnectionRun(), undefined);
});

test("Stop frees the page at once and a later failure is still told", async () => {
  const told: string[] = [];
  let fail = (_error: Error) => {};
  const order = run.followOrder(new Promise<string>((_, reject) => (fail = reject)), (why) => told.push(why));
  order.leave();
  await assert.rejects(order.result, /cancelled/);
  fail(new Error("out of paint"));
  await new Promise((done) => setTimeout(done, 0));
  assert.deepEqual(told, ["out of paint"]);
});

test("an order nobody left keeps its answer, and a lost answer after Stop is no failure", async () => {
  const told: string[] = [];
  assert.equal(await run.followOrder(Promise.resolve("picture"), (why) => told.push(why)).result, "picture");
  const lost = run.followOrder(Promise.reject(new GenerateResponseLostError("cut")), (why) => told.push(why));
  lost.leave();
  await assert.rejects(lost.result);
  await new Promise((done) => setTimeout(done, 0));
  assert.deepEqual(told, []);
});

test("the gallery is read again for each picture that comes in after Stop", async () => {
  answer([{ arriving: 3 }, { arriving: 3 }, { arriving: 1 }, { arriving: 0 }]);
  let reads = 0;
  await run.watchArrivingImages(() => (reads += 1), () => true, () => Promise.resolve());
  assert.equal(reads, 3);
  // Not only the page's own list: a wall that lists other files too hears it.
  assert.match(
    readSrc("features/images/images-page.tsx"),
    /watchArrivingImages\(\s*\(\) => notifyGalleryChanged\("images"\),/,
  );
});

test("the notice counts the pictures that are still coming", () => {
  assert.match(run.stillOrderedNotice(1), /^Stopped\. One picture was already ordered/);
  assert.match(run.stillOrderedNotice(4), /4 pictures/);
});

test("a stopped chat waits for the server to hear of it, then asks no more", async () => {
  const urls = answer([{ arriving: 0 }, { arriving: 1 }]);
  assert.match((await run.chatStillOrderedNotice(false, () => Promise.resolve())) ?? "", /will still be saved/);
  assert.equal(urls.length, 2);
  const none = answer([{ arriving: 0 }]);
  assert.equal(await run.chatStillOrderedNotice(true, () => Promise.resolve()), null);
  assert.equal(none.length, 6);
});

test("a chat asks only when Stop came while a connected model was drawing", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const at = adapter.indexOf("chatStillOrderedNotice(temporary)");
  assert.match(
    adapter.slice(at - 700, at),
    /isExternalModelId\(createImageGenerator\) &&\s*toolCallParts\.some\(\(part\) => PICTURE_CHAT_TOOLS\.has\(part\.toolName\) && part\.result === undefined\)/,
  );
});

test("the Images page stores its order, names it in every question and leaves it on Stop", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /if \(external\) storeConnectionRun\(sequenceId\);/);
  assert.match(page, /getGenerateProgress\(storedConnectionRun\(\)\)/);
  assert.match(page, /if \(ordered > 0\) \{\s*leaveOrder\.current\?\.\(\);/);
});
