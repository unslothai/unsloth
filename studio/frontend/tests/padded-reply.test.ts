// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  PADDED_REPLY_HEADER,
  readPaddedReply,
} from "../src/lib/padded-reply.ts";
import { readSrc, readText } from "./helpers/kit.ts";

test("a finished reply comes back without its padding", async () => {
  const reply = await readPaddedReply(new Response('   {"clip_id":"c1"}'));
  assert.equal(reply.status, 200);
  assert.deepEqual(await reply.json(), { clip_id: "c1" });
});

test("a failure after the reply started gets its status, detail and headers back", async () => {
  const deferred = {
    status_code: 409,
    detail: "stopped",
    headers: { "retry-after": "3" },
  };
  const reply = await readPaddedReply(
    new Response(` ${JSON.stringify({ _deferred_error: deferred })}`),
  );
  assert.equal(reply.status, 409);
  assert.equal(reply.headers.get("retry-after"), "3");
  assert.deepEqual(await reply.json(), { detail: "stopped" });
});

test("an early failure passes through untouched", async () => {
  const early = new Response('{"detail":"no model"}', { status: 400 });
  assert.equal(await readPaddedReply(early), early);
});

const failing = (error: Error) =>
  new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(" "));
        controller.error(error);
      },
    }),
  );

test("a reply that ends or breaks after the padding is a lost connection", async () => {
  for (const reply of [
    new Response("  "),
    failing(new TypeError("network error")),
  ]) {
    await assert.rejects(readPaddedReply(reply), {
      name: "TypeError",
      message: /connection closed/,
    });
  }
});

test("a Stop that aborts the request stays an abort", async () => {
  await assert.rejects(
    readPaddedReply(failing(new DOMException("Aborted", "AbortError"))),
    { name: "AbortError" },
  );
});

test("the header is the one the server looks for, and the audio runs send it", () => {
  const [name] = Object.keys(PADDED_REPLY_HEADER);
  assert.ok(
    readText("../../backend/routes/inference.py").includes(
      `headers.get("${name.toLowerCase()}")`,
    ),
  );
  const audio = readSrc("features/audio/api.ts");
  assert.equal(audio.match(/\.\.\.PADDED_REPLY_HEADER/g)?.length, 3);
  assert.equal(audio.match(/await readPaddedReply\(response\)/g)?.length, 3);
});
