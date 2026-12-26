// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ConnectedVideoModel, VideoGenerateRequest } from "../src/features/video/api.ts";
import {
  chargesAfterStop,
  isSecondClick,
  isUnanswered,
  newRequestId,
  orderNotice,
  orderSummary,
  partlyTaken,
  requestToSend,
  sendClip,
} from "../src/features/video/clip-order.ts";
import { NO_CONNECTED_SETTINGS, parseConnectedSettings } from "../src/features/video/connected-video.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const lost = Object.assign(new Error("interrupted"), { unslothTransportFailure: true });
const request = (extra: Partial<VideoGenerateRequest> = {}): VideoGenerateRequest => ({
  prompt: "a fox",
  seed: 1,
  request_id: "first",
  ...extra,
});

test("the second press of a double-click is ignored, a later one is not", () => {
  assert.equal(isSecondClick(null, 0), false);
  assert.equal(isSecondClick(1000, 1200), true);
  assert.equal(isSecondClick(1000, 1500), false);
});

test("a lost answer is asked for again under the same id; a refusal never is", async () => {
  const sent: (string | undefined)[] = [];
  const answer = await sendClip(
    request(),
    async (body) => {
      sent.push(body.request_id);
      if (sent.length < 3) throw lost;
      return { status: "started", video_id: "v1" };
    },
    async () => undefined,
  );
  assert.deepEqual([sent, answer.video_id], [["first", "first", "first"], "v1"]);

  let tries = 0;
  const refuse = async () => {
    tries += 1;
    throw new Error("no credit");
  };
  await assert.rejects(sendClip(request(), refuse, async () => undefined), /no credit/);
  assert.equal(tries, 1);
});

test("Generate after an unanswered request sends that one again, unless the clip was changed", () => {
  const unanswered = request();
  assert.equal(requestToSend(request({ seed: 9, request_id: "second" }), unanswered), unanswered);
  const changed = request({ prompt: "a cat", request_id: "second" });
  assert.equal(requestToSend(changed, unanswered), changed);
  assert.equal(requestToSend(changed, null), changed);
  assert.notEqual(newRequestId(), newRequestId());
});

const MODEL = {
  provider_name: "OpenRouter",
  durations: [4, 8],
  default_duration: 8,
  ratios: ["16:9"],
  default_ratio: "16:9",
  choices: [
    { field: "resolution", label: "", options: ["720p", "4K"], default: "720p", hint: "" },
    { field: "audio", label: "", options: ["on", "off"], default: "on", hint: "" },
  ],
  second_prices: { "720p|on": 0.4, "720p|off": 0.2 },
} as unknown as ConnectedVideoModel;

test("the order says how many clips, how long, and the price only where one is published", () => {
  const kept = NO_CONNECTED_SETTINGS;
  assert.equal(orderNotice(MODEL, kept, 1), "8 s clip, about $3.20, billed by OpenRouter");
  assert.equal(orderNotice(MODEL, kept, 4), "4 clips, 32 s in total, about $12.80, billed by OpenRouter");
  const silent = { ...kept, duration: 4, choices: { audio: "off" } };
  assert.equal(orderNotice(MODEL, silent, 1), "4 s clip, about $0.80, billed by OpenRouter");
  const large = { ...kept, choices: { resolution: "4K" } };
  assert.equal(orderNotice(MODEL, large, 2), "2 clips, 16 s in total, billed by OpenRouter");
});

test("many clips or a high price ask before anything is ordered", () => {
  const kept = NO_CONNECTED_SETTINGS;
  assert.deepEqual([1, 3, 4].map((clips) => orderSummary(MODEL, kept, clips).asksFirst), [false, false, true]);
  const unpriced = { ...MODEL, second_prices: {} };
  assert.deepEqual([4, 5].map((clips) => orderSummary(unpriced, kept, clips).asksFirst), [false, true]);
});

test("when only some clips were taken, the page says how many are left", () => {
  assert.equal(partlyTaken(5, 0), null);
  assert.equal(partlyTaken(5, 2), "2 of 5 clips were taken. The number of clips is now set to the 3 that are left.");
  assert.equal(partlyTaken(3, 2), "2 of 3 clips were taken. The number of clips is now set to the 1 that is left.");
});

test("stopping asks first only when a started clip would still be charged for", () => {
  const paid = { provider: "OpenRouter", canCancel: false, waiting: false };
  assert.equal(chargesAfterStop([{ provider: null, canCancel: true, waiting: false }, paid]), "OpenRouter");
  assert.equal(chargesAfterStop([{ ...paid, waiting: true }, { ...paid, canCancel: true }]), null);
});

test("settings kept from the last visit survive a reload, and anything broken is dropped", () => {
  const kept = { duration: 6, ratio: "9:16", choices: { resolution: "1080p" } };
  assert.deepEqual(parseConnectedSettings(JSON.stringify(kept)), kept);
  for (const raw of [null, "", "{", "null", "[]", '{"duration":"6","ratio":4,"choices":{"resolution":1}}']) {
    assert.deepEqual(parseConnectedSettings(raw), NO_CONNECTED_SETTINGS, String(raw));
  }
});

test("an answer cut off while it is read counts as unanswered, and a refusal does not", async () => {
  let response = new Response("{");
  const { generateVideo } = loadWithStubs<{ generateVideo: (body: object) => Promise<unknown> }>(
    new URL("../src/features/video/api.ts", import.meta.url),
    {
      "@/features/auth": { authFetch: async () => response },
      "@/lib/format-fastapi-error": { readFastApiError: async () => "no credit" },
      "@/lib/api-base": {},
      "@/lib/model-lifecycle-events": {},
      "@/lib/multi-model-refusal": {},
      "@/lib/unified-memory-load-refusal": {},
    },
  );
  await assert.rejects(generateVideo({}), isUnanswered);
  response = new Response("{}", { status: 402 });
  await assert.rejects(generateVideo({}), (err: Error) => err.message === "no credit" && !isUnanswered(err));
});
